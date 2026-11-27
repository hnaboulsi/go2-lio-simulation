"""MuJoCo sim for testing FAST-LIO: scripted closed loop in an indoor room, 3D lidar + IMU from the physics.

Timeline: 5 s still -> one counter-clockwise rounded-rectangle loop (16.8 m, ends where it starts) -> 5 s still.
Publishes (sim time, /clock):
  /sim/lidar/points  PointCloud2, 10 Hz, 16 rings (-15..+15 deg, 2 deg), 0.8 deg azimuth; fields
                     x,y,z,intensity,time(float32 s from header stamp = sweep start),ring(uint16), lidar frame.
                     Rays are cast slice by slice during the 100 ms sweep from the lidar's pose at that
                     instant, so motion distortion is real. Range noise 1 cm (1 sigma).
  /sim/imu           Imu, 250 Hz, MuJoCo accelerometer + gyro at the IMU site; noise 0.02 m/s^2, 0.002 rad/s.
  /sim/ground_truth  Odometry, 250 Hz, true IMU-site pose in 'world'.
  /tf                world -> sim_imu_gt (100 Hz)
Usage: python sim_node.py            (ROS mode, real-time)
       python sim_node.py --check    (no ROS: physics/sensor sanity check, as fast as possible)
"""
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
T0 = 1000.0                       # sim clock starts at 1000 s (time 0 means "unset" in parts of ROS)
STILL, V, RAMP, R = 5.0, 0.6, 2.0, 0.6
SCAN_HZ, IMU_EVERY, GT_EVERY, TF_EVERY = 10, 4, 4, 10
ELEV = np.radians(np.arange(-15, 16, 2))                # 16 rings
N_AZ = 450                                              # 0.8 deg
RNG = np.random.default_rng(0)

# --- scripted path: rounded rectangle, straights 4 m (x) and 2.5 m (y), corner radius 0.6 m ---
SEGS = [("line", (0, -1.85), (2, -1.85)), ("arc", (2, -1.25), -90, 0), ("line", (2.6, -1.25), (2.6, 1.25)),
        ("arc", (2, 1.25), 0, 90), ("line", (2, 1.85), (-2, 1.85)), ("arc", (-2, 1.25), 90, 180),
        ("line", (-2.6, 1.25), (-2.6, -1.25)), ("arc", (-2, -1.25), 180, 270), ("line", (-2, -1.85), (0, -1.85))]
LENS = [np.hypot(b[0] - a[0], b[1] - a[1]) if k == "line" else np.radians(e - s) * R for k, a, *rest in SEGS
        for b, s, e in [(rest[0], 0, 0) if k == "line" else ((0, 0), rest[0], rest[1])]]
L = sum(LENS)
T_MOVE = (L - V * RAMP) / V + 2 * RAMP                  # cosine ramps up/down of RAMP s each (each covers V*RAMP/2)
T_END = STILL + T_MOVE + STILL


def path_pose(s):
    """x, y, yaw (unwrapped, 0 -> 2*pi) at arc length s."""
    s = min(max(s, 0.0), L)
    yaw_base = 0.0
    for (k, a, *rest), ln in zip(SEGS, LENS):
        if s <= ln or ln == LENS[-1] and s <= ln + 1e-9:
            if k == "line":
                b = rest[0]; f = s / ln
                return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), yaw_base
            th = np.radians(rest[0]) + s / R
            return a[0] + R * np.cos(th), a[1] + R * np.sin(th), yaw_base + s / R
        s -= ln
        if k == "arc":
            yaw_base += ln / R
    return 0.0, -1.85, 2 * np.pi


def arc_length(t):
    """distance along the path at time t: still, cosine ramp up, cruise, cosine ramp down, still."""
    u = t - STILL
    if u <= 0:
        return 0.0
    if u >= T_MOVE:
        return L
    up = lambda x: V * (x / 2 - RAMP / (2 * np.pi) * np.sin(np.pi * x / RAMP))   # integral of smooth ramp
    if u < RAMP:
        return up(u)
    if u < T_MOVE - RAMP:
        return up(RAMP) + V * (u - RAMP)
    return L - up(T_MOVE - u)


class Sim:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(HERE / "world.xml"))
        self.d = mujoco.MjData(self.m)
        self.imu = self.m.site("imu").id
        self.lidar = self.m.site("lidar").id
        self.robot = self.m.body("robot").id
        x0, y0, _ = path_pose(0)
        self.d.qpos[:3] = [x0, y0, 0.0]
        self.d.ctrl[:] = [x0, y0, 0.0]
        mujoco.mj_forward(self.m, self.d)
        az = np.arange(N_AZ) * 2 * np.pi / N_AZ
        self.dirs = np.stack([np.cos(ELEV)[None, :] * np.cos(az)[:, None], np.cos(ELEV)[None, :] * np.sin(az)[:, None],
                              np.broadcast_to(np.sin(ELEV)[None, :], (N_AZ, len(ELEV)))], -1)   # (az, ring, 3) lidar frame
        self.steps_per_scan = int(round(1 / (SCAN_HZ * self.m.opt.timestep)))
        self.group = np.array([1, 0, 0, 0, 0, 0], np.uint8)     # rays see world geoms only
        self.scan = []

    def step(self):
        """advance one physics step; returns (t, sensor dict). Readings belong to time t (before integration)."""
        m, d = self.m, self.d
        t = d.time
        x, y, yaw = path_pose(arc_length(t))
        d.ctrl[:] = [x, y, yaw]
        mujoco.mj_step(m, d)
        k = int(round(t / m.opt.timestep)) % self.steps_per_scan
        a0, a1 = k * N_AZ // self.steps_per_scan, (k + 1) * N_AZ // self.steps_per_scan
        if a1 > a0:
            dl = self.dirs[a0:a1].reshape(-1, 3)
            R_wl = d.site_xmat[self.lidar].reshape(3, 3)
            vec = (dl @ R_wl.T).ravel()
            n = len(dl)
            gid = np.zeros(n, np.int32); dist = np.zeros(n)
            mujoco.mj_multiRay(m, d, d.site_xpos[self.lidar].copy(), vec, self.group, 1, self.robot, gid, dist, None, n, 50.0)
            ok = gid >= 0
            rng = dist[ok] + RNG.normal(0, 0.01, ok.sum())
            ring = np.broadcast_to(np.arange(len(ELEV)), (a1 - a0, len(ELEV))).ravel()[ok]
            self.scan.append((dl[ok] * rng[:, None], np.full(ok.sum(), t), ring))
        return t, k == self.steps_per_scan - 1

    def imu_reading(self):
        acc = self.d.sensor("acc").data + RNG.normal(0, 0.02, 3)
        gyr = self.d.sensor("gyro").data + RNG.normal(0, 0.002, 3)
        return acc, gyr

    def gt_pose(self):
        q = np.zeros(4); mujoco.mju_mat2Quat(q, self.d.site_xmat[self.imu])   # w x y z
        return self.d.site_xpos[self.imu].copy(), q

    def take_scan(self):
        pts = np.concatenate([s[0] for s in self.scan]); ts = np.concatenate([s[1] for s in self.scan])
        ring = np.concatenate([s[2] for s in self.scan]); self.scan = []
        return pts, ts - ts[0], ring, ts[0]


def check():
    sim = Sim(); n = int(T_END / sim.m.opt.timestep); t_wall = time.perf_counter()
    accs, err, npts = [], [], []
    for _ in range(n):
        t, scan_done = sim.step()
        if t < 2.0:
            accs.append(sim.d.sensor("acc").data.copy())
        x, y, yaw = path_pose(arc_length(t))
        err.append(np.hypot(sim.d.qpos[0] - x, sim.d.qpos[1] - y))
        if scan_done:
            npts.append(len(sim.take_scan()[0]))
    p, q = sim.gt_pose(); p0 = np.array([*path_pose(0)[:2], 0.25])
    print(f"path length {L:.2f} m, move time {T_MOVE:.2f} s, total {T_END:.2f} s; simulated in {time.perf_counter()-t_wall:.1f} s wall")
    print(f"accelerometer at rest (should be ~[0 0 +9.81]): {np.mean(accs, 0).round(3)}")
    print(f"servo tracking error: max {max(err)*100:.1f} cm, mean {np.mean(err)*100:.1f} cm; end-pose error vs start {np.linalg.norm(p - p0)*100:.2f} cm")
    print(f"points per scan: median {int(np.median(npts))}, min {min(npts)} ({len(npts)} scans)")


def ros_main():
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Imu, PointCloud2, PointField
    from tf2_msgs.msg import TFMessage

    rclpy.init()
    node = rclpy.create_node("mujoco_slam_sim")
    pub_cloud = node.create_publisher(PointCloud2, "/sim/lidar/points", 10)
    pub_imu = node.create_publisher(Imu, "/sim/imu", 200)
    pub_gt = node.create_publisher(Odometry, "/sim/ground_truth", 200)
    pub_tf = node.create_publisher(TFMessage, "/tf", 100)
    pub_clock = node.create_publisher(Clock, "/clock", 10)
    sim = Sim()
    dt = sim.m.opt.timestep
    fields = [PointField(name=n, offset=o, datatype=t, count=1) for n, o, t in
              [("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 12, 7), ("time", 16, 7), ("ring", 20, 4)]]
    ptype = np.dtype({"names": ["x", "y", "z", "intensity", "time", "ring"],
                      "formats": ["<f4", "<f4", "<f4", "<f4", "<f4", "<u2"], "offsets": [0, 4, 8, 12, 16, 20], "itemsize": 24})

    def stamp(t):
        s = T0 + t; sec = int(s)
        return sec, int(round((s - sec) * 1e9))

    node.get_logger().info(f"loop {L:.2f} m, total {T_END:.1f} s (sim time starts at {T0})")
    wall0 = time.perf_counter()
    for i in range(int(T_END / dt) + 1):
        t, scan_done = sim.step()
        sec, ns = stamp(t)
        if i % IMU_EVERY == 0:
            c = Clock(); c.clock.sec, c.clock.nanosec = sec, ns; pub_clock.publish(c)
            acc, gyr = sim.imu_reading()
            msg = Imu(); msg.header.stamp.sec, msg.header.stamp.nanosec = sec, ns; msg.header.frame_id = "sim_imu"
            msg.orientation_covariance[0] = -1.0
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = map(float, gyr)
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = map(float, acc)
            pub_imu.publish(msg)
        if i % GT_EVERY == 0 or i % TF_EVERY == 0:
            p, q = sim.gt_pose()
            if i % GT_EVERY == 0:
                o = Odometry(); o.header.stamp.sec, o.header.stamp.nanosec = sec, ns
                o.header.frame_id, o.child_frame_id = "world", "sim_imu_gt"
                o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = map(float, p)
                o.pose.pose.orientation.w, o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z = map(float, q)
                pub_gt.publish(o)
            if i % TF_EVERY == 0:
                tf = TransformStamped(); tf.header.stamp.sec, tf.header.stamp.nanosec = sec, ns
                tf.header.frame_id, tf.child_frame_id = "world", "sim_imu_gt"
                tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, p)
                tf.transform.rotation.w, tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z = map(float, q)
                pub_tf.publish(TFMessage(transforms=[tf]))
        if scan_done:
            pts, rel, ring, t_start = sim.take_scan()
            arr = np.zeros(len(pts), ptype)
            arr["x"], arr["y"], arr["z"] = pts.T; arr["intensity"] = 100.0; arr["time"] = rel; arr["ring"] = ring
            msg = PointCloud2(); msg.header.stamp.sec, msg.header.stamp.nanosec = stamp(t_start)
            msg.header.frame_id = "sim_lidar"; msg.height, msg.width = 1, len(arr); msg.fields = fields
            msg.is_bigendian, msg.point_step, msg.row_step, msg.is_dense = False, 24, 24 * len(arr), True
            msg.data = arr.tobytes()
            pub_cloud.publish(msg)
        lag = (i + 1) * dt - (time.perf_counter() - wall0)      # real-time pacing
        if lag > 0:
            time.sleep(lag)
    node.get_logger().info(f"done: {T_END:.1f} s sim in {time.perf_counter() - wall0:.1f} s wall")
    node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    check() if "--check" in sys.argv else ros_main()
