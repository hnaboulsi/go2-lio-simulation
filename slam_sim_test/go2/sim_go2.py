"""MuJoCo Go2 walking sim for testing FAST-LIO with the real-robot setup.

- Robot: MuJoCo Menagerie unitree_go2 (third_party/, see fetch_assets.sh) in slam_sim_test/world.xml's room
  (room geoms made collidable). Torque motors driven by PD (kp 20, kd 0.5, +-23.5 Nm) as in rl_sar.
- Walking: rl_sar's pretrained Go2 policy (robot_lab, IsaacLab-trained, Apache-2.0), 50 Hz, physics 500 Hz.
  Commands come from a path follower on a circle (radius 2.2 m, 13.8 m, counter-clockwise), like a joystick.
  Timeline: settle 1 s (not published) -> stand 5 s -> walk until one full lap -> 1 s zero command -> stand 5 s.
  Standing = hold default joint pose with rl_sar's fixed gains (kp 80, kd 3), as rl_sar's state machine does;
  the policy steps in place at zero command, so it only runs while walking and for 1 s to come to a stop.
- L1 lidar + L1 IMU rigidly on the trunk at the real Go2 pose: lidar at Unitree's radar_joint position
  (0.28945, 0, -0.046825), rotation R_IB.T @ R_IL from scripts/go2_frames.py (notes: gyro vs robot_odom and the
  CMU lidar mount); IMU = lidar origin + Unitree's documented IMU offset [-0.007698, -0.014655, 0.00667] (lidar
  frame), rotation R_IB.T.
- Lidar model ("L1-like"): 21,600 points/s over the sensor's +z hemisphere (360 x 90 deg), non-repetitive
  (R2 low-discrepancy) pattern, 10 Hz sweeps, 1 cm range noise, 30 m max. Rays see the room and the dog's legs
  (not the trunk the sensor sits on). Published like the Go2's /utlidar/cloud: x,y,z,intensity,ring,time.
- L1 IMU: MuJoCo accelerometer + gyro at the IMU site, 250 Hz, noise 0.02 m/s^2 / 0.002 rad/s.
Topics: /utlidar/cloud, /utlidar/imu (the real names, so config/go2_fastlio.yaml is used unchanged),
/sim/ground_truth (trunk pose, 250 Hz), /tf (world->base_gt), /tf_static (base_gt->utlidar_lidar/imu), /clock.
--env NAME: one of envs.py's worlds and scripted routes (stand / walk to points / turn in place), with the sensors
  set to the real L1 as measured on the Go2 bags (envs.REAL_L1: 14.6 Hz scans, 2 cm range noise, IMU noise and gyro
  bias, 10 m max range unless --max-range). Without --env: the original room lap and sensor model, unchanged.
  It also publishes /utlidar/robot_odom (twist only): true base velocity x leg_scale (0.8 = the real under-count) + noise.
Usage: python sim_go2.py [--check] [--env NAME] [--seed N] [--max-range M] [--leg-scale S]
"""
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from go2_frames import P_BI, P_BL, R_IB, R_IL  # noqa: E402

GO2_XML = REPO / "third_party/mujoco_menagerie/unitree_go2/go2.xml"
POLICY = REPO / "third_party/rl_sar_go2_robot_lab"
DT, POLICY_EVERY, IMU_EVERY, GT_EVERY, TF_EVERY = 0.002, 10, 2, 2, 5
SCAN_STEPS = 50                                  # 100 ms sweep
ACC_NOISE, GYR_NOISE, GYR_BIAS, ACC_SCALE, RANGE_NOISE, MAX_RANGE = 0.02, 0.002, np.zeros(3), 1.0, 0.01, 30.0
T_MAX = 90.0
LEG = None     # env mode: (scale, noise m/s, rng) for the fake /utlidar/robot_odom twist
L1_RATE = 21600.0                                # points / s
T0 = 1000.0
STILL, V_WALK, R_LOOP, CENTER = 5.0, 0.5, 2.2, np.array([0.0, 0.0])
STOP = 1.0     # s of policy with zero command after the lap, before switching to the fixed stand
SETTLE = 1.0   # s after spawn (dog drops ~2 cm onto its feet); not published, so the recorded stand is really still
RNG = np.random.default_rng(0)

R_BL = R_IB.T @ R_IL                             # trunk <- lidar
R_BI = R_IB.T                                    # trunk <- L1 IMU


def mat2quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel()); return q


def build_model(geoms=None, handler=False):
    """geoms: list of XML-style attribute dicts; default = slam_sim_test/world.xml's room.
    handler: add a person (1.7 m cylinder, seen by the lidar, no collisions) moved by Go2Sim to trail the dog."""
    spec = mujoco.MjSpec.from_file(str(GO2_XML))
    spec.option.timestep = DT
    if geoms is None:
        geoms = [g.attrib for g in ET.parse(HERE.parent / "world.xml").getroot().find("worldbody").findall("geom")]
    for a in geoms:
        geom = spec.worldbody.add_geom()
        geom.name = a["name"]
        geom.type = {"plane": mujoco.mjtGeom.mjGEOM_PLANE, "box": mujoco.mjtGeom.mjGEOM_BOX,
                     "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}[a.get("type", "sphere")]
        size = [float(v) for v in a["size"].split()]
        geom.size = size + [0.0] * (3 - len(size))
        geom.pos = [float(v) for v in a.get("pos", "0 0 0").split()]
        if "euler" in a:
            e = np.radians([float(v) for v in a["euler"].split()])
            q = np.zeros(4); mujoco.mju_euler2Quat(q, e, "xyz"); geom.quat = q
        geom.rgba = [float(v) for v in a.get("rgba", "0.75 0.72 0.65 1").split()]
        geom.group, geom.contype, geom.conaffinity, geom.condim = 0, 1, 1, 3
        geom.friction = [1.0, 0.005, 0.0001]
    if handler:
        h = spec.worldbody.add_body(name="handler", mocap=True, pos=[0, 0, 0.85])
        g = h.add_geom(name="handler", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.2, 0.85, 0], rgba=[0.8, 0.4, 0.3, 1])
        g.group, g.contype, g.conaffinity = 0, 0, 0
    base = spec.body("base")
    base.add_site(name="l1_lidar", pos=P_BL, quat=mat2quat(R_BL))
    base.add_site(name="l1_imu", pos=P_BI, quat=mat2quat(R_BI))
    for name, typ in (("l1_acc", mujoco.mjtSensor.mjSENS_ACCELEROMETER), ("l1_gyro", mujoco.mjtSensor.mjSENS_GYRO)):
        spec.add_sensor(name=name, type=typ, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="l1_imu")
    return spec.compile()


class Go2Sim:
    def __init__(self, env=None):
        self.m = build_model(env and env["geoms"], bool(env and env.get("handler"))); self.d = mujoco.MjData(self.m); m = self.m
        self.handler = m.body("handler").mocapid[0] if env and env.get("handler") else None
        cfg = yaml.safe_load((POLICY / "base.yaml").read_text())["go2"]
        cfg.update(yaml.safe_load((POLICY / "config.yaml").read_text())["go2/robot_lab"])
        self.cfg = cfg
        self.policy = torch.jit.load(str(POLICY / "policy.pt")).eval()
        names = cfg["joint_names"]                                  # policy order: FR, FL, RR, RL
        jid = [m.joint(n).id for n in names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid]); self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.act = np.array([[a for a in range(m.nu) if m.actuator_trnid[a, 0] == j][0] for j in jid])
        self.default = np.array(cfg["default_dof_pos"]); self.scale = np.array(cfg["action_scale"])
        self.kp, self.kd = np.array(cfg["rl_kp"]), np.array(cfg["rl_kd"]); self.tau_max = np.array(cfg["torque_limits"])
        self.kp_fix, self.kd_fix = np.array(cfg["fixed_kp"]), np.array(cfg["fixed_kd"])
        self.actions = np.zeros(12); self.target = self.default.copy(); self.cmd = np.zeros(3)
        self.base = m.body("base").id; self.lid = m.site("l1_lidar").id; self.imu = m.site("l1_imu").id
        # start pose: on the circle at its lowest point, facing +x, joints at default
        start, yaw0 = (env["start"][:2], env["start"][2]) if env else (CENTER + [0.0, -R_LOOP], 0.0)
        self.d.qpos[:3] = [start[0], start[1], 0.32]; self.d.qpos[3:7] = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
        self.route, self.k = (env["route"], -1) if env else (None, None)
        self.d.qpos[self.qadr] = self.default
        mujoco.mj_forward(m, self.d)
        self.phase, self.lap_angle, self.prev_ang, self.t_walk_end = "stand_start", 0.0, None, None
        self.ray_n, self.scan = 0, []
        self.group = np.array([1, 0, 1, 0, 0, 0], np.uint8)        # room (0) + robot visual meshes (2)

    # --- walking ---
    def yaw(self):
        w, x, y, z = self.d.qpos[3:7]; return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def route_command(self, t):
        """Scripted route (envs.py), like a joystick operator: ("stand", s), ("goto", x, y, speed), ("turn", deg, rad/s)."""
        if self.k == -1:                                             # initial stand
            if t < SETTLE + STILL:
                return np.zeros(3)
            self.k, self.seg_t, self.t_walk_start, self.yaw_acc, self.prev_yaw = 0, t, t, 0.0, self.yaw()
        if self.k >= len(self.route):                                # route done: end like the lap does
            if self.t_walk_end is None:
                self.t_walk_end = t
            self.phase = "stop" if t < self.t_walk_end + STOP else "stand_end"
            return np.zeros(3)
        step, y = self.route[self.k], self.yaw()
        self.yaw_acc += (y - self.prev_yaw + np.pi) % (2 * np.pi) - np.pi; self.prev_yaw = y
        ramp = min(1.0, (t - self.seg_t) / 0.5)
        if step[0] == "stand":                                       # 1 s of zero command, then the fixed stand
            self.phase = "stop" if t < self.seg_t + STOP else "pause"
            cmd, finished = np.zeros(3), t >= self.seg_t + step[1]
        elif step[0] == "goto":
            dxy = np.array(step[1:3]) - self.d.qpos[:2]
            err = (np.arctan2(dxy[1], dxy[0]) - y + np.pi) % (2 * np.pi) - np.pi
            self.phase = "walk"
            cmd = np.array([step[3] * ramp * max(0.0, np.cos(err)) ** 2, 0.0, np.clip(2.0 * err, -1.0, 1.0)])
            finished = np.linalg.norm(dxy) < 0.15
        else:                                                        # turn in place
            left = np.radians(step[1]) - self.yaw_acc; self.phase = "walk"
            cmd, finished = np.array([0.0, 0.0, ramp * np.clip(3.0 * left, -step[2], step[2])]), abs(left) < np.radians(4)
        if finished:
            self.k, self.seg_t, self.yaw_acc = self.k + 1, t, 0.0
        return cmd

    def command(self, t):
        if self.route is not None:
            return self.route_command(t)
        p = self.d.qpos[:2] - CENTER
        ang = np.arctan2(p[1], p[0])
        if self.prev_ang is not None and self.phase == "walk":
            self.lap_angle += (ang - self.prev_ang + np.pi) % (2 * np.pi) - np.pi
        self.prev_ang = ang
        if self.phase == "stand_start" and t >= SETTLE + STILL:
            self.phase, self.t_walk_start = "walk", t
        if self.phase == "walk" and self.lap_angle >= 2 * np.pi:
            self.phase, self.t_walk_end = "stop", t
        if self.phase == "stop" and t >= self.t_walk_end + STOP:
            self.phase = "stand_end"
        if self.phase != "walk":
            return np.zeros(3)
        ramp = min(1.0, (t - self.t_walk_start) / 1.0)
        heading_err = (ang + np.pi / 2 - self.yaw() + np.pi) % (2 * np.pi) - np.pi
        radial_err = np.linalg.norm(p) - R_LOOP                      # >0: outside -> turn left more
        wz = V_WALK / R_LOOP + 1.0 * heading_err + 0.8 * radial_err
        return np.array([V_WALK * ramp, 0.0, np.clip(wz, -0.8, 0.8)])

    def policy_step(self, t):
        d = self.d
        self.cmd = self.command(t)
        q = d.qpos[3:7]                                              # w x y z, trunk
        Rwb = np.zeros(9); mujoco.mju_quat2Mat(Rwb, q); Rwb = Rwb.reshape(3, 3)
        obs = np.concatenate([d.qvel[3:6] * self.cfg["ang_vel_scale"],            # body-frame angular velocity
                              Rwb.T @ [0, 0, -1.0],                                # projected gravity
                              self.cmd * np.array(self.cfg["commands_scale"]),
                              (d.qpos[self.qadr] - self.default) * self.cfg["dof_pos_scale"],
                              d.qvel[self.vadr] * self.cfg["dof_vel_scale"], self.actions])
        obs = np.clip(obs, -self.cfg["clip_obs"], self.cfg["clip_obs"])
        with torch.no_grad():
            a = self.policy(torch.tensor(obs, dtype=torch.float32)[None])[0].numpy()
        self.actions = np.clip(a, self.cfg["clip_actions_lower"], self.cfg["clip_actions_upper"])
        self.target = self.default + self.actions * self.scale

    def step(self, i):
        """one physics step; returns (t, scan_done). Sensor/site readings belong to time t."""
        m, d = self.m, self.d
        t = d.time
        if i % POLICY_EVERY == 0:
            self.policy_step(t)
        if self.phase in ("walk", "stop"):
            tau = self.kp * (self.target - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr]
        else:                                        # fixed stand: hold the default pose (rl_sar fixed gains)
            self.actions[:] = 0.0; self.target = self.default.copy()
            tau = self.kp_fix * (self.default - d.qpos[self.qadr]) - self.kd_fix * d.qvel[self.vadr]
        d.ctrl[self.act] = np.clip(tau, -self.tau_max, self.tau_max)
        if self.handler is not None:     # a person holding the cable: trails 1 m behind-left of the dog, 1 s lag
            y = self.yaw(); want = d.qpos[:2] + np.array([[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]]) @ [-0.8, 0.6]
            hp = d.mocap_pos[self.handler]
            hp[:2] = want if t == 0 else hp[:2] + (want - hp[:2]) * DT / 1.0
        mujoco.mj_step(m, d)
        k = i % SCAN_STEPS
        n_new = int((i + 1) * L1_RATE * DT) - int(i * L1_RATE * DT)
        if n_new:
            idx = self.ray_n + np.arange(n_new); self.ray_n += n_new
            u, v = (idx * 0.7548776662466927) % 1.0, (idx * 0.5698402909980532) % 1.0   # R2 sequence
            az, el = 2 * np.pi * u, np.arcsin(v)                                          # uniform over +z hemisphere
            dl = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
            Rwl = d.site_xmat[self.lid].reshape(3, 3)
            gid = np.zeros(n_new, np.int32); dist = np.zeros(n_new)
            mujoco.mj_multiRay(m, d, d.site_xpos[self.lid].copy(), (dl @ Rwl.T).ravel(), self.group, 1, self.base,
                               gid, dist, None, n_new, MAX_RANGE)
            ok = gid >= 0
            r = dist[ok] + RNG.normal(0, RANGE_NOISE, ok.sum())
            ring = np.minimum((np.degrees(el[ok]) / 7.5).astype(int), 11)
            self.scan.append((dl[ok] * r[:, None], np.full(ok.sum(), t), ring, gid[ok]))
        return t, k == SCAN_STEPS - 1

    def take_scan(self):
        pts = np.concatenate([s[0] for s in self.scan]); ts = np.concatenate([s[1] for s in self.scan])
        ring = np.concatenate([s[2] for s in self.scan]); gid = np.concatenate([s[3] for s in self.scan])
        t0 = self.scan[0][1][0] if len(self.scan[0][1]) else ts.min(); self.scan = []
        return pts, ts - t0, ring, t0, gid

    def l1_imu(self, noise=True):
        acc, gyr = self.d.sensor("l1_acc").data.copy(), self.d.sensor("l1_gyro").data.copy()
        if noise:
            acc = ACC_SCALE * acc + RNG.normal(0, ACC_NOISE, 3); gyr += GYR_BIAS + RNG.normal(0, GYR_NOISE, 3)
        return acc, gyr

    def done(self, t):
        return self.t_walk_end is not None and t >= self.t_walk_end + STOP + STILL


def check(env=None):
    """No ROS: does it stand, walk one lap (or the env's route) and stop? IMU peaks, lidar point counts, timing."""
    sim = Go2Sim(env); t_wall = time.perf_counter(); i = 0
    log, accn, npts, near, selfhit = [], [], [], [], []
    robot_geoms = set(np.where(sim.m.geom_bodyid != 0)[0])
    while True:
        t, scan_done = sim.step(i); i += 1
        if i % IMU_EVERY == 0:
            accn.append((t, np.linalg.norm(sim.l1_imu(noise=False)[0]), sim.phase))
        if i % 50 == 0:
            log.append((t, *sim.d.qpos[:3], sim.yaw(), sim.phase))
        if scan_done:
            pts, rel, ring, t0, gid = sim.take_scan()
            npts.append(len(pts)); near.append(np.mean(np.linalg.norm(pts, axis=1) < 1.0))
            selfhit.append(sum(g in robot_geoms for g in gid))
        if sim.done(t) or t > T_MAX or sim.d.qpos[2] < 0.12:
            break
    keep = [r[0] >= SETTLE for r in accn]
    L = np.array([r[:5] for r in log if r[0] >= SETTLE], float); a = np.array([r[:2] for r in accn], float)[keep]
    walk = np.array([r[2] == "walk" for r in accn])[keep]
    print(f"simulated {t:.1f} s in {time.perf_counter()-t_wall:.1f} s wall; final phase {sim.phase}; trunk height min {L[:,3].min():.3f} m")
    print(f"walk {sim.t_walk_start:.1f}-{sim.t_walk_end if sim.t_walk_end else float('nan'):.1f} s; path {np.linalg.norm(np.diff(L[:,1:3],axis=0),axis=1).sum():.2f} m; "
          f"end-start {np.linalg.norm(L[-1,1:3]-L[0,1:3]):.2f} m; yaw change {np.degrees(np.unwrap(L[:,4])[-1]-L[0,4]):.0f} deg")
    print(f"stand-phase trunk drift (after settle): start {np.linalg.norm(L[L[:,0]<SETTLE+STILL][-1,1:3]-L[0,1:3])*100:.1f} cm")
    print(f"L1 IMU |acc| (no noise): stand max {a[~walk,1].max()/9.81:.2f} g, walk median {np.median(a[walk,1])/9.81:.2f} g, "
          f"walk 99.9% {np.percentile(a[walk,1],99.9)/9.81:.2f} g, walk max {a[walk,1].max()/9.81:.2f} g")
    print(f"lidar: {np.median(npts):.0f} pts/scan, {np.median(near):.0%} within 1 m, self (leg) hits median {np.median(selfhit):.0f}/scan")


def ros_main(env=None):
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Imu, PointCloud2, PointField
    from tf2_msgs.msg import TFMessage

    rclpy.init(); node = rclpy.create_node("mujoco_go2_sim")
    pub_cloud = node.create_publisher(PointCloud2, "/utlidar/cloud", 10)
    pub_imu = node.create_publisher(Imu, "/utlidar/imu", 200)
    pub_gt = node.create_publisher(Odometry, "/sim/ground_truth", 200)
    pub_leg = node.create_publisher(Odometry, "/utlidar/robot_odom", 200)
    pub_tf = node.create_publisher(TFMessage, "/tf", 100)
    pub_tfs = node.create_publisher(TFMessage, "/tf_static", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    pub_clock = node.create_publisher(Clock, "/clock", 10)
    sim = Go2Sim(env)
    fields = [PointField(name=n, offset=o, datatype=t, count=1) for n, o, t in
              [("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 16, 7), ("ring", 20, 4), ("time", 24, 7)]]
    ptype = np.dtype({"names": ["x", "y", "z", "intensity", "ring", "time"], "formats": ["<f4", "<f4", "<f4", "<f4", "<u2", "<f4"],
                      "offsets": [0, 4, 8, 16, 20, 24], "itemsize": 32})      # same layout as the Go2's /utlidar/cloud

    def stamp(t):
        s = T0 + t; sec = int(s); return sec, int(round((s - sec) * 1e9))

    def tfmsg(t, parent, child, p, q):
        tf = TransformStamped(); tf.header.stamp.sec, tf.header.stamp.nanosec = stamp(t)
        tf.header.frame_id, tf.child_frame_id = parent, child
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, p)
        tf.transform.rotation.w, tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z = map(float, q)
        return tf

    pub_tfs.publish(TFMessage(transforms=[tfmsg(0, "base_gt", "utlidar_lidar", P_BL, mat2quat(R_BL)),
                                          tfmsg(0, "base_gt", "utlidar_imu", P_BI, mat2quat(R_BI))]))
    node.get_logger().info(f"Go2 sim: stand {STILL} s, walk one lap of r={R_LOOP} m, stand {STILL} s (sim time from {T0})")
    wall0, i = time.perf_counter(), 0
    while True:
        t, scan_done = sim.step(i)
        if t < SETTLE:                                   # settle after spawn: simulate, don't publish
            sim.scan = []; i += 1; continue
        sec, ns = stamp(t)
        if i % IMU_EVERY == 0:
            c = Clock(); c.clock.sec, c.clock.nanosec = sec, ns; pub_clock.publish(c)
            acc, gyr = sim.l1_imu()
            msg = Imu(); msg.header.stamp.sec, msg.header.stamp.nanosec = sec, ns; msg.header.frame_id = "utlidar_imu"
            msg.orientation_covariance[0] = -1.0
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = map(float, gyr)
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = map(float, acc)
            pub_imu.publish(msg)
        if i % GT_EVERY == 0:
            o = Odometry(); o.header.stamp.sec, o.header.stamp.nanosec = sec, ns
            o.header.frame_id, o.child_frame_id = "world", "base_gt"
            p, q = sim.d.qpos[:3], sim.d.qpos[3:7]
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = map(float, p)
            o.pose.pose.orientation.w, o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z = map(float, q)
            pub_gt.publish(o)
            if LEG:     # Unitree-like leg odometry: base twist in base_link, under-counting speed like the real one
                scale, noise, rng = LEG; Rwb = np.zeros(9); mujoco.mju_quat2Mat(Rwb, q)
                v = scale * (Rwb.reshape(3, 3).T @ sim.d.qvel[:3]) + rng.normal(0, noise, 3)
                w = sim.d.qvel[3:6] + rng.normal(0, 0.01, 3)
                lo = Odometry(); lo.header.stamp = o.header.stamp; lo.header.frame_id, lo.child_frame_id = "odom", "base_link"
                lo.twist.twist.linear.x, lo.twist.twist.linear.y, lo.twist.twist.linear.z = map(float, v)
                lo.twist.twist.angular.x, lo.twist.twist.angular.y, lo.twist.twist.angular.z = map(float, w)
                pub_leg.publish(lo)
        if i % TF_EVERY == 0:
            pub_tf.publish(TFMessage(transforms=[tfmsg(t, "world", "base_gt", sim.d.qpos[:3], sim.d.qpos[3:7])]))
        if scan_done:
            pts, rel, ring, t_start, _ = sim.take_scan()
            arr = np.zeros(len(pts), ptype)
            arr["x"], arr["y"], arr["z"] = pts.T; arr["intensity"] = 100.0; arr["ring"] = ring; arr["time"] = rel
            msg = PointCloud2(); msg.header.stamp.sec, msg.header.stamp.nanosec = stamp(t_start)
            msg.header.frame_id = "utlidar_lidar"; msg.height, msg.width = 1, len(arr); msg.fields = fields
            msg.is_bigendian, msg.point_step, msg.row_step, msg.is_dense = False, 32, 32 * len(arr), True
            msg.data = arr.tobytes(); pub_cloud.publish(msg)
        i += 1
        if sim.done(t) or t > T_MAX or sim.d.qpos[2] < 0.12:
            break
        lag = i * DT - (time.perf_counter() - wall0)
        if lag > 0:
            time.sleep(lag)
    node.get_logger().info(f"done at sim t={t:.1f} s (phase {sim.phase}, trunk z {sim.d.qpos[2]:.2f} m) in {time.perf_counter()-wall0:.1f} s wall")
    node.destroy_node(); rclpy.shutdown()


def configure(argv):
    """--env NAME [--seed N] [--max-range M]: that world + route with the real-L1 sensor model (envs.REAL_L1)."""
    global SCAN_STEPS, ACC_NOISE, GYR_NOISE, GYR_BIAS, ACC_SCALE, RANGE_NOISE, MAX_RANGE, T_MAX, RNG, LEG
    if "--env" not in argv:
        return None
    import envs
    arg = lambda k, d: type(d)(argv[argv.index(k) + 1]) if k in argv else d
    env = envs.ENVS[arg("--env", "")]
    c = envs.REAL_L1
    SCAN_STEPS, ACC_NOISE, GYR_NOISE, ACC_SCALE, RANGE_NOISE = c["scan_steps"], c["acc_noise"], c["gyr_noise"], c["acc_scale"], c["range_noise"]
    GYR_BIAS, MAX_RANGE, T_MAX = np.array(c["gyr_bias"]), arg("--max-range", c["max_range"]), env["t_max"]
    RNG = np.random.default_rng(arg("--seed", 0))
    LEG = (arg("--leg-scale", c["leg_scale"]), c["leg_noise"], np.random.default_rng(arg("--seed", 0) + 1000))  # own rng: lidar/IMU noise unchanged
    return env


if __name__ == "__main__":
    ENV = configure(sys.argv)
    check(ENV) if "--check" in sys.argv else ros_main(ENV)
