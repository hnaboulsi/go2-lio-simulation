"""Evaluate FAST-LIO on the walking Go2 sim against MuJoCo ground truth (same metrics as slam_sim_test/).

Ground truth is the trunk pose (/sim/ground_truth); FAST-LIO estimates the L1 IMU pose, so the trunk pose is
moved to the L1 IMU with the known mount (sim_go2.P_BI, R_BI) before comparing.
Writes into slam_sim_test/go2/: gt_trunk.tum, gt_imu.tum, fastlio.tum, ape.txt/ape.zip (evo_ape -a), gap.csv,
startup_slide.csv, imu_peaks.csv, path_xy.png, map_topdown.png.
Usage: python evaluate_go2.py <map_cloud_bag>
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
os.environ["HOME"] = str(DIR.parent.parent / ".cache" / "evo_home")   # evo writes ~/.evo; keep it in the repo
Path(os.environ["HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from rosbags.highlevel import AnyReader  # noqa: E402
from rosbags.typesys import Stores, get_typestore  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

sys.path.insert(0, str(DIR))
from sim_go2 import P_BI, R_BI  # noqa: E402

TS = get_typestore(Stores.ROS2_HUMBLE)
G = 9.81


def read(bag, topic):
    rows = []
    with AnyReader([bag], default_typestore=TS) as r:
        for c, _, raw in r.messages(connections=[c for c in r.connections if c.topic == topic]):
            m = r.deserialize(raw, c.msgtype); t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if c.msgtype == "nav_msgs/msg/Odometry":
                p, q = m.pose.pose.position, m.pose.pose.orientation
                rows.append((t, p.x, p.y, p.z, q.x, q.y, q.z, q.w))
            else:
                a = m.linear_acceleration; rows.append((t, a.x, a.y, a.z))
    return np.array(rows)


def to_T(row):
    T = np.eye(4); T[:3, :3] = Rot.from_quat(row[4:8]).as_matrix(); T[:3, 3] = row[1:4]; return T


def from_T(t, T):
    return np.array([t, *T[:3, 3], *Rot.from_matrix(T[:3, :3]).as_quat()])


bag = DIR / "bag"
gt_trunk = read(bag, "/sim/ground_truth"); lio = read(bag, "/Odometry"); imu = read(bag, "/utlidar/imu")
T_BI = np.eye(4); T_BI[:3, :3] = R_BI; T_BI[:3, 3] = P_BI
gt = np.array([from_T(r[0], to_T(r) @ T_BI) for r in gt_trunk])          # true L1-IMU pose in world
for name, arr in (("gt_trunk.tum", gt_trunk), ("gt_imu.tum", gt), ("fastlio.tum", lio)):
    np.savetxt(DIR / name, arr, fmt="%.9f")
print(f"ground truth: {len(gt)} poses {gt[0,0]:.2f}..{gt[-1,0]:.2f} s; FAST-LIO: {len(lio)} poses {lio[0,0]:.2f}..{lio[-1,0]:.2f} s")

# --- evo APE (SE(3) Umeyama alignment) against the true L1-IMU pose ---
cmd = ["evo_ape", "tum", str(DIR / "gt_imu.tum"), str(DIR / "fastlio.tum"), "-a", "--t_max_diff", "0.003",
       "--save_results", str(DIR / "ape.zip"), "--no_warnings"]
(DIR / "ape.zip").unlink(missing_ok=True)
out = subprocess.run(cmd, capture_output=True, text=True)
(DIR / "ape.txt").write_text("$ " + " ".join(cmd).replace(str(DIR) + "/", "") + "\n\n" + out.stdout + out.stderr)
print(out.stdout[-700:], out.stderr[-400:])

gt_at = lambda t: gt[np.argmin(np.abs(gt[:, 0] - t))]
rel = lambda a, b: np.linalg.inv(to_T(a)) @ to_T(b)
yaw = lambda T: np.degrees(Rot.from_matrix(T[:3, :3]).as_euler("ZYX")[0])


def write_csv(name, row):
    row = {k: (round(float(v), 4) if not isinstance(v, str) else v) for k, v in row.items()}
    with open(DIR / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)
    print(name, row)
    return row


# --- start-to-end gap (relative pose first -> last), FAST-LIO vs ground truth at the same stamps ---
R_lio, R_gt = rel(lio[0], lio[-1]), rel(gt_at(lio[0, 0]), gt_at(lio[-1, 0]))
E = np.linalg.inv(R_gt) @ R_lio
gap = write_csv("gap.csv", dict(fastlio_gap_m=np.linalg.norm(R_lio[:3, 3]), fastlio_gap_yaw_deg=yaw(R_lio),
                                gt_gap_m=np.linalg.norm(R_gt[:3, 3]), gt_gap_yaw_deg=yaw(R_gt),
                                gap_error_m=np.linalg.norm(E[:3, 3]), gap_error_xy_m=np.linalg.norm(E[:2, 3]),
                                gap_error_z_m=E[2, 3], gap_error_yaw_deg=yaw(E),
                                path_length_gt_m=np.linalg.norm(np.diff(gt[:, 1:4], axis=0), axis=1).sum(),
                                path_length_fastlio_m=np.linalg.norm(np.diff(lio[:, 1:4], axis=0), axis=1).sum()))

# --- startup slide: first 2 s after FAST-LIO's first pose (dog standing still) ---
m2 = lio[:, 0] <= lio[0, 0] + 2.0
d_lio = np.linalg.norm(lio[m2, 1:4] - lio[0, 1:4], axis=1)
d_gt = np.array([np.linalg.norm(gt_at(t)[1:4] - gt_at(lio[0, 0])[1:4]) for t in lio[m2, 0]])
write_csv("startup_slide.csv", dict(window_s=2.0, fastlio_max_disp_m=d_lio.max(), fastlio_disp_at_2s_m=d_lio[-1],
                                    gt_max_disp_m=d_gt.max(), poses=int(m2.sum())))

# --- IMU peaks on the published /utlidar/imu (with noise), split by phase using trunk speed ---
v = np.linalg.norm(np.gradient(gt_trunk[:, 1:3], gt_trunk[:, 0], axis=0), axis=1)
moving = np.interp(imu[:, 0], gt_trunk[:, 0], (v > 0.05).astype(float)) > 0.5
t_walk = imu[moving, 0]
walk = (imu[:, 0] >= t_walk.min()) & (imu[:, 0] <= t_walk.max())
an = np.linalg.norm(imu[:, 1:4], axis=1) / G
write_csv("imu_peaks.csv", dict(walk_start_s=t_walk.min() - 1000, walk_end_s=t_walk.max() - 1000,
                                walk_max_g=an[walk].max(), walk_p999_g=np.percentile(an[walk], 99.9),
                                walk_samples_over_4g=int((an[walk] > 4).sum()), walk_samples=int(walk.sum()),
                                stand_start_max_g=an[imu[:, 0] < t_walk.min()].max(), real_go2_bags_max_g="5.1 (loop_01), 5.5 (loop_02)"))

# --- top-down path vs ground truth, start-aligned (true start pose only, no fitting) ---
T_w_ci = to_T(gt_at(lio[0, 0])) @ np.linalg.inv(to_T(lio[0]))
lio_w = lio[:, 1:4] @ T_w_ci[:3, :3].T + T_w_ci[:3, 3]
err = np.linalg.norm(lio_w - np.array([gt_at(t)[1:4] for t in lio[:, 0]]), axis=1)
fig, ax = plt.subplots(figsize=(8, 7))
ax.plot(gt_trunk[:, 1], gt_trunk[:, 2], color="0.75", lw=1, label="true trunk centre")
ax.plot(gt[:, 1], gt[:, 2], "k-", lw=2.2, alpha=0.6, label=f"true L1 IMU ({gap['path_length_gt_m']:.1f} m)")
ax.plot(lio_w[:, 0], lio_w[:, 1], "C0-", lw=1.2, label=f"FAST-LIO (start-aligned, no fit); end error {gap['gap_error_m']*100:.1f} cm")
ax.plot(*gt[0, 1:3], "g^", ms=10, label="start"); ax.plot(*gt[-1, 1:3], "ks", ms=7, label="true end")
ax.plot(*lio_w[-1, :2], "C0s", ms=7, label="FAST-LIO end")
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="center", fontsize=8)
ax.set_xlabel("world x (m)"); ax.set_ylabel("world y (m)")
ax.set_title(f"Go2 sim: FAST-LIO vs ground truth (max position error {err.max()*100:.1f} cm)")
fig.tight_layout(); fig.savefig(DIR / "path_xy.png", dpi=130)

# --- map: accumulate /cloud_registered, move to world, top-down density + true outlines ---
pts = []
with AnyReader([Path(sys.argv[1])], default_typestore=TS) as r:
    for c, _, raw in r.messages(connections=[c for c in r.connections if c.topic == "/cloud_registered"]):
        m = r.deserialize(raw, c.msgtype); names = [f.name for f in m.fields]
        a = np.frombuffer(bytes(m.data), dtype=np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                          "offsets": [m.fields[names.index(n)].offset for n in "xyz"], "itemsize": m.point_step}))
        pts.append(np.stack([a["x"], a["y"], a["z"]], 1).astype(float))
P = np.concatenate(pts) @ T_w_ci[:3, :3].T + T_w_ci[:3, 3]
P = P[(P[:, 2] > 0.1) & (P[:, 2] < 2.3)]
fig, ax = plt.subplots(figsize=(10, 7.8))
h = ax.hist2d(P[:, 0], P[:, 1], bins=[np.arange(-6.5, 6.5, 0.04), np.arange(-5, 5, 0.04)], cmin=1,
              cmap="viridis", norm=matplotlib.colors.LogNorm())
mdl = mujoco.MjModel.from_xml_path(str(DIR.parent / "world.xml")); dat = mujoco.MjData(mdl); mujoco.mj_forward(mdl, dat)
for g in range(mdl.ngeom):
    if mdl.geom_group[g] != 0 or mdl.geom(g).name in ("floor", "ceiling"):
        continue
    c, Rg, s = dat.geom_xpos[g], dat.geom_xmat[g].reshape(3, 3), mdl.geom_size[g]
    if mdl.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        corners = np.array([[sx, sy, 0] for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]]) * [s[0], s[1], 0]
        xy = corners @ Rg.T + c; ax.plot(xy[:, 0], xy[:, 1], "r-", lw=0.6)
    elif mdl.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        ax.add_patch(plt.Circle(c[:2], s[0], fill=False, color="r", lw=0.6))
ax.plot(lio_w[:, 0], lio_w[:, 1], "C1-", lw=1, label="FAST-LIO path")
ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8)
ax.set_title("Go2 sim: FAST-LIO map, top-down (points 0.1-2.3 m high, start-aligned); red = true geometry")
ax.set_xlabel("world x (m)"); ax.set_ylabel("world y (m)"); fig.colorbar(h[3], ax=ax, label="points per 4 cm cell")
fig.tight_layout(); fig.savefig(DIR / "map_topdown.png", dpi=130)
print(f"map: {len(P)} points (0.1-2.3 m high) from {len(pts)} scans; max start-aligned error {err.max()*100:.1f} cm")
