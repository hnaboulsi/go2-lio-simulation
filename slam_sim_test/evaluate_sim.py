"""Evaluate the FAST-LIO sim run against MuJoCo ground truth.

Reads slam_sim_test/bag (FAST-LIO /Odometry, /sim/ground_truth) and the /cloud_registered bag given as argument.
Writes into slam_sim_test/: gt.tum, fastlio.tum, ape.txt + ape.zip (evo_ape, SE(3)-aligned), gap.csv,
path_xy.png (start-aligned, no fitting), map_topdown.png.
Usage: python evaluate_sim.py <map_cloud_bag>
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
os.environ["HOME"] = str(DIR.parent / ".cache" / "evo_home")   # evo writes settings to ~/.evo; keep it in the repo
Path(os.environ["HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from rosbags.highlevel import AnyReader  # noqa: E402
from rosbags.typesys import Stores, get_typestore  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

TS = get_typestore(Stores.ROS2_HUMBLE)


def odom_tum(bag, topic):
    rows = []
    with AnyReader([bag], default_typestore=TS) as r:
        for c, _, raw in r.messages(connections=[c for c in r.connections if c.topic == topic]):
            m = r.deserialize(raw, c.msgtype); p, q = m.pose.pose.position, m.pose.pose.orientation
            rows.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w))
    return np.array(rows)


def to_T(row):
    T = np.eye(4); T[:3, :3] = Rot.from_quat(row[4:8]).as_matrix(); T[:3, 3] = row[1:4]; return T


gt = odom_tum(DIR / "bag", "/sim/ground_truth")
lio = odom_tum(DIR / "bag", "/Odometry")
np.savetxt(DIR / "gt.tum", gt, fmt="%.9f"); np.savetxt(DIR / "fastlio.tum", lio, fmt="%.9f")
print(f"ground truth: {len(gt)} poses {gt[0,0]:.2f}..{gt[-1,0]:.2f} s; FAST-LIO: {len(lio)} poses {lio[0,0]:.2f}..{lio[-1,0]:.2f} s")

# --- evo APE (SE(3) Umeyama alignment); GT is at 250 Hz so the nearest GT pose is within 2 ms ---
cmd = ["evo_ape", "tum", str(DIR / "gt.tum"), str(DIR / "fastlio.tum"), "-a", "--t_max_diff", "0.003",
       "--save_results", str(DIR / "ape.zip"), "--no_warnings"]
(DIR / "ape.zip").unlink(missing_ok=True)
out = subprocess.run(cmd, capture_output=True, text=True)
(DIR / "ape.txt").write_text("$ " + " ".join(cmd).replace(str(DIR) + "/", "") + "\n\n" + out.stdout + out.stderr)
print(out.stdout[-900:], out.stderr[-500:])

# --- start-to-end gap: relative pose first->last, FAST-LIO vs ground truth at the same stamps ---
gt_at = lambda t: gt[np.argmin(np.abs(gt[:, 0] - t))]
rel = lambda a, b: np.linalg.inv(to_T(a)) @ to_T(b)
R_lio, R_gt = rel(lio[0], lio[-1]), rel(gt_at(lio[0, 0]), gt_at(lio[-1, 0]))
yaw = lambda T: np.degrees(Rot.from_matrix(T[:3, :3]).as_euler("ZYX")[0])
E = np.linalg.inv(R_gt) @ R_lio
row = dict(fastlio_gap_m=np.linalg.norm(R_lio[:3, 3]), fastlio_gap_yaw_deg=yaw(R_lio),
           gt_gap_m=np.linalg.norm(R_gt[:3, 3]), gt_gap_yaw_deg=yaw(R_gt),
           gap_error_m=np.linalg.norm(E[:3, 3]), gap_error_xy_m=np.linalg.norm(E[:2, 3]), gap_error_z_m=E[2, 3],
           gap_error_yaw_deg=yaw(E), path_length_gt_m=np.linalg.norm(np.diff(gt[:, 1:4], axis=0), axis=1).sum(),
           path_length_fastlio_m=np.linalg.norm(np.diff(lio[:, 1:4], axis=0), axis=1).sum())
row = {k: round(float(v), 4) for k, v in row.items()}
with open(DIR / "gap.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)
print(row)

# --- FAST-LIO frame (camera_init = IMU at start) -> world, using the true start pose only (no fitting) ---
T_w_ci = to_T(gt_at(lio[0, 0])) @ np.linalg.inv(to_T(lio[0]))
lio_w = lio[:, 1:4] @ T_w_ci[:3, :3].T + T_w_ci[:3, 3]
err_t = np.linalg.norm(lio_w - np.array([gt_at(t)[1:4] for t in lio[:, 0]]), axis=1)
fig, ax = plt.subplots(figsize=(8, 6.5))
ax.plot(gt[:, 1], gt[:, 2], "k-", lw=2.5, alpha=0.5, label=f"ground truth ({row['path_length_gt_m']:.1f} m)")
ax.plot(lio_w[:, 0], lio_w[:, 1], "C0-", lw=1.2, label=f"FAST-LIO (start-aligned, no fit); end error {row['gap_error_m']*100:.1f} cm")
ax.plot(*gt[0, 1:3], "g^", ms=10, label="start"); ax.plot(*lio_w[-1, :2], "C0s", ms=7, label="FAST-LIO end")
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="center", fontsize=9)
ax.set_xlabel("world x (m)"); ax.set_ylabel("world y (m)")
ax.set_title(f"FAST-LIO vs MuJoCo ground truth (max position error {err_t.max()*100:.1f} cm)")
fig.tight_layout(); fig.savefig(DIR / "path_xy.png", dpi=130)

# --- map: accumulate /cloud_registered (camera_init frame), move to world, top-down density + true outlines ---
pts = []
with AnyReader([Path(sys.argv[1])], default_typestore=TS) as r:
    for c, _, raw in r.messages(connections=[c for c in r.connections if c.topic == "/cloud_registered"]):
        m = r.deserialize(raw, c.msgtype)
        names = [f.name for f in m.fields]
        a = np.frombuffer(bytes(m.data), dtype=np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                          "offsets": [m.fields[names.index(n)].offset for n in "xyz"], "itemsize": m.point_step}))
        pts.append(np.stack([a["x"], a["y"], a["z"]], 1)[::4].astype(float))
P = np.concatenate(pts) @ T_w_ci[:3, :3].T + T_w_ci[:3, 3]
P = P[(P[:, 2] > 0.1) & (P[:, 2] < 2.3)]                       # drop floor and ceiling
fig, ax = plt.subplots(figsize=(10, 7.8))
h = ax.hist2d(P[:, 0], P[:, 1], bins=[np.arange(-6.5, 6.5, 0.04), np.arange(-5, 5, 0.04)], cmin=1,
              cmap="viridis", norm=matplotlib.colors.LogNorm())
mdl = mujoco.MjModel.from_xml_path(str(DIR / "world.xml")); dat = mujoco.MjData(mdl); mujoco.mj_forward(mdl, dat)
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
ax.set_title("FAST-LIO map, top-down (points 0.1-2.3 m high, start-aligned to world); red = true geometry")
ax.set_xlabel("world x (m)"); ax.set_ylabel("world y (m)"); fig.colorbar(h[3], ax=ax, label="points per 4 cm cell")
fig.tight_layout(); fig.savefig(DIR / "map_topdown.png", dpi=130)
print(f"map: {len(P)} points (every 4th, 0.1-2.3 m high) from {len(pts)} scans")
