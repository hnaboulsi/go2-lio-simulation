"""Score a FAST-LIO run on the Go2 sim against ground truth, aligned on the true start pose only (no fitting),
so any drift shows. Reads <run_dir>/bag (/Odometry, /sim/ground_truth) and fastlio.log; writes score.csv, path_xy.png.
With a replay dir (scripts/run_bag.sh of <run_dir>/bag), scores that replay's lio_odom instead and writes into it.
Verdict: good = max position error < 10 cm and heading error < 2 deg; ok = < 30 cm and < 5 deg; else FAIL.
Usage: python scripts/sim_score.py <run_dir> [replay_dir]"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "slam_sim_test/go2"))
from sim_go2 import P_BI, R_BI  # noqa: E402

run = Path(sys.argv[1]); rows = {"/Odometry": [], "/sim/ground_truth": []}
srcs = [(run / "bag", rows)]
if len(sys.argv) > 2:                                   # replay: its odometry, the sim run's ground truth
    run = Path(sys.argv[2]); srcs = [(srcs[0][0], ["/sim/ground_truth"]), (run / "lio_odom", ["/Odometry"])]
for bag, topics in srcs:
    with AnyReader([bag], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        for c, _, raw in r.messages(connections=[c for c in r.connections if c.topic in topics]):
            m = r.deserialize(raw, c.msgtype); p, q = m.pose.pose.position, m.pose.pose.orientation
            rows[c.topic].append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w))
lio, gt = np.array(rows["/Odometry"]), np.array(rows["/sim/ground_truth"])
T = lambda a: np.concatenate([np.c_[Rot.from_quat(a[:, 4:8]).as_matrix(), a[:, 1:4, None]], np.tile([[[0, 0, 0, 1]]], (len(a), 1, 1))], 1)
T_BI = np.eye(4); T_BI[:3, :3], T_BI[:3, 3] = R_BI, P_BI
gt_imu = T(gt[np.abs(gt[:, 0][None] - lio[:, 0][:, None]).argmin(1)]) @ T_BI      # true L1-IMU pose at each LIO stamp
est = (gt_imu[0] @ np.linalg.inv(T(lio[:1])[0])) @ T(lio)                         # FAST-LIO in world, true start only
e_pos = np.linalg.norm(est[:, :3, 3] - gt_imu[:, :3, 3], axis=1)
e_rot = np.degrees(Rot.from_matrix(np.transpose(gt_imu[:, :3, :3], (0, 2, 1)) @ est[:, :3, :3]).magnitude())
path = np.linalg.norm(np.diff(gt_imu[:, :3, 3], axis=0), axis=1).sum()
first2 = lio[:, 0] <= lio[0, 0] + 2
log = (run / "fastlio.log").read_text(errors="ignore") if (run / "fastlio.log").exists() else ""
verdict = "good" if e_pos.max() < 0.10 and e_rot.max() < 2 else ("ok" if e_pos.max() < 0.30 and e_rot.max() < 5 else "FAIL")
s = dict(run=run.name, duration_s=round(lio[-1, 0] - lio[0, 0], 1), path_m=round(path, 2), rmse_cm=round(100 * np.sqrt(np.mean(e_pos ** 2)), 1),
         max_cm=round(100 * e_pos.max(), 1), end_cm=round(100 * e_pos[-1], 1), max_pct_of_path=round(100 * e_pos.max() / max(path, 1e-9), 2),
         max_rot_deg=round(e_rot.max(), 2), end_rot_deg=round(e_rot[-1], 2), startup_2s_cm=round(100 * e_pos[first2].max(), 1),
         no_effective=log.count("No Effective"), verdict=verdict)
with open(run / "score.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(s)); w.writeheader(); w.writerow(s)
print(", ".join(f"{k} {v}" for k, v in s.items()))
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(gt_imu[:, 0, 3], gt_imu[:, 1, 3], "k-", lw=2, alpha=0.5, label="true L1 IMU")
ax.plot(est[:, 0, 3], est[:, 1, 3], "C0-", lw=1, label=f"FAST-LIO (start-aligned): max err {s['max_cm']} cm")
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=8); ax.set_title(run.name, fontsize=9)
fig.tight_layout(); fig.savefig(run / "path_xy.png", dpi=110)
