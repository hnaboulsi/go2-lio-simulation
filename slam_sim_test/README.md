# FAST-LIO2 in simulation (MuJoCo): scripted base (this folder) and walking Go2 (go2/, see below)

End-to-end test of this repo's FAST-LIO2 setup (Ericsii/FAST_LIO_ROS2 @ 2fffc57, RoboStack Humble) on simulated
lidar + IMU with known ground truth. Run 2026-10-10.

**Result: it runs. APE RMSE 5.9 cm (SE(3)-aligned, max 12.4 cm). Start-to-end gap 5.3 cm / 0.43° (true gap 0).**

## What was simulated
- **Sim:** MuJoCo 3.15 (pip, inside the repo's pixi env), driven by `sim_node.py`, which publishes ROS 2 topics directly. No Gazebo, no system packages.
- **World (`world.xml`):** a 12 × 9 m room with a 2.5 m ceiling. It contains a table, couch, bookshelf, cabinet, desk, 2 chairs, 2 pillars, 3 crates and a plant pot.
- **Robot:** not a Go2. It's a mobile base driven along a scripted path: x/y slide joints plus a yaw hinge, each with a position servo following the path. There are no legs, so there's no footstep vibration.
  - **IMU:** at the base centre.
  - **Lidar:** 0.15 m forward and 0.25 m above the IMU, yawed +30°. That's the known extrinsic used in `fastlio_sim.yaml`.
- **Lidar:** 16 rings (−15° to +15° in 2° steps), 0.8° azimuth (7,200 points/scan), 10 Hz, 1 cm range noise.
  - Rays are cast slice by slice during each 100 ms sweep from the lidar's pose at that instant (`mujoco.mj_multiRay`), so motion distortion and per-point `time` are real.
  - Fields: x, y, z, intensity, time (float32, seconds from the header stamp = sweep start), ring (uint16), the same layout as the Go2's `/utlidar/cloud`.
- **IMU:** MuJoCo accelerometer and gyro at 250 Hz (1 kHz physics), plus white noise of 0.02 m/s² and 0.002 rad/s. No bias.
- **Motion:** 5 s still, then one counter-clockwise rounded rectangle (4 × 2.5 m straights, 0.6 m corners, 16.8 m, ending exactly at the start). It runs at 0.6 m/s with 2 s smooth speed ramps, then 5 s still. 40 s total, run in real time (40.0 s wall).
- **FAST-LIO config (`fastlio_sim.yaml`):** a copy of `config/go2_fastlio.yaml` (including `acc_cov 10`, `blind 0.5`, `timestamp_unit 0`). Only the topics and the extrinsic differ.

## Files
| file | what |
|---|---|
| `ape.txt` | `evo_ape tum gt.tum fastlio.tum -a --t_max_diff 0.003` output |
| `gap.csv` | start-to-end gap: FAST-LIO, ground truth, and the difference (position, xy, z, yaw), plus path lengths |
| `path_xy.png` | top-down FAST-LIO path vs ground truth, start-aligned (true start pose only, no fitting) |
| `map_topdown.png` | FAST-LIO map (accumulated /cloud_registered, 0.1–2.3 m high) start-aligned to world, with the true geometry outlined in red |
| `gt.tum`, `fastlio.tum` | trajectories (true IMU-site pose; FAST-LIO IMU pose in camera_init) |
| `sim_node.py`, `world.xml`, `fastlio_sim.yaml`, `run_sim_test.sh`, `evaluate_sim.py` | everything needed to rerun |

The `/cloud_registered` bag used for the map (33 MB) is in `results/sim_map_cloud_20261011T020754Z/`, which is not in git.

## How to rerun
```
slam_sim_test/run_sim_test.sh        # ~1 min; overwrites bag/, logs/ and the outputs above
```
`python slam_sim_test/sim_node.py --check` runs the physics alone, without ROS. It reports the accelerometer at rest (expected [0 0 9.81]), the servo tracking error and points per scan.

## Results
| | value |
|---|---|
| APE RMSE (SE(3)-aligned) | 5.9 cm (mean 4.9, median 4.1, max 12.4 cm) |
| start-aligned position error | max 14.4 cm (t = 15.7 s, second corner) |
| FAST-LIO start-to-end gap | 5.3 cm (xy 5.2, z −1.0), yaw 0.43° |
| ground-truth start-to-end gap | 0.0 cm, 0.0° |
| path length | 16.73 m vs 16.77 m true |
| scans used | 396 of 399 (1 skipped during init) |

## Where it drifted
- **Startup:** most of the end gap comes from here. In the first 0.5 s after initialisation, with the robot perfectly still (ground truth moves 0.000 mm), FAST-LIO slides about 4 cm (mostly +x), then holds. About 4.5 of the 5.3 cm end gap is this. It looks like the ~0.5 m startup jump seen on the real go2_loop_02, at a smaller scale. Not investigated further.
- **The loop:** the error grows to 8 cm on average, peaking at 14.4 cm after the second corner. The heading error stays within −0.3° to +0.7°, with each corner adding at most about ±0.3°. The straights show a steady 2–6 cm sideways offset (the path sits slightly inside the true loop).
- **Map:** walls and furniture land on their true outlines, apart from a few stray points near the east wall and under the cabinet.

## What this does NOT test (why sim ≠ the Go2)
- No legs: no footstep spikes (the real cause of divergence on go2_loop_01) and no body vibration.
- A clean lidar: 7,200 points/scan from a 16-ring, 360° pattern, versus the L1's ~1,400 floor-heavy points/scan. No dropouts or reflectivity effects, and 10 Hz instead of the L1's 14.5 Hz.
- Perfect time sync, an exactly known extrinsic, and an IMU with white noise but no bias or scale error.
- So this checks the pipeline (build, config handling, deskew via the time field, extrinsic convention, evaluation) and FAST-LIO in benign conditions. It says nothing about accuracy on the real dog.

---

# Walking Go2 run (`go2/`, 2026-10-10)

**Result:** the Go2 walks a 12-14 m loop with real leg contact. FAST-LIO2 runs on it with the **real-robot config unchanged**.
- APE RMSE **2.3 cm** (SE(3)-aligned, max 9.4 cm).
- Start-to-end gap error **10.2 cm / 0.04°**: FAST-LIO says 0.45 m, the truth is 0.35 m.
- **Startup slide** 14 cm in the first 2 s (true motion 0.4 mm).

## Setup
- **Model:** MuJoCo Menagerie `unitree_go2` (menagerie @ 0059d43, torque motors, free-floating trunk), placed in the same `world.xml` room with the room geoms made collidable. Assets are fetched into `third_party/` (not in git) by `go2/fetch_assets.sh` at pinned commits.
- **Walking controller.**
  1. **unitree_mujoco** has no locomotion controller; its examples only stand the robot up. On the real dog, walking is Unitree's closed-source sport mode.
  2. **MuJoCo Playground** ships a pretrained policy for the **Go1** only (`go1_policy.onnx`), not the Go2.
  3. **Used:** the public pretrained Go2 policy from **rl_sar** (`policy/go2/robot_lab`, IsaacLab-trained, Apache-2.0, @ 376d42c). I reproduced rl_sar's observations (body angular velocity, projected gravity, command, joint positions/velocities, last action), its 50 Hz policy rate, and PD torques (kp 20, kd 0.5, ±23.5 Nm). Physics runs at 500 Hz.
  - Velocity commands come from a path follower on a 2.2 m-radius circle (like a joystick), counter-clockwise, one lap.
  - **Standing** holds the default joint pose with rl_sar's fixed gains (kp 80, kd 3), as rl_sar's own state machine does. With a zero command the policy steps in place (up to 2.7 g), which isn't standing still.
  - Timeline: 1 s settle after spawning (not published) → stand 5 s → walk one lap (27.4 s) → 1 s of zero command to stop → stand 5 s.
- **Sensor mount (real Go2 pose):**
  - **Lidar:** at Unitree's `radar_joint` position (0.28945, 0, −0.046825) m on the trunk (unitree_ros go2_description). Its rotation is `R_IB.T @ R_IL` from `scripts/go2_frames.py`.
  - **L1 IMU:** at the lidar origin plus Unitree's documented offset [−0.007698, −0.014655, 0.00667] m (lidar frame), with rotation `R_IB.T`. It is rigid on the trunk, so footstep shocks reach it.
- **L1-like lidar:** 21,600 points/s over the sensor's +z hemisphere (360° × 90°) in a non-repeating pattern, with 10 Hz sweeps (2,160 points/scan), 1 cm range noise and 30 m max range.
  - Rays hit the room **and the dog's legs** (not the trunk the sensor sits on).
  - The cloud has the same byte layout and topic as the Go2's `/utlidar/cloud`: x, y, z, intensity, ring, time (s from the sweep start).
- **L1 IMU:** MuJoCo accelerometer and gyro, 250 Hz, `/utlidar/imu`, plus white noise (0.02 m/s², 0.002 rad/s).
- **FAST-LIO:** `config/go2_fastlio.yaml` as is: the derived 122.1° extrinsic, T = 0, `acc_cov 10`, `blind 0.5`. The sim publishes the real topic names, so no remap was needed. The true lever arm is the 1.8 cm Unitree offset; the config's T = 0 is the same small mismatch as on the real robot.
- **Bag** (`go2/bag`, zstd, 13 MB): /utlidar/cloud, /utlidar/imu, /sim/ground_truth (trunk pose, 250 Hz), /tf, /tf_static, /Odometry, /clock.

## Results
| | value |
|---|---|
| Go2 walk | 11.9 m path (trunk), true L1-IMU path 14.4 m, never fell (trunk height ≥ 0.29 m), ends 0.35 m from start, +4.1° heading |
| FAST-LIO | runs, 380 poses of 383 scans (1 skipped at init) |
| APE RMSE (SE(3)-aligned, vs true L1 IMU pose) | 2.3 cm (mean 2.0, median 1.9, max 9.4 cm) |
| start-to-end gap | FAST-LIO 0.446 m / 4.12°, truth 0.348 m / 4.07°, **error 10.2 cm / 0.04°** |
| startup slide (first 2 s, dog still) | FAST-LIO max 14.0 cm, 9.0 cm at 2 s; truth 0.04 cm |
| start-aligned position error | max 14.0 cm |

**Where it drifted:**
- **The startup slide is almost all of the error.** FAST-LIO's second pose (0.2 s after its first) is 14 cm off while the dog stands perfectly still. It then sits about 9 cm off with ±2 cm jitter, and that offset carries through the whole lap and the map. This is the third time we've seen it: 4 cm in the scripted-base sim, 14 cm here, ~0.5 m on the real go2_loop_02. Probable cause (not investigated): the first scan initialises the map on its own, and with ~2k points it's a weak reference. Startup is the main issue to look at next.
- **During the walk** the heading error stays under about 0.1°, and the end heading matches the truth to 0.04°.
- **Map:** walls and furniture land on the true outlines, shifted by the ~10 cm startup offset. Only table legs and lower furniture show up, because the upside-down L1 looks downward.
- **Leg hits in the map:** the trail of points along the path is the dog's legs. Hits at 0.5-0.6 m pass `blind 0.5`, matching the real-data finding that `blind 0.6` removes all leg hits.

**IMU footstep shocks vs the real bags** (`go2/imu_peaks.csv`, |acc| of the published `/utlidar/imu`):
| | max | samples > 4 g |
|---|---|---|
| sim walk (6.1-34.6 s) | **4.64 g** (99.9th percentile 4.49 g) | 129 of 7,112 (1.8%) |
| real go2_loop_01 | 5.1 g | 56 |
| real go2_loop_02 | 5.5 g | 23 |
| sim standing | ≤ 1.01 g | 0 |

The sim's peaks are close to real but about 0.5-0.9 g lower, and sim spikes above 4 g are more frequent. The sim IMU samples MuJoCo's instantaneous soft-contact acceleration at 250 Hz, while the real L1 IMU's internal filtering is unknown.

## Files (`go2/`)
`sim_go2.py` (sim; `--check` runs without ROS), `run_go2_test.sh` (one command: FAST-LIO, record, sim, evaluate), `evaluate_go2.py`, `fetch_assets.sh`, `fastlio_config_used.yaml`, `gt_trunk.tum`, `gt_imu.tum`, `fastlio.tum`, `ape.txt`, `gap.csv`, `startup_slide.csv`, `imu_peaks.csv`, `path_xy.png`, `map_topdown.png`. The `/cloud_registered` bag for the map is in `results/go2_sim_map_cloud_*` (not in git).

Rerun: `slam_sim_test/go2/run_go2_test.sh` (about 1 min; fetches the assets the first time).

**Still not the real robot:** a different gait (an RL policy, not Unitree's sport mode) and a simplified L1 scan pattern. Timing is perfect, the IMU has no bias or scale error, and the leg contact is MuJoCo's soft contact.
