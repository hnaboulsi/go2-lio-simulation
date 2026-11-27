# Go2 LiDAR-Inertial Odometry in MuJoCo

I built this test setup at UC Berkeley's ICON Lab to measure FAST-LIO2 localization on a simulated
Unitree Go2. MuJoCo generates LiDAR, IMU, and ground-truth trajectories. ROS 2 Humble runs FAST-LIO2
with a pinned upstream revision and patches for startup covariance and leg-odometry input.

In the walking Go2 trial, the absolute position error was 2.3 cm RMSE after SE(3) alignment. The
scripted mobile-base trial measured 5.9 cm RMSE with the same alignment. These are two separate
simulation conditions. See the [trial notes](slam_sim_test/README.md) for the setup, plots, and
observed drift.

## Run the benchmarks

Use Linux x86-64 with [Pixi](https://pixi.sh/) for the pinned ROS 2, Python, and simulation
dependencies. Clone this repo with `--recurse-submodules`, then from its root run:

```bash
pixi install --locked
pixi shell
```

In the Pixi shell, apply the [FAST-LIO2 patches](patches/README.md) before building:

```bash
git -C ws/src/FAST_LIO_ROS2 apply ../../../patches/fast_lio_init_cov.patch
git -C ws/src/FAST_LIO_ROS2 apply ../../../patches/fast_lio_leg_vel.patch
(cd ws && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release)
slam_sim_test/run_sim_test.sh
slam_sim_test/go2/run_go2_test.sh
```

The Go2 runner downloads the pinned MuJoCo Menagerie model and rl_sar policy on first use. Both
runners record fresh ROS bags and write trajectory estimates and plots in their test directories.
The reference plots and scores are included with the [trial notes](slam_sim_test/README.md).
