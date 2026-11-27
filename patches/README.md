# Patches to FAST_LIO_ROS2 (ws/src/FAST_LIO_ROS2, Ericsii @ 2fffc57)
Apply both, in this order, then rebuild. `config/go2_fastlio.yaml` relies on the second (`mapping.leg_vel_std`);
without it FAST-LIO ignores that line and runs with no leg odometry.
```bash
git -C ws/src/FAST_LIO_ROS2 apply ../../../patches/fast_lio_init_cov.patch   # startup slide
git -C ws/src/FAST_LIO_ROS2 apply ../../../patches/fast_lio_leg_vel.patch    # leg-velocity update
source setup.sh && cd ws && colcon build --packages-select fast_lio --parallel-workers 1 --cmake-args -DCMAKE_BUILD_TYPE=Release
```
Check: the FAST-LIO log prints `leg velocity update on: /utlidar/robot_odom, std 0.100 m/s`.
