"""Sensor rotations for the Go2's built-in L1 (see notes/bag_findings.md, "Sanity checks")."""
import numpy as np

# IMU<-base: gyro (/utlidar/imu) vs robot_odom twist, loop_01.
R_IB = np.array([[0.510113, -0.847226, 0.148296],
                 [-0.815824, -0.531214, -0.228569],
                 [0.272427, -0.004387, -0.962167]])
# IMU<-lidar (lidar pose in IMU frame), = config/go2_fastlio.yaml extrinsic_R.
R_IL = np.array([[-0.531131, -0.847226, -0.010371],
                 [0.847197, -0.531214, 0.008282],
                 [-0.012526, -0.004387, 0.999912]])
# Positions in the base (trunk) frame: lidar = Unitree go2_description radar_joint; IMU = lidar + Unitree's documented
# IMU offset in the lidar frame. The IMU sits ~0.3 m ahead of base_link, so turning in place moves it.
P_BL = np.array([0.28945, 0.0, -0.046825])
P_BI = P_BL + R_IB.T @ R_IL @ np.array([-0.007698, -0.014655, 0.00667])
