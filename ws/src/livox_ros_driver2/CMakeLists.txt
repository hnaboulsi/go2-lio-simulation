# Message definitions only, so FAST_LIO builds without the Livox driver/SDK.
# msg/*.msg copied from https://github.com/Livox-SDK/livox_ros_driver2 at 21445540f0d100dc86a7e6df312dd70bbdb4afdf
cmake_minimum_required(VERSION 3.8)
project(livox_ros_driver2)
find_package(ament_cmake REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME} "msg/CustomPoint.msg" "msg/CustomMsg.msg" DEPENDENCIES std_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
