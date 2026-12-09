# ORB-SLAM3 Stereo-Inertial for Gemini 336

## 1. Build notes

This checkout uses `Examples_old/ROS`, not `Examples/ROS`.

Patches applied:

- main `CMakeLists.txt`: OpenCV 4.2 instead of 4.4;
- `build.sh`: `mkdir -p build`;
- `build_ros.sh`: use `Examples_old/ROS/ORB_SLAM3`;
- ROS `CMakeLists.txt`: OpenCV 4.2 + Sophus include path.

`MonoAR` may fail because of Pangolin/AR code; `Stereo_Inertial` builds successfully.

Build only the needed node:

```bash
source /opt/ros/noetic/setup.bash
export ROS_PACKAGE_PATH=/home/smart/Dual_Arm/orbslam/ORB_SLAM3/Examples_old/ROS:$ROS_PACKAGE_PATH
cd /home/smart/Dual_Arm/orbslam/ORB_SLAM3/Examples_old/ROS/ORB_SLAM3/build
make -j4 Stereo_Inertial
```

## 2. Run

```bash
source /opt/ros/noetic/setup.bash
export ROS_PACKAGE_PATH=/home/smart/Dual_Arm/orbslam/ORB_SLAM3/Examples_old/ROS:$ROS_PACKAGE_PATH

cd /home/smart/Dual_Arm/orbslam/ORB_SLAM3
rosrun ORB_SLAM3 Stereo_Inertial \
  Vocabulary/ORBvoc.txt \
  /home/smart/Dual_Arm/dag/ros_mapping/orb_slam3/gemini336_stereo_inertial.yaml \
  false
```

## 3. Play bag

```bash
rosparam set use_sim_time true
rosbag play --clock /home/smart/bags/gemini336_vio_50cm.bag \
  /camera/left_ir/image_raw:=/camera/left/image_raw \
  /camera/right_ir/image_raw:=/camera/right/image_raw \
  /camera/gyro_accel/sample:=/imu
```

## 4. Important

- The bag has no RGB; ORB-SLAM3 Stereo-Inertial only needs IR + IMU.
- `T_c1_c2` sign and `T_b_c1` direction must be verified.
- If the IR projector pattern causes tracking failure, re-record with `enable_laser:=false`.
- ORB-SLAM3 outputs poses/sparse map, not dense point cloud.
- Dense map still needs pose + depth + TSDF.
