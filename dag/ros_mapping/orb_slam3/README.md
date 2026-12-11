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

## 5. 配置对比测试

用同一段 bag 回放，避免每次运动不同。

测试配置：

```text
A: gemini336_stereo_inertial.yaml
   PinHole + T_c1_c2 + 原始噪声

B: gemini336_stereo_inertial_noise.yaml
   PinHole + T_c1_c2 + D435i 风格噪声

C: gemini336_stereo_inertial_rectified.yaml
   Rectified + Stereo.b + 原始噪声

D: gemini336_stereo_inertial_rectified_noise.yaml
   Rectified + Stereo.b + D435i 风格噪声
```

每次只改一个变量。

### 5.1 测试命令模板

```bash
source /opt/ros/noetic/setup.bash
export ROS_PACKAGE_PATH=/home/smart/Dual_Arm/orbslam/ORB_SLAM3/Examples_old/ROS:$ROS_PACKAGE_PATH

mkdir -p ~/orb_tests/A
cd ~/orb_tests/A

rosrun ORB_SLAM3 Stereo_Inertial \
  /home/smart/Dual_Arm/orbslam/ORB_SLAM3/Vocabulary/ORBvoc.txt \
  /home/smart/Dual_Arm/dag/ros_mapping/orb_slam3/gemini336_stereo_inertial.yaml \
  false \
  /camera/left/image_raw:=/camera/left_ir/image_raw \
  /camera/right/image_raw:=/camera/right_ir/image_raw \
  /imu:=/camera/gyro_accel/sample \
  2>&1 | tee orb.log
```

另一个终端：

```bash
source /opt/ros/noetic/setup.bash
rosparam set use_sim_time true

rosbag play --pause --clock \
  /home/smart/bags/gemini336_orb_live.bag \
  /camera/left_ir/image_raw:=/camera/left/image_raw \
  /camera/right_ir/image_raw:=/camera/right/image_raw \
  /camera/gyro_accel/sample:=/imu
```

等 ORB 词袋加载完，再按空格播放。  
播放结束后 Ctrl-C ORB-SLAM3，保存轨迹。

### 5.2 结果对比

```bash
wc -l ~/orb_tests/A/CameraTrajectory.txt
grep -c 'Not enough motion' ~/orb_tests/A/orb.log
grep -c 'bad imu' ~/orb_tests/A/orb.log
grep -c 'Frames set to lost' ~/orb_tests/A/orb.log
```

轨迹至少应覆盖十几秒，而不是 3 秒。  
只有轨迹稳定后，再用同一段 bag 做 TSDF。
