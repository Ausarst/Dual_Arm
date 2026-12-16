# 新相机标定流程

棋盘沿用之前记录的：

```text
内角点：11 × 8
方格边长：20 mm
```

对应 `checkerboard_11x8_20mm.yaml`。

## 1. 数据录制

### 1.1 静态 IMU

相机静止，录 1～2 分钟；正式 Allan variance 建议 2 小时。

```bash
rosbag record -O ~/bags/calib_imu_static.bag \
  /camera/gyro_accel/sample
```

### 1.2 左右 IR 内参/双目

相机静止，移动棋盘；不要移动相机。

```bash
rosbag record -O ~/bags/calib_cam.bag \
  /camera/left_ir/image_raw \
  /camera/left_ir/camera_info \
  /camera/right_ir/image_raw \
  /camera/right_ir/camera_info
```

### 1.3 相机-IMU 外参

棋盘固定，移动相机做 6 自由度激励；至少 60 秒。

```bash
rosbag record -O ~/bags/calib_cam_imu.bag \
  /camera/left_ir/image_raw \
  /camera/left_ir/camera_info \
  /camera/right_ir/image_raw \
  /camera/right_ir/camera_info \
  /camera/gyro_accel/sample \
  /camera/gyro/imu_info \
  /camera/accel/imu_info \
  /camera/depth_to_left_ir \
  /camera/depth_to_right_ir \
  /camera/depth_to_gyro \
  /camera/depth_to_accel
```

## 2. IMU 参数文件

从新相机的 `/camera/gyro/imu_info` 和 `/camera/accel/imu_info` 读取：

```text
gyro noise_density
gyro random_walk
accel noise_density
accel random_walk
```

生成 Kalibr 用的 imu.yaml，注意各字段单位。

## 3. 相机内参和双目

```bash
rosrun kalibr kalibr_calibrate_cameras \
  --bag ~/bags/calib_cam.bag \
  --topics /camera/left_ir/image_raw /camera/right_ir/image_raw \
  --models pinhole-radtan pinhole-radtan \
  --target dag/ros_mapping/calibration/checkerboard_11x8_20mm.yaml
```

输出：

```text
camchain.yaml
```

看：

```text
重投影误差
fx/fy/cx/cy
k1/k2/p1/p2
T_c1_c2 / 基线
```

## 4. 相机-IMU 外参

```bash
rosrun kalibr kalibr_calibrate_imu_camera \
  --bag ~/bags/calib_cam_imu.bag \
  --cam camchain.yaml \
  --imu imu.yaml \
  --target dag/ros_mapping/calibration/checkerboard_11x8_20mm.yaml
```

输出：

```text
camchain-imucam.yaml
T_cam_imu
time_shift
```

## 5. 转成 ORB-SLAM3 配置

需要更新：

```yaml
Camera1.fx/fy/cx/cy
Camera1.k1/k2/p1/p2
Camera2.fx/fy/cx/cy
Camera2.k1/k2/p1/p2
Stereo.T_c1_c2 或 Stereo.b
IMU.T_b_c1
IMU.NoiseGyro/NoiseAcc/GyroWalk/AccWalk
```

注意：

- `IMU.T_b_c1` 是 body/IMU → 左相机；
- `Stereo.T_c1_c2` 是左相机 → 右相机，先确认方向；
- ORB-SLAM3 这个版本没有 `time_shift` 配置项，Kalibr 得到的时间偏移不能直接填；如果偏移明显，需要改 bag 的时间戳或改数据源同步；
- 新相机的 IMU 噪声参数可以先用 `imu_info`，再用现有 B 配置做 A/B 对比。

## 6. 验证

```bash
python3 dag/ros_mapping/tool/inspect_bag.py ~/bags/calib_cam_imu.bag
python3 dag/ros_mapping/tool/check_imu.py ~/bags/calib_imu_static.bag
python3 dag/ros_mapping/tool/check_extrinsics.py ~/bags/calib_cam_imu.bag
```

然后用新配置跑 ORB-SLAM3，确认轨迹覆盖整段，再做 TSDF。
