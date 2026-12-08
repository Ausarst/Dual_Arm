# VIO prototype

当前版本是 RGB-D + IMU 的 pose/velocity VIO + 离线 TSDF 融合：

- RGB-D ORB 相对位姿；
- IMU 预积分；
- 关键帧位姿/速度批量优化；
- 输出 TUM 轨迹；
- 用 VIO 关键帧位姿融合 TSDF，输出 map.ply/map.obj。

限制：

- 不优化 landmark；
- 不优化 IMU 零偏；
- 外参方向需要根据 Orbbec `depth_to_gyro` 验证；
- 目前是离线原型。

运行：

```bash
source /opt/ros/noetic/setup.bash
source /home/smart/gemini335/devel/setup.bash
cd /home/smart/Dual_Arm/dag
python3 -m ros_mapping.vio.run_bag \
  --bag ~/bags/gemini335_vio.bag \
  --config ros_mapping/vio/config.yaml \
  --out ros_mapping_out/vio
```

输出：

```text
ros_mapping_out/vio/vio_trajectory.txt
ros_mapping_out/vio/map.ply
ros_mapping_out/vio/map.obj
```

只输出轨迹、不融合 TSDF：

```bash
python3 -m ros_mapping.vio.run_bag ... --no-tsdf
```
