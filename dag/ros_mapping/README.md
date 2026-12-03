# RGB-D Multi-View Mapping Prototype

## 输入

实时：

```bash
roslaunch realsense2_camera rs_camera.launch align_depth:=true
python3 ros_mapping/mapping_node.py --config ros_mapping/config.yaml
```

rosbag（推荐 `rosbag play`，避免一次性读入内存）：

```bash
rosbag play --clock your.bag
python3 ros_mapping/mapping_node.py --config ros_mapping/config.yaml
# 3 秒没有新帧会自动结束；可用 --idle-timeout 覆盖
# python3 ros_mapping/mapping_node.py --config ros_mapping/config.yaml --idle-timeout 5
```

离线直接读 bag（小 bag）：

```bash
python3 ros_mapping/mapping_node.py \
  --config ros_mapping/config.yaml \
  --bag /path/to/your.bag \
  --sample-hz 10
```

`--sample-hz` 只对 `--bag` 生效；默认从 `config.yaml` 的 `offline.sample_hz` 读取。

## 输出

```text
ros_mapping_out/
├── map.ply
├── map.obj
├── trajectory.txt
└── object.ply    # 接入 YOLO/SAM2 后
```

## 说明

- 第一版假设物体静止；
- 先整帧 VO/ICP，最后再分割；
- `ObjectSegmenter` 是 YOLO/SAM2 的接口占位，需要自行接入；
- 参数是起始值，未实测；
- 大 bag 不建议直接 `--bag`，用 `rosbag play`；
- `TSDF.extract_point_cloud()` 很贵，当前每 `model_refresh_n` 帧刷新一次；
- 如果仍然太慢，先调 `point_stride`、`model_refresh_n`、`model_voxel`。

## 工具：打开 PLY

```bash
python3 ros_mapping/tool/show_ply.py ros_mapping_out/map.ply
```

可选：

```bash
# 体素降采样 + 点大小 + 保存截图
python3 ros_mapping/tool/show_ply.py ros_mapping_out/map.ply \
  --voxel 0.01 --point-size 2.5 --save ros_mapping_out/map.png
```

如果 PLY 有三角面，默认按 mesh 显示；加 `--no-mesh` 强制按点云显示。
