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
  --candidate-hz 20
```

`--candidate-hz` 只对 `--bag` 生效，默认是 `2 * mapping.vo_hz`。`--sample-hz` 仅保留为旧命令兼容别名。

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
- `offline.candidate_hz` 是候选帧频率，默认等于 `2 * mapping.vo_hz`；它不是 VO/TSDF 处理频率；
- 大 bag 不建议直接 `--bag`，用 `rosbag play`；
- `TSDF.extract_point_cloud()` 很贵，当前每 `model_refresh_n` 个融合帧刷新一次；
- `mapping.vo_hz` 控制 VO/ICP 尝试频率，`mapping.tsdf_hz` 控制 TSDF 融合频率；
- `depth_filter` 启用空间范围过滤和中值滤波；时域滤波暂未启用；
- `--bag` 会使用离线 2f 候选帧缓冲：目标失败时尝试前后 t/2，单边成功则继续，双边失败则 tracking lost；
- 成功 VO 帧不一定都融合：还要满足 `tsdf_hz` 时间间隔，以及平移超过 `integrate_trans` 或旋转超过 `integrate_rot_deg`；
- `vo.min_keypoints`、`vo.min_depth_ratio` 在 ORB 提取后、2D 描述子匹配前做门控；
- `vo.min_blur` 默认 0，表示先只记录 blur 分数；确认场景阈值后再打开；
- `pose_gate` 会拒绝内点比例低、速度跳变或 ICP RMSE 过大的帧；
- 新日志包含 `ratio`、`rmse`、`blur`、`depth`，用于判断是 VO 还是 ICP 的问题；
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
