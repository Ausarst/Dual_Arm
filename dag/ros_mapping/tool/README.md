# 检测工具与流程

这些工具只读取 rosbag，不启动相机。

## 1. 先检查 bag 完整性

```bash
python3 ros_mapping/tool/inspect_bag.py ~/bags/gemini335_stereo_imu.bag
```

重点看：

- color/depth 频率是否约 30 Hz；
- left_ir/right_ir 频率是否约 30 Hz；
- IMU 是否约 200 Hz；
- color-depth、left-right、color-IMU 时间差；
- IMU 覆盖范围外有多少图像；
- 外参话题是否存在。

当前只有 RGB-D 的 bag 会显示：

```text
left_ir missing
right_ir missing
depth_to_left_ir 0
depth_to_right_ir 0
```

这种 bag 不能做 Stereo-Inertial。

## 2. 静态 IMU

先静止录 1～2 分钟：

```bash
rosbag record -O ~/bags/imu_static.bag /camera/gyro_accel/sample
```

检查：

```bash
python3 ros_mapping/tool/check_imu.py ~/bags/imu_static.bag
```

看：

- 频率是否接近 200 Hz；
- 最大时间间隔；
- 陀螺仪均值/标准差；
- 加速度均值/标准差；
- 重力模长是否接近 9.81。

更严格的 Allan variance 用 `allan_variance_ros` 或 `imu_utils`。

## 3. 深度精度

把平整哑光板垂直放在相机前，记录真实距离：

```bash
python3 ros_mapping/tool/check_depth.py \
  --bag ~/bags/depth_1m.bag \
  --distance 1.0
```

分别在 0.3、0.5、0.8、1.0、1.5、2.0、3.0 m 各录一段。

看：

- ROI 有效深度比例；
- 深度中位数；
- 深度标准差；
- 与真实距离的误差。

注意：`check_depth.py` 假设中心 ROI 是平面，不要对着复杂物体测。

## 4. 外参和双目基线

```bash
python3 ros_mapping/tool/check_extrinsics.py ~/bags/gemini335_stereo_imu.bag
```

检查：

- `depth_to_color`；
- `depth_to_left_ir`；
- `depth_to_right_ir`；
- `depth_to_gyro`；
- `depth_to_accel`；
- 左到右基线。

如果这些话题缺失，Stereo-Inertial 和 VIO 都不能正确配置。

## 5. 双目视差粗检

```bash
python3 ros_mapping/tool/check_stereo.py ~/bags/gemini335_stereo_imu.bag
```

看：

- 左右图像是否成对；
- 视差有效比例；
- 视差中位数。

这是未校正图像的粗检。  
正式结果必须先用 `stereoRectify` 做极线校正。

## 6. 相机-IMU 外参/时间偏移

用 Kalibr：

```text
1. AprilGrid 目标
2. 录左右 IR + IMU
3. kalibr_calibrate_cameras
4. kalibr_calibrate_imu_camera
```

输出：

```text
T_cam_imu
time_shift
重投影/IMU 残差
```

Orbbec 的 `depth_to_gyro` 可以作为初值，但不能代替 Kalibr 的最终标定。

## 7. VIO 轨迹和 TSDF

先跑：

```bash
python3 -m ros_mapping.vio.run_bag \
  --bag ~/bags/gemini335_stereo_imu.bag \
  --config ros_mapping/vio/config.yaml \
  --out ros_mapping_out/vio
```

检查：

- `vio_trajectory.txt` 是否连续；
- `map.ply` 墙面是否双层；
- 物体尺寸是否接近真实尺寸；
- 对比机械臂 FK、转台或动捕轨迹。

## 建议顺序

```text
1. inspect_bag
2. check_imu（静态）
3. check_depth（平面板）
4. check_extrinsics
5. check_stereo
6. Kalibr
7. VIO + TSDF
```

## 频闪/横纹检测

先录一段默认参数下的图像，不要开 RViz 作为唯一判断依据：

```bash
rosbag record -O ~/bags/flicker_default.bag \
  /camera/color/image_raw \
  /camera/depth/image_raw
```

对着**纯白墙或均匀墙面**，不要对着有纹理的物体。

分析：

```bash
python3 ros_mapping/tool/check_flicker.py \
  --bag ~/bags/flicker_default.bag \
  --topic /camera/color/image_raw \
  --save-dir /tmp/flicker_color
```

看：

- `band score`：横向行亮度不均匀度；
- `temporal brightness std`：帧间亮度波动；
- `temporal peak`：帧间亮度变化的频率。

IR 单独录：

```bash
rosbag record -O ~/bags/flicker_ir.bag \
  /camera/left_ir/image_raw \
  /camera/right_ir/image_raw
```

```bash
python3 ros_mapping/tool/check_flicker.py \
  --bag ~/bags/flicker_ir.bag \
  --topic /camera/left_ir/image_raw \
  --save-dir /tmp/flicker_ir
```

注意：`band score` 只对均匀墙面有意义；对着复杂物体时会因为场景本身的行亮度变化而偏大。

## 默认参数基线

先完全默认：

```bash
roslaunch orbbec_camera gemini_330_series.launch
```

再只改一个变量：

```text
A：默认
B：关激光
C：只开 color
D：只开 IR
E：换自然光
F：固定曝光
G：anti-flicker 50/60
```

不要一次改多个参数。

## Orbbec 曝光单位

Gemini 335/336 的曝光单位不是统一的：

```text
color_exposure       单位 100us
color_ae_max_exposure 单位 100us
ir_exposure          单位 1us
depth_exposure       单位 1us
```

所以在 50 Hz 环境下：

```text
color_exposure = 100   # 10 ms
color_exposure = 200   # 20 ms
ir_exposure = 10000    # 10 ms
```

不要写：

```text
color_exposure = 20    # 实际只有 2 ms，会变暗且容易频闪
```

60 Hz 环境：

```text
color_exposure = 83    # 8.3 ms
color_exposure = 167   # 16.7 ms
ir_exposure = 8333
ir_exposure = 16666
```

## 彩色亮度/过曝检查

```bash
python3 ros_mapping/tool/check_exposure.py \
  --bag ~/bags/flicker_color.bag \
  --topic /camera/color/image_raw
```

看：

- `mean gray`：80～150 通常比较合适；
- `p95 gray`：接近 255 说明大量高光；
- `clipped >=250 ratio`：超过 0.02 基本可以判过曝。

Gemini 335 的 `color_gain` 范围是 `[16, 248]`：

```text
16  = 最小增益
248 = 最大增益
```

所以不要写：

```text
color_gain:=0
```

会报：

```text
color gain value is out of range [16,248]
```
