# HGGD 双臂扩展（配对 + 力闭合）

本目录是 HGGD 的**后处理原型**：不修改网络、不重新训练，把 HGGD 输出的
单臂 6-DoF 抓取候选配对成双臂抓取对，并用 QP 检查力平衡 / 摩擦锥 /
负载分配，再可选地用 Piper 运动学做可达性与可操作度评分。

> 更完整的调研、公式与路线见仓库根目录的
> `双臂抓取与协调运动_调研与方案.md`。

## 文件

| 文件 | 作用 |
|---|---|
| `geometry.py` | 抓取系约定、接触点、点云法向、OBB 碰撞、质心投影 |
| `force_closure.py` | 4 接触点力闭合 / 力平衡 QP（CasADi + IPOPT） |
| `pairing.py` | 单臂候选配对、评分、去重、JSON CLI |
| `kinematics.py` | Piper 单臂数值 IK、可操作度、关节限位、自碰撞（可选） |
| `torque.py` | 关节力矩 -> 末端外力、动量观测器、负载分配（可选） |
| `demo_pairing.py` | 合成盒子场景，验证整条链路 |
| `tests/test_bimanual.py` | 最小回归测试 |

## 快速验证

```bash
cd ~/Dual_Arm/HGGD
python3 -m bimanual.demo_pairing
python3 -m unittest bimanual.tests.test_bimanual -v
```

输出示例：

```text
grasps=10 pairs=5 -> .../demo_pairs.json
#1 score=0.823  g(3,9)  FC=True  resid=9.65e-03  sigma_min=0.0600  friction=0.292  load_balance=0.007
#2 score=0.801  g(2,7)  FC=True  resid=1.71e-02  sigma_min=0.0545  friction=0.291  load_balance=0.026
```

## 用真实 HGGD 输出

```bash
cd ~/Dual_Arm/HGGD
python3 -m bimanual.pairing \
  --input /path/to/hggd_pose.json \
  --points /path/to/object_points.npy \
  --mass 2.0 --mu 0.5 \
  --gravity "0 0 -9.81" \
  --topk 10 --output pairs.json --pretty
```

`--gravity` 必须与点云/抓取同坐标系。相机光学系（z 前、y 下）近似为
`0 9.81 0`；臂基系/世界系通常是 `0 0 -9.81`。如果不确定，先用 TF 把
抓取和点云变到臂基系，再传 `--camera-to-world`。

可选 IK 评分：

```bash
python3 -m bimanual.pairing ... \
  --use-kinematics \
  --arm1-base "0 0 0 0 0 0" \
  --arm2-base "0 -0.4 0 0 0 1.5708" \
  --require-kinematics
```

## 关键假设 / 限制

1. **抓取系**：`translation` 是抓取中心；`rotation` 三列依次为
   approach / closing / height。接触点取 `c ± b*width/2`，向内法向取
   `∓b`。点云只用于把接触点吸附到表面；若点云法向与开合方向偏差大，
   回退到名义法向（平行夹爪的可靠先验）。
2. **物体质量/质心**：必须给 `--mass`；`--com` 默认点云均值。点云必须是
   **物体**点云，不要混入桌面/背景，否则质心与支撑判断会错。
3. **力模型**：4 个点接触、PCWF、线性化摩擦锥（内接正方形，保守）。
   夹爪最大法向力默认 70 N，按实际夹爪改 `--f-max`。
4. **内部挤压力不可由臂力矩观测**：QP 求的是满足物体平衡的一组接触力，
   其中包含内力；真实夹持力要靠夹爪 effort/电流标定。详见 `torque.py`。
5. **双臂碰撞**：这里只做夹爪 OBB 粗筛 + 单臂自碰撞；最终执行前必须在
   MoveIt/Tesseract 的完整双臂场景里做碰撞检查。
6. **HGGD 域偏差**：HGGD 在 GraspNet-1Billion（小物体、桌面）上训练，
   对大型物体/双臂场景的候选覆盖可能不足；后处理只能“挑好的”，不能
   “造出没有的”。要稳定抓大物体，需要自采数据训练 PairNet 或使用
   DA2/DG16M/BiGraspFormer 路线。

## 与网络改造的关系

- **现在**：后处理配对（本目录），零训练成本，先把力闭合/可达性门槛跑通。
- **下一步**：在 HGGD top-K 候选上训练一个 PairNet 重排序器
  （输入物体点云 + 两个抓取的点云局部区域，输出 pair 质量），标签由
  本目录的 QP + 仿真成功与否生成。这相当于 DA2 的 Dual-PointNetGPD /
  DG16M classifier 的轻量版。
- **再下一步**：BiGraspFormer 式的 cross-attention pair head，或
  CGDF 式的约束扩散，直接生成成对位姿。
