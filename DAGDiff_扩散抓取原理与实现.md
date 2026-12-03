# DAGDiff 扩散抓取：原理、公式与实现拆解

> **对象**：Karim et al., *DAGDiff: Guiding Dual-Arm Grasp Diffusion to Stable and Collision-Free Grasps*, ICRA 2026（arXiv:2509.21145）。
> **配套材料**：[DAGDiff_中文全文翻译.md](DAGDiff_中文全文翻译.md)（全文译文）、[官方代码](https://github.com/DAG-Diff/dual-arm-grasp-diffusion)、[数据集](https://huggingface.co/datasets/faizalkarim/dagdiff-dataset)。
> **版本**：2026-11-24 初稿。文中公式编号沿用论文；代码行号/变量名以官方仓库 `main` 分支为准。

---

## 0. 范围与结论

### 0.1 本文回答什么

论文本身只给了 8 页，方法部分压缩得很厉害，读完仍然不清楚"网络到底在算什么"。本文按**变量的引入顺序**重新推一遍：

1. 为什么要把抓取位姿从 SE(3) 搬到 12 维向量空间（第 3 节）；
2. 前向加噪到底加在哪、加多大（第 4 节）；
3. **得分函数是什么、对谁求梯度、怎么算出来的**（第 5 节，本文重点）；
4. Tweedie 公式的完整推导（第 6 节）；
5. 反向采样为什么是"带噪声的梯度上升"（第 7 节）；
6. 能量、三个输出头、三阶段训练（第 8–10 节）；
7. 分类器引导的贝叶斯来源与代码实现（第 11 节）；
8. 推理流程、参数、代码位置、失败模式（第 12–16 节）。

### 0.2 输入输出

| 项 | 内容 |
|---|---|
| 输入 | 物体点云 $P\in\mathbb{R}^{N\times 3}$，代码取 $N=1000$；已去均值、缩放到单位球、乘 8 |
| 输出 | $M$ 个双臂抓取对 $H_i=(H_{i,1},H_{i,2})$，每个 $H\in SE(3)$ 是 4×4 齐次矩阵；代码默认 $M=300$ |
| 附带输出 | 每个抓取对的能量 $E$、力封闭概率 $C^{FC}$、碰撞概率 $C^{Col}$ |

### 0.3 不在本文范围

- 实机执行、逆运动学、运动规划、双臂避碰（论文只在真实实验里提了一句"按运动学可达性剪枝"，代码中没有）；
- 数据集 DG16M 的构建过程；
- 训练所需的算力与时间（官方未公布，第 15 节只给配置）。

### 0.4 一句话结论

DAGDiff 学的是一个**定义在 12 维位姿空间上的标量能量场** $E_\alpha(H,P,\tau)$，它的负梯度就是"往更像真实抓取的方向"；训练时不需要任何"往哪走"的标签，只需要**把噪声加进去、再让网络把噪声猜回来**；推理时从随机位姿出发，沿着这个梯度做 200 步带噪声的上升，中途用两个分类器的梯度把"稳定"和"不碰撞"两个约束掰进去。

---

## 1. 总体框架

### 1.1 数据流

```text
训练阶段
  点云 P (1000×3) ──► VN-PointNet ──► 三平面投影 ──► UNet ──► 三张 32×32 特征图
                                                                  │
  真值抓取对 H ──► Logmap₂ ──► 12 维 ──► 加噪 ──► H̃ ──► 查询点(30×3) ──► 双线性插值取特征
                                                                  │
                                                         F_θ（8 层×512 MLP）
                                                                  │
                                       ┌──────────────────────────┼──────────────────────────┐
                                  能量头 E_α                力封闭头 C^FC              碰撞头 C^Col
                                       │                          │                          │
                             ∇E 与 ε/σ 做 L1                 BCE 损失                    BCE 损失

推理阶段
  随机位姿 ×300 ──► 200 步朗之万（∇E + 力封闭引导）──► 25 步关噪声精修 ──► 100 步碰撞精修 ──► 300 个抓取对
```

### 1.2 模块职责

- **视觉编码器**（VN-PointNet + 三平面 + UNet）：把点云变成"任意三维点可查询"的稠密特征场，只算一次，推理时缓存。
- **位姿注入**（查询点 + 双线性插值）：把位姿 $H$ 变成"往特征场里查哪几个点"，这是让梯度能传回位姿的关键。
- **特征编码器 $F_\theta$**：把 30 个查询点的特征 + 噪声等级编码，压成一个全局向量，并顺带预测每个点的 SDF。
- **三个输出头**：能量（生成动力学）、力封闭（稳定性约束）、碰撞（几何合法性约束）。
- **采样器**：朗之万动力学 + 分类器引导，把随机位姿推到低能量、力封闭、无碰撞的区域。

因此，第 2 节先把符号定清楚，第 3 节解释"为什么必须先换空间"，后面所有公式都建立在这个换空间的操作上。

---

## 2. 符号与换算

| 符号 | 英文/缩写 | 中文 | 形状 | 单位/坐标系 | 含义 |
|---|---|---|---|---|---|
| $P$ | point cloud | 点云 | $N\times3$，$N=1000$ | 物体系，已归一化 | 场景几何输入 |
| $H$ | grasp pose | 抓取位姿 | $4\times4$ | 物体系 | 单个夹爪的刚体变换 |
| $H_i=(H_{i,1},H_{i,2})$ | grasp pair | 抓取对 | $2\times4\times4$ | 物体系 | 左右臂各一个位姿 |
| $v$ | — | 12 维位姿向量 | $12$ | — | $\mathrm{Logmap}_2(H)$ 的结果 |
| $\tau$ | noise level | 归一化噪声等级 | 标量 | 无量纲 | $\tau\in(0,1]$，越大越糊 |
| $\sigma_\tau$ | noise std | 噪声标准差 | 标量 | 与 $v$ 同单位 | 由 VE 调度给出 |
| $z$ | — | 标准高斯噪声 | $12$ | — | $z\sim\mathcal N(0,I_{12})$ |
| $\tilde H_\tau$ | noisy pose | 加噪位姿 | $4\times4$ | 物体系 | 前向过程的产物 |
| $p_\tau$ | — | 加噪后的分布 | — | — | 训练数据被 $\sigma_\tau$ 抹开后的密度 |
| $s$ | score function | 得分函数 | $12$ | — | $\nabla_H\log p_\tau(H\mid P)$ |
| $E_\alpha$ | energy | 能量 | 标量 | — | 网络输出的标量场，$\alpha$ 为参数 |
| $C^{FC}_\beta$ | force closure | 力封闭概率 | $[0,1]$ | — | 分类器，$\beta$ 为参数 |
| $C^{Col}_\gamma$ | collision | 碰撞概率 | $[0,1]$（每个夹爪一个） | — | 分类器，$\gamma$ 为参数 |
| $P_q$ | query cloud | 查询点云 | $30\times3$ | 夹爪系 | 固定的指尖采样模板 |
| $P_H$ | — | 世界系查询点 | $30\times3$ | 物体系 | $H\cdot P_q$ |
| $\eta_t$ | step size | 步长 | 标量 | — | 朗之万更新的步长系数 |

坐标系约定：本文所有位姿都在**物体系**（以点云均值为原点）。接入实机时还需要一次"物体系 → 相机系 → 臂基系"的变换，见第 17 节。

---

## 3. 叠加噪声

### 3.1 问题

扩散模型的核心动作是 $x\leftarrow x+\sigma z$。这个加法要求 $x$ 所在的空间是**向量空间**——叠加结果还在空间里（封闭性）。但抓取位姿是 $4\times4$ 齐次矩阵，属于特殊欧式群 $SE(3)$：

$$
H=\begin{bmatrix}R & t\\ 0 & 1\end{bmatrix}\in SE(3),\ R\in SO(3),\ t\in\mathbb{R}^3
$$

若两个旋转矩阵直接相加，结果不再正交，也就不再是旋转。直接加高斯会得到一堆非法位姿，故此叠加噪声需要先将其映射为**李代数**，再映射回 $SE(3)$ **李群**变成合法含噪位姿。

### 3.2 李群与李代数

$SE(3)$ 是一个**李群**（Lie group）：既是群（可复合、可求逆），又是光滑流形（可以谈连续、谈导数）。它在单位元处的切空间叫**李代数** $\mathfrak{se}(3)$，是一个普通的 6 维向量空间。两者之间有两个互逆映射：

- **Logmap（对数映射）** $\mathrm{Logmap}:SE(3)\to\mathbb{R}^6$：把刚体变换压成 6 维向量，由 3 维平移分量和 3 维**旋转向量**（方向为旋转轴、模长为旋转角，即轴角表示）组成；两者的排列顺序依实现库而定（theseus 的 `SO3_R3.log_map` 返回 6 维，代码按"每臂 6 维"切分，不依赖内部顺序）；
- **Expmap（指数映射）** $\mathrm{Expmap}:\mathbb{R}^6\to SE(3)$：把 6 维向量还原成合法刚体变换。

于是在 $\mathbb{R}^6$ 里加噪声、再 Exp 回去，结果永远是合法位姿。双臂是两个 6 维拼起来即 12 维：

$$
v=\mathrm{Logmap}_2(H)=\mathrm{Logmap}(H_1)\oplus\mathrm{Logmap}(H_2)\in\mathbb{R}^{12},\qquad
H=\mathrm{Expmap}_2(v)
$$

代码里这两个映射来自 **theseus**（一个可微非线性优化库），不是手写的：

```python
H_th = SO3_R3(R=H[...,:3,:3], t=H[...,:3,-1])
xw   = H_th.log_map()          # (B*2, 6) → reshape 成 (B, 12)
H_in = SO3_R3().exp_map(xw).to_matrix()
```

**为什么必须可微**：第 5 节要对位姿求梯度，梯度要能穿过 Exp/Log 传回去。

因此，这一节的输出是：所有扩散操作都在 $\mathbb{R}^{12}$ 里做，位姿只是这个向量的"另一种写法"。下一节的加噪就建立在这个 12 维空间上。

但这样做的代价是：$\mathbb{R}^{12}$ 里的欧氏距离只是 $SE(3)$ 上测地距离的**局部近似**，旋转角接近 $\pi$ 时会被扭曲。这是这套方法的建模假设之一，落地时要注意（见第 14 节）。

---

## 4. 前向过程：把抓取"糊掉"

### 4.1 公式

取一个真值抓取对 $H$，转到 12 维，加高斯噪声 $z$，再转回来：

$$
\tilde H_\tau=\mathrm{Expmap}_2\big(\mathrm{Logmap}_2(H)+\sigma_\tau z\big),\qquad z\sim\mathcal N(0,I_{12})
\tag{2}
$$

$\tau$ 是归一化噪声等级，$\tau\to0$ 噪声接近0，接近原始抓取；$\tau=1$ 最糊。$\sigma_\tau$ 由一个"方差爆炸"（Variance Exploding，VE）调度给出：

$$
\sigma_\tau=\sqrt{\frac{\sigma_{\max}^{2\tau}-1}{2\ln\sigma_{\max}}}
\tag{4.1}
$$

代码（`se3dif/losses/denoising_loss.py`）：

```python
def marginal_prob_std(self, t, sigma=0.25):
    return torch.sqrt((sigma ** (2 * t) - 1.) / (2. * np.log(sigma)))
```

$\sigma_{\max}=0.25$ 是超参，控制"糊得快不快"。$\tau=0$ 时 $\sigma=0$；$\tau=1$ 时 $\sigma\approx0.581$。

### 4.2 这个含噪分布长什么样

对训练集里的所有抓取对 $H^{(i)}$ 求和，加噪后的分布是一个**高斯混合**：

$$
p_\tau(H \mid P)=\frac{1}{N}\sum_{i=1}^{N}\mathcal N\!\left(H;\,H^{(i)},\,\sigma_\tau^2 I\right)
\tag{4.2}
$$

这是一个多峰分布的高斯噪声

这个式子是理解第 5、6 节的关键：$p_\tau$ 是**定义在整个 12 维空间上**的函数，不是一个离散的点集，而是定义在 12 维自变量上的多峰分布函数。噪声的作用就是把原先所有的离散真值抓取对 $H^{(i)}$ "一堆点"抹成"一片有多峰值的地形" $p_\tau$。

因此，这一节定义了 $p_\tau$，下一节要处理的问题是：怎么描述这片地形的特征。

---

## 5. 得分函数：

区分两个概念：

$\tilde H$ 确实是由真值加噪得到的**一个样本**；而在得分函数 $\nabla_H\log p_\tau(H\mid P)$ 里，$H$ 是**函数 $p_\tau$ 的自变量**，取值范围是整个 12 维空间。真值 $H^{(i)}$ 只是决定了这片地形在哪里为峰值，也就是前面所说的多峰地形即 $p_\tau$。

用一维打比方：$p(x)$ 是两个高斯的混合，峰在 $x=\pm2$。那么 $\frac{d}{dx}\log p(x)$ 在 $x=0.6$、$x=-1.3$、$x=5$ 这些**任何位置**都有定义，不是只在 $x=\pm2$ 上有定义。$\pm2$ 只是"地形的最高点"。

### 5.1 解析形式推导

假设当前场景的抓取真值 $H^{(i)}$ 已知，由式 (4.2)，$p_\tau$ 是高斯混合，把高斯写开，对 $H$ 求梯度没有任何障碍：


$$
\mathcal N_i\!\left(H;\,H^{(i)},\,\sigma_\tau^2 I\right)=\mathcal N_i(H)=(2\pi\sigma_\tau^2)^{-d/2}\exp\!\left(-\frac{\lVert H-H^{(i)}\rVert^2}{2\sigma_\tau^2}\right)
$$

则

$$
p_\tau(H)=\frac{1}{N}\sum_{i=1}^{N}\mathcal N_i(H)
$$

**第一步：先对 $p_\tau$ 求梯度**（还不是 log）。由求导的线性性，和的导数等于导数的和：

$$
\nabla_H p_\tau(H)=\frac{1}{N}\sum_{i=1}^{N}\nabla_H\mathcal N_i(H)
$$

每个高斯用链式法则：

$$
\nabla_H\mathcal N_i(H)=\mathcal N_i(H)\cdot\left(-\frac{H-H^{(i)}}{\sigma_\tau^2}\right)
$$

代回去：

$$
\nabla_H p_\tau(H)=\frac{1}{N}\sum_{i=1}^{N}\mathcal N_i(H)\cdot\left(-\frac{H-H^{(i)}}{\sigma_\tau^2}\right)
$$

**第二步：再算 log 的梯度**，log 顺带归一化。由链式法则 $\nabla\log p=\dfrac{\nabla p}{p}$：

$$
\nabla_H\log p_\tau(H)
=\frac{\dfrac{1}{N}\sum_i \left[ \mathcal N_i(H)\cdot\left(-\dfrac{H-H^{(i)}}{\sigma_\tau^2}\right)\right]}{\dfrac{1}{N}\sum_j \mathcal N_j(H)}
=\sum_{i=1}^{N}\underbrace{\frac{\mathcal N_i(H)}{\sum_j\mathcal N_j(H)}}_{w_i(H)}\cdot\frac{H^{(i)}-H}{\sigma_\tau^2}
$$

$1/N$ 上下约掉，$w_i(H)=\frac{\mathcal N_i(H)}{\sum_j\mathcal N_j(H)}$ 是归一化后的权重（一个 softmax），正好是式 (5.1)——式 (5.1) 用的是**未归一化**的 $w_i$ 并显式除以 $\sum_j w_j$，这里用的是归一化后的版本，两者等价。

**12 维时**：$\lVert\cdot\rVert$ 换成 12 维欧氏范数，梯度是一个 12 维向量，第 $k$ 个分量是 $\sum_i w_i\,(H^{(i)}_k-H_k)/\sigma_\tau^2$，形式完全不变。

$$
s(H,P,\tau)=\nabla_H\log p_\tau(H\mid P)=\nabla_H\log p_\tau(H)=\frac{\sum_i w_i(H)\cdot\dfrac{H^{(i)}-H}{\sigma_\tau^2}}{\sum_i w_i(H)},\qquad
w_i(H)=\exp\!\left(-\frac{\lVert H-H^{(i)}\rVert^2}{2\sigma_\tau^2}\right)
\tag{5.1}
$$

也就是说：**得分 $s(H,P,\tau)$ 是整个 12 维空间各 $H$ 指向各个训练样本的向量的加权平均**，注意是向量，权重 $w_i(H)$ 是后验责任度（描述各样本对当前这个 $H$ 的接近度）。离得近的样本权重大，远的指数衰减，加权叠加后将大致指向当前权重最大的真值。两个峰之间是"拔河"，合力可能接近零，那里是不稳定平衡点。

所以在原理上，得分**处处可算**——只要你有整个数据集。

> 但这只是**解析形式**，它要求知道当前场景全部样本的 $H^{(i)}$。实际训练和推理并不这么算，而是用 5.4 的噪声估计来替代。

### 5.3 但实践上算不动

式 (5.1) 要对 $N$ 个样本求和。训练集有 4000 多个物体、每个约 2000 个抓取，推理时面对的又是**没见过的新物体**（根本没有它的 $H^{(i)}$ 列表）。所以不能真的去求和。

这里用到的思想叫**摊销推断**（amortized inference）：训练一个网络，把"对每个查询点 $(H,P,\tau)$ 现算一遍求和"这件事**摊销**成"一次前向"。网络见过成千上万个 $(H,P,\tau)$，学会了直接输出这个加权平均的方向，推理时就不需要数据集了。

### 5.4 训练时怎么拿到"梯度的标签"









我们不知道 $p_\tau$ 的真值，但**我们自己加了噪声**，所以知道 $\sigma_\tau z$ 是多少。第 6 节的 Tweedie 公式告诉我们：



$$
x=\mathrm{Logmap_2}(H)\in \mathbb R^{12},\tilde H_\tau=\mathrm{Expmap_2}(x + \sigma_\tau z),z\in \mathcal N(0,I_{12})
$$


$$
\mathbb{E}[z\mid\tilde H]=-\sigma_\tau\,\nabla_{\tilde H}\log p_\tau(\tilde H)
\tag{5.2}
$$

$$\mathbb{E}[z\mid\tilde H]=\int zp(z \mid \tilde H)dz$$
$z\in R^{12}$ 噪声为随机向量
$$p(z \mid \tilde H)=\frac{p_{data}(\tilde H-\sigma z)\mathcal N(z;0,I)}{}$$
高斯噪声与真值数据分布的联合概率除以

$\mathbb{E}[z\mid\tilde H]$ 表达的是在当前 $p_\tau$ 分布内任一含噪结果 $\tilde H$ 下被添加噪声 $z$ 的期望，而由 Tweedie 公式，$p_\tau$ 分布的对数梯度 $\nabla_{\tilde H}\log p_\tau(\tilde H)$ 与 



















于是"在这一点的得分"就可以用"当时加的噪声"来估计：$\nabla\log p\approx -z/\sigma_\tau$。这是一个**单样本估计**，有噪声，但期望是对的；训练时用几百万个样本平均掉。

**这就是训练的实质**：不是教网络"位姿该往哪挪"，而是教它"给定这个糊掉的位姿，猜出当时加了什么噪声"。猜噪声和算得分在数学上是同一件事。

### 5.5 网络怎么"作梯度"：autograd 对输入求导

这是另一个容易误解的点。网络并不输出梯度，它输出一个**标量** $E_\alpha(H,P,\tau)$；梯度是对这个标量**关于输入**求导得到的：

$$
\nabla_H E_\alpha(H,P,\tau)
$$

在 PyTorch 里就是 `torch.autograd.grad(energy.sum(), H)`。注意：

- 这是**计算图上的导数**（对网络的输入坐标求导），不是对数据求导，也不是对参数求导；
- 只要网络是可微的（MLP、UNet、插值都是），**任意输入点都能算出梯度**，包括训练时从没见过的点；
- 所以"$H$ 是加噪真值"并不妨碍求梯度——$H$ 只是被喂进去的一个坐标，梯度在这一点被求出来。

代码原文：

```python
perturbed_x = xw + z * std[..., None]
perturbed_x = perturbed_x.detach()
perturbed_x.requires_grad_(True)          # ← 把输入标成"可求导"

perturbed_H = SO3_R3().exp_map(perturbed_x.reshape(-1, 6)).to_matrix()
energy = model(perturbed_H, random_t, batch=batch, dual=True)

grad_energy = torch.autograd.grad(energy.sum(), perturbed_x, create_graph=True)[0]
loss = L1Loss(grad_energy, z / std[..., None]) / 10
```

`requires_grad_(True)` 就是"我要对这个输入求导"的声明。没有它，PyTorch 不会为输入建图，梯度就无从算起。

### 5.6 两个"梯度"要对齐

| 名称 | 来源 | 是否已知 | 作用 |
|---|---|---|---|
| 统计梯度 $\nabla\log p_\tau$ | 数据分布 | 未知，只能用噪声估计 | 训练目标（真值） |
| 计算梯度 $\nabla E_\alpha$ | 网络 + autograd | 随时可算 | 被训练去逼近上面那个 |

训练就是让第二列逼近第一列。收敛之后，$\nabla E_\alpha$ 就"代表"了数据分布的坡度——这就是"网络学会了得分"的含义。

### 5.7 是"上升"不是"下降"，也不是"朝目标走"

严格说：

- 沿 $\nabla\log p$ 走是**梯度上升**（往高密度）；
- 因为 $E=-\log p$，沿 $\nabla E$ 走是**梯度下降**（往低能量）；
- 两者是同一件事的两种说法。

它**不是**"朝某个指定目标位姿下降"。位姿空间里没有"目标"这个概念，只有"密度高低"。所以采样路径不保证最短，也不保证最优，只保证在期望意义上往高密度区域漂。

### 5.8 四条常见误解

1. **"对真值求梯度"**：错。真值是常数，梯度为零。梯度是对**函数 $p_\tau$ 的自变量**求的。
2. **"梯度指向最近的那个抓取"**：错。是指向所有抓取的**加权平均**，近的权重大、远的仍有贡献（式 5.1）。
3. **"网络输出位姿，再对位姿求导"**：错。网络输出**标量能量**，位姿是**输入**，导数是"输出对输入"的。
4. **"得分是网络自己编的"**：错。它是被噪声回归目标约束出来的，收敛后与真实分布的梯度一致（在训练分布覆盖的区域内）。

### 5.9 这是条件概率吗

是。严格写法是 $p_\tau(H\mid P)$：**给定物体点云 $P$**，抓取位姿的分布。$P$ 是条件（conditioning），不是被求导的变量：

$$
s(H,P,\tau)=\nabla_H\log p_\tau(H\mid P)
$$

梯度只对 $H$ 求，$P$ 在这一步相当于"参数"。

一个有用的性质：因为 $p(P)$ 与 $H$ 无关，

$$
\nabla_H\log p(H\mid P)=\nabla_H\log\frac{p(H,P)}{p(P)}=\nabla_H\log p(H,P)
$$

也就是说，**条件化在求梯度这一步是"免费"的**——不需要真的算出 $p(P)$，也不需要套贝叶斯公式。网络的做法更直接：把 $P$ 编码成特征，让输出依赖它，等于把"一族条件分布"摊销进了同一组权重。

这也解释了泛化：网络学的不是"所有物体的平均抓取"（那没有意义），而是"看到这种几何、该在哪里抓"。换一个新物体，条件换了，输出跟着换。

### 5.10 为什么一定要取 log

四个理由，从数学到工程：

1. **归一化常数自动消失**。概率密度总可以写成 $p=\tilde p/Z$，其中 $Z=\int\tilde p$ 是配分函数（partition function）。高维下 $Z$ 算不出来，但

$$
\nabla\log p=\nabla\log\tilde p-\underbrace{\nabla\log Z}_{=0}=\nabla\log\tilde p
$$

   梯度不需要知道 $Z$。这是整套方法能在高维空间里工作的前提。

2. **乘积变加法**。多个独立因素相乘时 $p\propto p_1p_2p_3$，取对数后变成相加，梯度也相加——第 11 节把"先验 × 力封闭 × 不碰撞"三项合成一个得分，靠的就是这个性质。

3. **数值范围**。12 维空间里的密度可以小到 $10^{-30}$ 量级，直接算会下溢；取对数后是 $-69$，可比较、可相加。梯度同理：$\nabla p$ 在低密度区趋近于零，而

$$
\nabla\log p=\frac{\nabla p}{p}
$$

   除掉 $p$ 之后，尾部区域仍然保留可用的方向信息。**得分描述的是"相对变化率"，不是"绝对变化量"**，所以在离数据很远的地方也不会消失。

4. **与能量对应**。取对数后 $E=-\log p$，概率最大等价于能量最小，"往高密度走"就是"往低能量走"，物理直觉可以直接搬过来。

因此，这一节的结论是：得分是**条件**分布 $p_\tau(H\mid P)$ 对**位姿**的梯度，取 log 是为了让归一化常数消失、让约束可加、让数值稳定。下一节把这个"估计"的数学依据（Tweedie）补全。

---

## 6. Tweedie 公式：从加噪样本到得分

### 6.1 设定

设干净真值样本 $H\sim p_{\text{data}}$，即干净抓取 $H$ 服从数据分布 $p_{data}(H)$ （先验，prior）加噪：

$$
\tilde H=H+\sigma z,\qquad z\sim\mathcal N(0,I)
\tag{6.1}
$$

似然，已知干净位姿为 $H$ 时，会得到这个含噪观测 $\tilde H$ 的概率
$$
p(\tilde H \mid H)=\mathcal N(\tilde H; H, \sigma^2I)=(2\pi\sigma^2)^{-d/2}\exp\!\left(-\frac{\lVert\tilde H-H\rVert^2}{2\sigma^2}\right)
$$

联合概率：
$$
p(H, \tilde H)=p_{data}(H)p(\tilde H \mid H)
$$

边缘分布是去掉不关心的变量得到的分布。这里 $H$ 是隐变量，只有 $\tilde H$ 可观测，因此要对 $H$ 积分，加噪后的边缘分布：

$$
p_\sigma(\tilde H)= \int p(H, \tilde H)dH = \int p_{\text{data}}(H)\,\mathcal N(\tilde H;\,H,\sigma^2I)\,dH
\tag{6.2}
$$
“对 H 积分”就是边缘化（marginalization），得到的 $p_\sigma(\tilde H)$ 是含噪位姿的边缘分布

### 6.2 对 $\tilde H$ 求梯度
目标：求 $\nabla_{\tilde H}\log p_\sigma(\tilde H)$，即边缘分布对数密度的梯度。

$$
\nabla_{\tilde H}p_\sigma(\tilde H)=\int p_{\text{data}}(H)\nabla_{\tilde H}\mathcal N(\tilde H;H,\sigma^2I)\,dH
$$

即 $\mathcal N(\tilde H;H,\sigma^2I)$ 对 $\tilde H$ 求梯度：

$$
\nabla_{\tilde H}\mathcal N(\tilde H;H,\sigma^2I)=-\frac{\tilde H-H}{\sigma^2}\,\mathcal N(\tilde H;H,\sigma^2I)
$$

代回式：

$$
\nabla_{\tilde H}p_\sigma(\tilde H)=-\frac{1}{\sigma^2}\int(\tilde H-H)p_{data}(H)\mathcal NdH=-\frac{1}{\sigma^2}\left[ \tilde H \underbrace{\int p_{data} \mathcal N dH}_{=p_\sigma} - \underbrace{\int H p_{data} \mathcal N dH}_{=p_\sigma \mathbb E[H\mid\tilde H]}\right]
$$
其中 $p_\sigma=\int p_{data} \mathcal N dH$，$\frac{p_{data} \mathcal N}{p_\sigma}=\mathbb E[H\mid\tilde H]$ 为后验定义
，两边除以 $p_\sigma(\tilde H)$。注意 $\dfrac{p_{\text{data}}(H)\mathcal N(\tilde H;H,\sigma^2I)}{p_\sigma(\tilde H)}$ 正是**后验密度** $p(H\mid\tilde H)$，于是：

$$
\nabla_{\tilde H}\log p_\sigma(\tilde H)=\frac{\mathbb{E}[H\mid\tilde H]-\tilde H}{\sigma^2}=-\frac{1}{\sigma^2}\,\mathbb{E}\big[\tilde H-H\mid\tilde H\big]
\tag{6.3}
$$

### 6.3 换成噪声

由式 (6.1)，$\tilde H-H=\sigma z$，所以：

$$
\mathbb{E}[z\mid\tilde H]=\frac{1}{\sigma}\big(\tilde H-\mathbb{E}[H\mid\tilde H]\big)
=-\sigma\,\nabla_{\tilde H}\log p_\sigma(\tilde H)
\tag{6.4}
$$

整理得两个等价形式：

$$
\boxed{\ \nabla_{\tilde H}\log p_\sigma(\tilde H)=-\frac{\mathbb{E}[z\mid\tilde H]}{\sigma}\ }
\qquad
\boxed{\ \mathbb{E}[H\mid\tilde H]=\tilde H+\sigma^2\nabla_{\tilde H}\log p_\sigma(\tilde H)\ }
\tag{6.5}
$$

### 6.4 三个推论

1. **"预测噪声"就是"算得分"**，只差 $-\sigma$。所以扩散模型常见的"预测噪声"训练目标，本质上就是得分匹配。
2. **"去噪"就是"沿得分走一步"**：$\mathbb{E}[H\mid\tilde H]$ 是后验均值，等于从 $\tilde H$ 沿得分方向走 $\sigma^2$ 的距离。这解释了为什么采样时每一步都在"往干净的方向挪"。
3. **$\sigma\to0$ 时退化**：$\sigma$ 很小时，后验几乎全落在最近的样本上，$\mathbb{E}[H\mid\tilde H]\to$ 最近的 $H^{(i)}$，得分变成"指向最近样本"。所以"最近邻"只是 $\sigma\to0$ 的极限，不是全部。

### 6.5 高维与李群上的注意点

- 式 (6.3)–(6.5) 对任意维度成立，12 维同理，只是 $\lVert\cdot\rVert$ 换成 12 维欧氏范数。
- 严格说，$SE(3)$ 上的高斯应该用测地距离；这里用的是"Log 之后加欧氏噪声"，属于**切空间近似**。它保证结果合法，但距离不是真测地距离。
- 平移用米、旋转用弧度，同一个 $\sigma$ 意味着"0.1 m 和 0.1 rad 一样远"。这是建模假设，不是物理事实（第 14 节展开）。

因此，这一节给出了"训练标签从哪来"的完整依据。下一节回答"拿到得分之后怎么用"。

---

## 7. 反向过程：带噪声的梯度上升

### 7.1 公式

从纯噪声出发，逐步去噪：

$$
H_{t-1}=\mathrm{Expmap}_2\!\left(\frac{\eta_t^2}{2}\,s_\alpha(H_t,P,\tau_t)+\eta_t\,\epsilon\ ;\ H_t\right),\qquad \epsilon\sim\mathcal N(0,I_{12})
\tag{3}
$$

这是**朗之万动力学**（Langevin dynamics）的离散形式：

- 第一项 $\frac{\eta_t^2}{2}s_\alpha$：往高密度方向走；
- 第二项 $\eta_t\epsilon$：随机抖动。

$\eta_t$ 是步长，随噪声等级递减，这套"噪声从大到小、步长从大到小"的安排叫**退火**（annealing）。

### 7.2 为什么必须抖

如果去掉噪声，只剩下"沿梯度上升"，那是**梯度上升法**，会收敛到最近的局部极大值。加上噪声后，采样过程收敛到的是**整个分布**，而不是某一个峰。这有两个直接好处：

1. 不同随机种子落进不同峰 → 得到"左侧夹""右侧夹"这种真正不同的解；
2. 早期梯度不准时，噪声能帮样本跳出错误的局部区域。

### 7.3 代码实现

`se3dif/samplers/grasp_samplers.py` 的 `_step()`：

```python
phase = ((self.T - t) / self.T) + eps     # 剩余噪声比例：t=0 时 phase=1（最糊）
sigma_i = self._marginal_prob_std(phase)
ratio  = (sigma_i ** 2) / (sigma_T ** 2)
c_lr   = alpha * ratio                    # 步长 ∝ 噪声方差
...
delta = -0.5 * c_lr * d_phi + np.sqrt(c_lr) * noise
phi_new = phi + delta
```

注意两个容易看反的地方：

- 循环变量 `t` 从 0 到 `T`，但真正的噪声等级是 `phase=(T-t)/T`：**`t=0` 时 `phase=1`，最糊**；`t` 增大，`phase` 减小，越来越清晰。
- `d_phi` 是 $\nabla E$（能量梯度），所以 `-0.5*c_lr*d_phi` 是**沿能量下降**，等价于沿 $\log p$ 上升。

按 $\alpha=10^{-3}$、$\sigma_{\max}=0.5$ 估算，步长从起始的约 $5\times10^{-1}$ 衰减到结束时的约 $10^{-3}$（数量级估算，非精确值）。

因此，这一节给出了"怎么从随机位姿走到高密度区"的规则。下一节换一个视角看同一个东西：能量。

---

## 8. 能量视角

### 8.1 定义

令

$$
E_\alpha(H,P,\tau)=-\log p_\tau(H\mid P)+\text{常数}
\tag{8.1}
$$

于是

$$
s_\alpha(H,P,\tau)=-\nabla_H E_\alpha(H,P,\tau)
\tag{1}
$$

能量低 = 概率高 = 更像真实抓取。

### 8.2 为什么绕这一圈

直接输出 12 维向量场也能采样，但用标量能量有三个好处：

1. **可排序**：300 个候选可以按能量排序，挑最好的几个交给执行；
2. **可加引导**：约束项直接加到梯度上（第 11 节），因为贝叶斯合成作用在概率/能量上；
3. **可解释**：能量低意味着"贴"在物体上，能量高意味着"飘在自由空间"。

### 8.3 一个符号陷阱

论文式 (4) 写成 $\lVert s_\alpha-\epsilon/\sigma\rVert_1$，但 $s_\alpha=-\nabla E$，而由 Tweedie 有 $\nabla E=+\epsilon/\sigma$。也就是说式 (4) 与式 (1) 差一个负号。

代码（`denoising_loss.py`）实际回归的是 $\nabla E$：

```python
loss = L1Loss(grad_energy, z / std[..., None])
```

读论文时以代码为准：**网络学的 $\nabla E$ 拟合 $\epsilon/\sigma$，得分 $s=-\nabla E$**。

因此，这一节把"得分"翻译成了"能量地形"。下一节讲这个地形是怎么被网络表示出来的。

---

## 9. 网络结构

### 9.1 场景编码：VN-PointNet

**VN-PointNet**（Vector Neuron PointNet）是一种 **SO(3)-等变**（equivariant）的点云网络。等变的意思是：输入点云整体旋转 $R$，输出特征也跟着旋转 $R$，而不是保持不变。

为什么需要它：抓取位姿是相对物体的，物体换个朝向，抓取也应该跟着转。等变网络把这种对称性**写进结构里**，不用靠数据去学，样本效率更高，对未见朝向更稳。

输出是每个点一个特征向量，形状 $(N, C)$。

### 9.2 三平面投影 + UNet

把三维特征投影到三个坐标平面（xy、xz、yz），每个平面得到一张 $32\times32$ 的二维特征图；每张图过一个 **UNet**（带跳跃连接的编码器—解码器卷积网络，擅长同时保留细节和全局），得到三张稠密特征图。

推理时，给定任意三维点 $x$，在三个平面上分别投影、双线性插值取特征、再融合，就得到这个点的特征——这相当于一个"三视图版的隐式神经场"。

### 9.3 位姿注入：查询点

预先固定一个 **查询点云** $P_q\in\mathbb{R}^{30\times3}$（代码 `n_points: 30`），可以理解为"指尖附近的一小簇模板点"。给定位姿 $H$：

$$
P_H=H\cdot P_q
$$

得到物体系下的 30 个点，再按 9.2 的方法取特征，得到 $(30,C)$ 的特征。

**为什么位姿要这样注入，而不是当成一个 12 维向量拼到特征后面？** 因为第 11 节的引导要对位姿求梯度。位姿变成"采样坐标"之后，梯度可以从输出一路反传到位姿；如果只是拼接，网络学不到"位姿变化如何改变局部几何"，引导会非常弱。

### 9.4 $F_\theta$ 与 SDF

30 个点的特征，加上噪声等级 $\tau$ 的编码（通常是傅里叶特征），送进 $F_\theta$：8 层、每层 512 维的 **MLP**（多层感知机，全连接 + 激活）。它输出：

- 每个查询点的 **SDF**（Signed Distance Function，有符号距离场：内部为负、外部为正、表面为零），作为辅助监督；
- 一个聚合后的全局特征向量。

### 9.5 三个输出头

| 头 | 输出 | 监督 | 作用 |
|---|---|---|---|
| 能量头 | 标量 $E_\alpha$ | 去噪损失（第 5 节） | 生成动力学、排序 |
| 力封闭头 | 概率 $C^{FC}$ | BCE（二元交叉熵） | 稳定性引导 |
| 碰撞头 | 两个概率 $C^{Col}$（每臂一个） | BCE | 几何合法性引导 |

### 9.6 张量形状

| 阶段 | 形状 | 说明 |
|---|---|---|
| 输入点云 | $(1000,3)$ | 已归一化 |
| 点特征 | $(1000,C)$ | $C$ 由 VN-PointNet 决定 |
| 三平面特征 | $3\times(32,32,C')$ | 三张图 |
| 查询点 | $(B,2,30,3)$ | 每个抓取对 2 个位姿，各 30 点 |
| 位姿 | $(B,2,4,4)$ | 双体位姿 |
| 12 维向量 | $(B,12)$ | 两臂各 6 维 |
| 能量 | 标量（逐样本） | 每个抓取对一个 |

因此，这一节说明了"点云和位姿如何变成一个标量"。下一节讲这个网络怎么被训练出来。

---

## 10. 训练

### 10.1 数据

- **DG16M**：4143 个物体，每个约 2000 个正/负双臂抓取，标签由物理仿真 + 力封闭判据给出；
- 正样本用于训练扩散（能量头）；
- 负样本用于训练力封闭分类器；
- 另有一套合成数据（采样位姿、检查与物体是否相交）专门训练碰撞头。

### 10.2 三个损失

$$
\mathcal L_{\text{diff}}=\Big\lVert \nabla_H E_\alpha(\tilde H_\tau,P,\tau)-\frac{z}{\sigma_\tau}\Big\rVert_1
\tag{4}
$$

$$
\mathcal L_{fc}=\mathrm{BCE}\big(C^{FC}_\beta(H,P),\,y_{fc}\big),\qquad
\mathcal L_{col}=\mathrm{BCE}\big(C^{Col}_\gamma(H,P),\,y_{col}\big)
\tag{5,6}
$$

总损失：

$$
\mathcal L=\mathcal L_{\text{diff}}+\mathcal L_{fc}+\mathcal L_{col}
\tag{7}
$$

### 10.3 三阶段

1. **阶段一**：视觉编码器 + $F_\theta$ + 能量头，损失 = SDF 损失 + 去噪损失。目标是先让网络能生成"像抓取"的位姿。
2. **阶段二**：加力封闭头，与能量头**联合**训练。消融实验证明这一步不能事后补：冻结编码器再单独训分类器，FCE 从 60% 掉到 32%，因为编码器没学到"稳定性感知"的特征。
3. **阶段三**：碰撞头单独训练（`configs/collision_predictor.yaml` + `collision_grasp_trainer.py`）。放在最后，避免干扰已经收敛的生成目标。

### 10.4 超参（`configs/dual_arm_params.yaml`）

| 参数 | 值 | 含义 |
|---|---|---|
| `num_input_points` | 1000 | 输入点数 |
| `n_points` | 30 | 查询点数 |
| 特征维度 | 132 | 三平面/特征编码器隐维度 |
| MLP | 8 层 × 512 | $F_\theta$ |
| 三平面分辨率 | 32×32 | — |
| UNet 深度 | 5 | — |
| `batch_size` | 8 | — |
| `learning_rate` | 1e-4 | — |
| `num_epochs` | 1000 | — |

### 10.5 代码位置

| 内容 | 文件 |
|---|---|
| 去噪损失 | `se3dif/losses/denoising_loss.py` |
| 分类器损失 | `se3dif/losses/classifier_loss.py` |
| 碰撞损失 | `se3dif/losses/collision_classifier_loss.py` |
| 采样器 | `se3dif/samplers/grasp_samplers.py` |
| 模型组装 | `se3dif/models/grasp_dif.py`、`se3dif/models/loader.py` |
| 训练入口 | `trainer_script.py` |
| 推理入口 | `scripts/sample/generate_dual_6d_grasp_poses.py` |

因此，这一节说明了"网络怎么被训练出来"。下一节讲"训练好的网络怎么被约束掰向稳定、无碰撞"。

---

## 11. 分类器引导

### 11.1 贝叶斯来源

我们真正想要的分布是"在 $P$ 条件下、既力封闭又不碰撞"：

$$
p(H\mid P,FC,\neg Col)\ \propto\ p(H\mid P)\cdot C^{FC}(H,P)\cdot\big(1-C^{Col}(H,P)\big)
\tag{11.1}
$$

取对数再求梯度：

$$
\nabla\log p(H\mid P,FC,\neg Col)=\underbrace{\nabla\log p(H\mid P)}_{\text{能量头得分}}+\underbrace{\nabla\log C^{FC}}_{\text{稳定性}}+\underbrace{\nabla\log(1-C^{Col})}_{\text{避开碰撞}}
\tag{11.2}
$$

这就是**分类器引导**（classifier guidance）：不重训生成模型，只在采样时把分类器的梯度当外力叠上去。

碰撞项用 $\log(1-C^{Col})$ 而不是 $\log C^{Col}$，因为要的是"不碰撞"的概率。

### 11.2 代码实现

```python
logits = torch.log(pred_label / (1 - pred_label + 1e-8))   # 力封闭的 logit
classifier_grad = torch.autograd.grad(logits.sum(), phi0_in)[0]

d_phi = d_phi - (1 * phase ** 2) * classifier_grad          # d_phi 是 ∇E
```

展开符号：更新方向是 $-\tfrac12 c_{lr}d_\phi$，代入后等于 $\tfrac12 c_{lr}(\nabla\log p+\text{phase}^2\nabla\log C)$，即"沿密度上升 + 沿力封闭概率上升"。

`phase²` 这个权重意味着**早期引导弱、后期引导强**：早期位姿还在自由空间乱飘，谈稳定性没有意义。

### 11.3 碰撞精修阶段

跑完主循环后，代码再跑 100 步专门的碰撞精修，权重手工调度：

```python
damping_energy   = 5e-3 * ((refine_step / 100) ** 2)
damping_collision = 0.005 * (1 - ((refine_step / 100) ** 2))
delta = mask[:, None] * (damping_energy * delta_energy - collision_grad * damping_collision)
```

含义是：**先修位置，后修碰撞**——能量项权重从 0 升到最大，碰撞项权重从最大降到 0，最后几十步几乎只在推碰撞。

### 11.4 与论文的不一致

论文式 (8) 写"$t\ge t_c$ 时启用碰撞引导"，但正文说"用最后 50 步做碰撞精化"，而 $t$ 是从大到小递减的，两句话方向相反。代码的实际做法是：先 200 步主采样，再 25 步关噪声精修，最后 100 步碰撞精修。**以代码为准**。

因此，这一节说明了"约束怎么被塞进采样"。下一节把整个推理流程串起来。

---

## 12. 推理流程

### 12.1 步骤

```text
1. 读入物体网格 → 居中 → 缩放到单位球 → 采样 1000 点 → ×8 → 随机绕 z 旋转
2. model.set_latent(P)：算一次场景特征并缓存
3. 初始化 300 个随机位姿对（均匀随机旋转 + 平移）
4. 200 步朗之万：∇E + 力封闭引导 + 噪声
5. 25 步关噪声精修（纯梯度下降）
6. 100 步碰撞精修
7. 输出 300 个 (2,4,4) 位姿 + 能量 + 力封闭概率 + 碰撞概率
8. 按能量排序；外部再做可达性、自碰撞、夹爪宽度过滤
```

### 12.2 时间与显存（估算，未实测）

| 项 | 估算 |
|---|---|
| 单物体 300 个抓取对 | 消费级 GPU 约 2–10 s；CPU 数十秒到数分钟 |
| 显存 | batch 300 约 2–4 GB |
| 场景编码 | 只算一次，占比较小 |

因此，这一节说明了"怎么从点云拿到 300 个位姿"。下一节把它和现有 Heatmap 方案放在一起比较。

---

## 13. 与 HGGD 的定位差异

| 维度 | HGGD 类方法 | DAGDiff |
|---|---|---|
| 网络角色 | 判别式：逐像素打分 | 生成式：学密度梯度 |
| 输出 | 热力图 + 离散角度 | 12 维向量场（能量） |
| 位姿空间 | 图像网格 × 角度分箱 | 连续 $SE(3)\times SE(3)$ |
| 取解方式 | argmax + NMS | 200 步采样 |
| 多解 | 峰值附近重复 | 不同种子进不同峰 |
| 加约束 | 只能后处理筛 | 梯度引导，测试时注入 |
| 速度 | 毫秒级 | 秒级 |

两者不是替代关系：HGGD 适合"桌面小物体、速度优先"，DAGDiff 适合"大物体、需要侧向夹持、对成功率敏感"。

因此，这一节说明了方法定位。下面列出它会在哪里坏掉。

---

## 14. 失败模式与边界

| 情况 | 现象 | 根因 |
|---|---|---|
| 点云不完整 | 生成的抓取穿模或悬空 | 训练分布是完整形状，单视角点云有遮挡 |
| 多物体同场景 | 抓取落到错误物体 | 模型假设"一张点云 = 一个物体" |
| 尺度不一致 | 抓取位置偏移 | 归一化四步（去均值/单位球/×8/旋转）没复现 |
| 旋转接近 $\pi$ | 位姿跳变 | Logmap 在 $\pi$ 处不连续 |
| 平移与旋转单位混用 | 引导偏向某一维 | 单一 $\sigma$ 同时作用于米和弧度 |
| 分类器过尖 | 引导无效 | $\nabla\log C$ 在饱和区接近 0 |
| 采样步数不足 | 收敛不充分 | 200 步是经验值 |

静默失败：能量头输出的标量没有物理量纲，**无法从数值上判断"这个抓取是否真的可行"**，必须靠下游的碰撞检测和 IK 校验兜底。

因此，这一节给出了风险边界。下面是参数与代码的对照。

---

## 15. 参数表

| 参数 | 位置 | 当前值 | 说明 |
|---|---|---|---|
| `T` | `grasp_samplers.py` | 200 | 朗之万步数（论文写 250） |
| `T_fit` | 同上 | 25 | 关噪声精修步数（论文写 50） |
| 碰撞精修步数 | 同上 | 100 | 硬编码 |
| `alpha` | 同上 | 1e-3 | 步长基数 |
| `noise_std` | 同上 | 0.5 | 采样噪声幅度 |
| `sigma`（训练） | `denoising_loss.py` | 0.25 | VE 调度参数 |
| `sigma`（采样） | `grasp_samplers.py` | 0.5 | **与训练不一致** |
| `n_grasps` | 命令行 | 300 | 每物体候选数 |
| `num_input_points` | 配置 | 1000 | 点数 |
| `n_points` | 配置 | 30 | 查询点数 |

> `sigma` 训练用 0.25、采样用 0.5，是代码里的既有事实，是否为有意设计未见说明；复现时建议先按原样跑，再做敏感性对比。

---

## 16. 公式—代码对照

| 论文 | 代码 | 说明 |
|---|---|---|
| 式 (2) 加噪 | `perturbed_x = xw + z * std` | 在 12 维空间加噪 |
| 式 (4) 去噪损失 | `L1Loss(grad_energy, z/std)/10` | 回归的是 $\nabla E$，符号与论文相反 |
| 式 (1) 得分 | `d_phi = autograd.grad(e.sum(), phi)` | $s=-\nabla E$ |
| 式 (3) 反向步 | `delta = -0.5*c_lr*d_phi + sqrt(c_lr)*noise` | 朗之万 |
| 式 (8) 引导 | `d_phi = d_phi - phase²*classifier_grad` | 力封闭引导 |

---

## 17. 接到当前工程

### 17.1 现状

当前链路（[双臂抓取完整流程_实现说明.md](双臂抓取完整流程_实现说明.md)）：RGB-D → YOLO + SAM2 → 每个物体 mask → HGGD 全图前向 → 左右切 heatmap → 6D 候选 → QP 配对。

DAGDiff 若要接进来，替换的是"候选生成 + 配对"这一段，前面感知不变。

### 17.2 数据流改造

```text
RGB-D
  → YOLO + SAM2 → 物体 mask
  → mask + 深度 → 物体点云（相机系）
  → [方案 A] 与预存 mesh 做配准/补全 → 完整点云
    [方案 B] 单视角点云直接送入（需接受域差异）
  → 去均值 → 单位球缩放 → ×8 → （随机 z 旋转可关掉）
  → DAGDiff → 300 个抓取对（物体系）
  → 乘回相机系 → TF 到臂基系
  → 可达性/自碰撞/夹爪宽度过滤 → 交给执行
```

### 17.3 必须一致的归一化

```python
mean  = mesh.sample(1000).mean(0)
mesh.vertices -= mean
scale = np.max(np.linalg.norm(mesh.vertices, axis=1))
mesh.apply_scale(1 / (2 * scale))
P = mesh.sample(1000) * 8.0
P -= P.mean(0)
```

四步少一步，输出就会整体偏。**这是最容易踩的坑**。

### 17.4 落地检查清单

- [ ] 点云是否单物体、是否已去背景
- [ ] 归一化四步是否与训练一致
- [ ] 输位姿是否乘回了相机系
- [ ] 是否做了手眼变换（相机 → 臂基）
- [ ] 是否做了 IK 可达性检查
- [ ] 是否做了双臂自碰撞检查
- [ ] 夹爪宽度是否在范围内
- [ ] 是否按能量排序取 top-k

### 17.5 风险

1. **域差异**：训练用完整 mesh 采样，实机是单视角点云；论文自己把"部分观测"列为 future work。
2. **无执行链路**：代码只输出位姿，不含 IK/规划。
3. **速度**：秒级，若要求实时（>5 Hz）需要模型蒸馏或减少步数。
4. **依赖重**：`torch-scatter`、`theseus-ai`、`scikit-sparse`，建议 Docker 固化。

---

## 18. 结论与遗留

### 18.1 已解决

- 得分函数的含义、求导对象、计算方式（第 5 节）；
- Tweedie 公式的完整推导（第 6 节）；
- 从加噪到采样、从能量到引导的完整链路（第 4、7、8、11 节）；
- 代码与论文的对应关系及三处不一致（第 8.3、11.4、15 节）。

### 18.2 未解决

- 真实点云上的效果未实测；
- 推理耗时未在本机实测（当前环境 GPU 不可见）；
- 训练所需算力官方未公布。

### 18.3 下一步

1. 跑通官方 demo（`try_meshes/monitor.obj`），确认环境；
2. 写点云适配脚本，用同一物体对比"mesh 输入"与"点云输入"的输出差异；
3. 若差异大，再做部分点云增强的微调。

---

## 19. 来源

- 论文：Karim et al., *DAGDiff*, arXiv:2509.21145v2（[译文](DAGDiff_中文全文翻译.md)）
- 代码：https://github.com/DAG-Diff/dual-arm-grasp-diffusion
- 数据集：https://huggingface.co/datasets/faizalkarim/dagdiff-dataset
- 项目页：https://dag-diff.github.io/dagdiff/
- 前置工作：SE(3)-DiffusionFields（Urain et al., ICRA 2023）、CGDF（Singh et al., IROS 2024）、DG16M（Karim et al., IROS 2025）
