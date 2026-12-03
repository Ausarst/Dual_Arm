# DAGDiff 数学原理推导：位姿表示、得分、能量与分类器引导

> 对象：Karim et al., *DAGDiff: Guiding Dual-Arm Grasp Diffusion to Stable and Collision-Free Grasps*, ICRA 2026（arXiv:2509.21145v2）。
> 依据：`work/paper_en.txt`、`dag/` 代码副本（行号以该副本为准）、`DAGDiff_扩散抓取原理与实现.md`（仅核对事实）。
> 编号：论文公式写“论文式 (n)”，本文推导编号写 $(M1),(M2),\dots$，两套不混用。

## 0. 范围与结论

### 0.1 本文回答什么

DAGDiff 把双臂抓取写成 $SE(3)\times SE(3)$ 上的扩散过程。本文按“一个量怎么定义、怎么算、代码在哪一行”推十件事：位姿怎么变成定长向量（第 2 节）；前向加噪与一步到任意时刻（第 3 节）；$\epsilon$、得分、速度怎么换算（第 4 节）；得分的定义与方向（第 5 节）；去噪损失与变分下界、得分匹配的对应（第 6 节）；反向采样与噪声作用（第 7 节）；能量、三个头、分阶段训练（第 8 节）；分类器引导（第 9 节）；张量形状与函数名（第 10 节）；失败模式与参数表（第 11、12 节）。

### 0.2 输入输出

| 项 | 内容 | 单位/坐标系 |
|---|---|---|
| 输入 | 单物体点云 $P\in\mathbb{R}^{1000\times3}$ | 归一化长度，物体系 |
| 输出 | $M$ 个抓取对 $H_i=(H_{i,1},H_{i,2})$，每个 $H$ 是 $4\times4$ 齐次矩阵；代码 $M=300$ | 归一化长度 + 弧度，物体系 |
| 附带 | 每对能量 $E$、力封闭概率 $C^{FC}$、每臂碰撞概率 $C^{Col}$ | 无量纲 / $[0,1]$ |

### 0.3 不在本文范围

实机执行、逆运动学、双臂自碰撞、规划、DG16M 构建、训练算力。这些代码里没有实现，本文不替它们编公式。

### 0.4 一句话结论

被学习的只有一个标量能量场 $E_\alpha(H,P,\tau)$：训练用“加噪—猜噪声”把 $\nabla_H E_\alpha$ 校准到 $\epsilon/\sigma_\tau$；推理从随机位姿做 200 步退火朗之万，中途把力封闭与碰撞分类器的对数几率梯度按 $phase^2$ 叠上去。两个分类器的梯度只在测试时注入；但力封闭头与能量头共享特征、参与联合训练，所以它间接改变了生成模型，只有碰撞头是按论文最后单独训练的。

## 1. 符号与数据流

### 1.1 符号表

扩散文献里同一字母常有三义，本文先固定：**位姿向量用 $\xi$**（代码 `xw`），**速度用 $v$**（第 4 节）。论文正文用 $v$ 表示位姿向量，读论文时替换。$SE(3)$ 是 Special Euclidean Group（特殊欧氏群，三维刚体变换）；$SO(3)$ 是 Special Orthogonal Group（特殊正交群，三维旋转）。

| 符号 | 代码变量 | 含义 | 形状 | 单位/坐标系 |
|---|---|---|---|---|
| $P$ | `visual_context` | 点云，条件变量 | $B\times1000\times3$ | 归一化长度，物体系 |
| $H$ | `x_ene_pos` | 一对夹爪的位姿 | $B\times G\times2\times4\times4$ | 物体系 |
| $\xi$ | `xw` | $\mathrm{Logmap}_2(H)$ | $BG\times12$ | 长度+弧度 |
| $\tau$ | `random_t`/`phase` | 噪声等级 | 标量 | 无量纲，$(0,1]$ |
| $\sigma_\tau$ | `std` | 边缘噪声标准差 | 标量 | 同 $\xi$ |
| $z$ | `z` | 前向注入的标准高斯噪声 | $BG\times12$ | — |
| $E_\alpha$ | `energy`/`e` | 标量能量，$\alpha$ 为网络参数 | $BG\times1$ | 无量纲 |
| $s$ | 无（用 `-grad_energy`） | 得分 $\nabla_\xi\log p_\tau$ | $BG\times12$ | $\xi$ 的倒数单位 |
| $C^{FC}_\beta$ | `pred_label` | 力封闭概率，$\beta$ 为参数 | $BG\times1$ | $[0,1]$ |
| $C^{Col}_\gamma$ | `collision_pred` | 碰撞概率，$\gamma$ 为参数 | $2BG\times1$ | $[0,1]$ |
| $P_q,P_H$ | `points`,`p` | 查询点、$H P_q$ | $30\times3$，$2BG\times30\times3$ | 夹爪系、物体系 |
| $c_{lr},\eta$ | `c_lr` | 步长、朗之万步长 $\eta=\sqrt{c_{lr}}$ | 标量 | 无量纲 |
| $d_\phi$ | `d_phi` | 坐标梯度 $\partial E/\partial\xi$ | $BG\times12$ | — |
| $B,G$ | — | 物体批大小、每物体抓取数 | 训练 $8,64$ | — |

### 1.2 单位与坐标系

训练数据经“去均值 → 缩放到单位球 → 乘 8”：顶点最大范数先压到 $0.5$，采样点乘 8 后约 $4$（`scripts/sample/generate_dual_6d_grasp_poses.py:63-96`）。故代码 1 个长度单位 $=s_{\max}/4$ 米（$s_{\max}$ 为去均值后网格顶点最大范数）；脚本只写了 `*1/8*1/scaling`（164-168 行），`scaling` 恒为 1，所以它只把平移换回归一化网格尺度，**不是米**。旋转分量是旋转向量，模长为旋转角，单位弧度。**同一个 $\sigma_\tau$ 同时作用于长度与弧度**，这是建模假设而非量纲正确，第 11 节列为失败来源。

### 1.3 数据流

```text
训练  H ──Logmap₂──► ξ ──+σ_τ z──► ξ̃ ──Expmap₂──► H̃
      P ──VN-PointNet──► 三平面 ──► LocalDecoder(H̃ 查询) ──► F_θ ──► 能量头/FC 头/碰撞头
推理  随机位姿×300 ──200 步退火朗之万（∇E+phase²∇logit_FC+噪声）──►25 步关噪声──►100 步碰撞精修
```

VN-PointNet 是 Vector Neuron PointNet（向量神经元点云网络，SO(3)-等变）；输出特征经三平面投影与 UNet（U 形卷积网络）变成可双线性插值的稠密特征场。

## 2. 位姿表示：从 $SE(3)\times SE(3)$ 到 $\mathbb{R}^{12}$

### 2.1 为什么不能直接对 $4\times4$ 矩阵加噪

$$
H=\begin{bmatrix}R & t\\ 0 & 1\end{bmatrix},\qquad R\in SO(3),\ t\in\mathbb{R}^3 .
$$

$SO(3)$ 是流形不是向量空间：两个旋转矩阵相加一般不再正交，$\det$ 也不再为 1。直接加高斯会得到非法位姿。扩散模型的核心动作就是加噪，所以必须先找对加法封闭的坐标。

### 2.2 单臂的对数/指数映射

取轴角 $\omega=\theta u$（$\theta\in[0,\pi]$ 为旋转角，$u$ 为单位轴），$[\omega]_\times=\begin{bmatrix}0&-\omega_3&\omega_2\\ \omega_3&0&-\omega_1\\ -\omega_2&\omega_1&0\end{bmatrix}$。指数映射即 Rodrigues 公式：

$$
\mathrm{Exp}(\omega)=\exp([\omega]_\times)=I+\frac{\sin\theta}{\theta}[\omega]_\times+\frac{1-\cos\theta}{\theta^2}[\omega]_\times^2,\qquad
\mathrm{Log}(R)=\frac{\theta}{2\sin\theta}(R-R^{\mathsf T}),\quad \theta=\arccos\frac{\operatorname{tr}R-1}{2}. \tag{M1}
$$

> 来源：标准 $SO(3)$ 公式；代码由 theseus 的 `SO3.exp_map`/`SO3.log_map` 实现（`se3dif/utils/geometry_utils.py:18,28`）。

单臂 6 维坐标是“平移直拼旋转向量”：$\xi_{\text{arm}}=[t;\omega]$，$H=\begin{bmatrix}\mathrm{Exp}(\omega)&t\\0&1\end{bmatrix}$。代码 `log_map` 返回 `cat((t,w))`，**平移在前、旋转在后**（`geometry_utils.py:22-23`）。

**必须说清的细节**：真正的 $SE(3)$ 群指数是 $H=\exp([\rho,\omega]_\times)$，平移分量 $t=V(\omega)\rho$，其中 $V(\omega)=I+\frac{1-\cos\theta}{\theta^2}[\omega]_\times+\frac{\theta-\sin\theta}{\theta^3}[\omega]_\times^2$ 是左雅可比。代码省略 $V$，用的是收缩映射 $(t,\omega)\mapsto(\mathrm{Exp}(\omega),t)$，**不是李代数到李群的指数**。本文与代码保持一致，但读者不要把它当严格李代数坐标；论文未区分。

### 2.3 双臂拼接

$$
\xi=\mathrm{Logmap}_2(H)=\mathrm{Logmap}(H_1)\oplus\mathrm{Logmap}(H_2),\qquad H=\mathrm{Expmap}_2(\xi),\qquad \xi=[t_1,\omega_1,t_2,\omega_2]. \tag{M2}
$$

> 来源：论文式 (2) 上方的定义；`denoising_loss.py:31-33`。两臂只是并列的 12 维坐标，模型不显式区分左右。

### 2.4 逆映射为什么一定是合法旋转

解码时任意 $\xi$ 都能变成合法位姿，无需归一化。只用两条矩阵指数性质：$\exp(A)^{-1}=\exp(-A)$，故 $R^{\mathsf T}R=\exp(-[\omega]_\times)\exp([\omega]_\times)=I$；$\det\exp(A)=\exp(\operatorname{tr}A)$，反对称矩阵迹为 0，故 $\det R=1$。两条合起来即 $R\in SO(3)$。**$\mathrm{Exp}$ 的值域自动落在 $SO(3)$ 内**，噪声把 $\omega$ 推多大都不会产生非正交矩阵——这就是选这个参数化的根本理由。

反向 $\mathrm{Log}$ 只接受已是旋转的矩阵：代码先用 `SO3_R3(R=H[...,:3,:3],...)` 由 theseus 校验（`geometry_utils.py:16-18`）。$\mathrm{Log}(\mathrm{Exp}(\omega))=\omega$ 在 $\theta<\pi$ 成立；$\theta=\pi$ 时 $+\omega$ 与 $-\omega$ 对应同一旋转，$\sin\theta=0$ 使式 (M1) 奇异，只能靠程序分支。这是唯一奇点。

### 2.5 为什么不用四元数、欧拉角、6D 表示

| 方案 | 参数 | 约束 | 奇异性 | 能否直接加高斯 |
|---|---|---|---|---|
| 旋转向量（本文） | 3 | 无 | $\theta=\pi$ | 能，Exp 后自动合法 |
| 四元数 quaternion | 4 | 单位模长 | 无，但 $q$ 与 $-q$ 同旋转 | 不能，归一化会扭曲噪声 |
| 欧拉角 | 3 | 无 | 万向锁、角度环绕 | 能，但环绕处跳变 |
| 6D 表示（Zhou et al. 2019） | 6 | 无 | 无 | 能，但需 Gram–Schmidt，且非李代数 |

选旋转向量四条理由：对加法封闭（扩散前提）；无约束（噪声不被归一化扭曲）；参数最少（无冗余方向浪费噪声）；与 theseus 的可微 `exp_map`/`log_map` 配套（梯度能回传到 $\xi$，这是第 9 节引导的前提）。代价见第 11 节：欧氏距离只是测地距离的局部近似；$\theta\to\pi$ 不连续；长度与弧度共享 $\sigma$。

## 3. 前向加噪

### 3.1 定义

$$
\tilde H_\tau=\mathrm{Expmap}_2\big(\mathrm{Logmap}_2(H)+\sigma_\tau z\big),\qquad z\sim\mathcal N(0,I_{12}). \tag{M3}
$$

> 来源：论文式 (2)；`denoising_loss.py:36-40`（`perturbed_x = xw + z*std[...,None]`）。加噪发生在 $\xi$ 上，不在矩阵元素上。

### 3.2 噪声调度

$$
\sigma_\tau=\sqrt{\frac{\sigma_{\max}^{2\tau}-1}{2\ln\sigma_{\max}}},\qquad \sigma_{\max}<1. \tag{M4}
$$

> 来源：`denoising_loss.py:18-19`，默认 `sigma=0.25`；采样器 `grasp_samplers.py:29-30` 用 `0.5`。

来历：方差爆炸随机微分方程（Variance Exploding Stochastic Differential Equation，VE-SDE）$\mathrm dx=g(\tau)\mathrm dw$，取 $g(\tau)=\sigma_{\max}^{\tau}$，由伊藤等距，边际方差为 $\int_0^\tau g^2\mathrm ds=(\sigma_{\max}^{2\tau}-1)/(2\ln\sigma_{\max})$，开方即式 (M4)。$\tau=0$ 时为 0；$\sigma_{\max}=0.25$ 时 $\sigma_1\approx0.5815$，$0.5$ 时 $\approx0.7355$。**代码只用了闭式结果，没有真的积分 SDE**。

### 3.3 闭式边缘分布

给定干净样本 $\xi_0$，$q(\xi_\tau\mid\xi_0)=\mathcal N(\xi_0,\sigma_\tau^2I)$；对整个数据分布边缘化得高斯混合：

$$
p_\tau(\xi\mid P)=\int p_{\text{data}}(\xi_0\mid P)\,\mathcal N(\xi;\xi_0,\sigma_\tau^2I)\,\mathrm d\xi_0 . \tag{M5}
$$

$\tau$ 越大核越宽、混合越平滑；$\tau\to0$ 退化为数据分布的尖峰。这就是第 5 节要求对数的对象。**注意：$p_\tau$ 在 $\mathbb{R}^{12}$ 上是高斯混合，在 $SE(3)\times SE(3)$ 上不是**——式 (M3) 是经 $\mathrm{Expmap}_2$ 的推前（pushforward），会扭曲密度。代码全在坐标上算，自洽；但把 $p_\tau$ 解释成群上高斯就错了。

### 3.4 为什么能一步跳到任意 $\tau$

高斯在加法下可合并。设 $\xi_s=\xi_0+\sigma_s z_1$，再令 $\xi_\tau=\xi_s+\sqrt{\sigma_\tau^2-\sigma_s^2}\,z_2$，$z_2\perp z_1$，则

$$
\xi_\tau=\xi_0+\sigma_s z_1+\sqrt{\sigma_\tau^2-\sigma_s^2}\,z_2=\xi_0+\sigma_\tau z
\quad\Longrightarrow\quad
q(\xi_\tau\mid\xi_0)=\int q(\xi_s\mid\xi_0)q(\xi_\tau\mid\xi_s)\mathrm d\xi_s . \tag{M6}
$$

任意两步可合成一步，这就是训练时“每个样本只采一个 $\tau$、直接算 $\xi_\tau$”的合法性来源。**该性质只在向量空间成立**：群上 $\mathrm{Exp}(a)\mathrm{Exp}(b)\ne\mathrm{Exp}(a+b)$（差异由 Baker–Campbell–Hausdorff 公式给出），$\sigma$ 大时坐标上的“一步到位”与群上的逐步加噪不同。论文未讨论。

### 3.5 组件卡

输入 $\xi_0$（$BG\times12$）、$\tau$、$z$；输出 $\xi_\tau$ 与 $\sigma_\tau$；单位同 $\xi$；作用是构造训练对并定义平滑分布族 $p_\tau$。失败情况：$\tau$ 范围与推理不一致；训练 $\sigma_{\max}=0.25$、采样 $0.5$，同一 $\tau$ 下目标尺度差 $\sqrt2$ 倍（第 12 节）。

## 4. 网络预测什么：$\epsilon$、得分、速度

### 4.1 三种参数化与换算

设 $\xi_\tau=\xi_0+\sigma_\tau z$。由 $q(\xi_\tau\mid\xi_0)=\mathcal N(\xi_0,\sigma_\tau^2I)$，

$$
\nabla_{\xi_\tau}\log q(\xi_\tau\mid\xi_0)=-\frac{\xi_\tau-\xi_0}{\sigma_\tau^2}=-\frac{z}{\sigma_\tau}
\quad\Longrightarrow\quad
s(\xi,\tau)=\mathbb E\!\left[-\frac{z}{\sigma_\tau}\mid\xi\right],\qquad \epsilon=-\sigma_\tau s . \tag{M7}
$$

即**得分是“当时注入的噪声”的条件期望除以 $-\sigma_\tau$**。速度 $v=\mathrm d\xi/\mathrm d\tau$ 是概率流常微分方程（probability-flow Ordinary Differential Equation，概率流 ODE）的切向量，由 $\mathrm d\xi/\mathrm d\tau=-\frac12g^2s$、$g^2=\mathrm d(\sigma_\tau^2)/\mathrm d\tau=2\sigma_\tau\dot\sigma_\tau$ 得

$$
v=-\sigma_\tau\dot\sigma_\tau s=\dot\sigma_\tau\epsilon,\qquad
s=-\frac{v}{\sigma_\tau\dot\sigma_\tau},\qquad
\nabla_\xi E=-s=\frac{\epsilon}{\sigma_\tau}. \tag{M8}
$$

> 来源：$\nabla E=-s$ 为论文式 (1)；其余为标准换算。$\dot\sigma_\tau>0$（由式 (M4) 可验证）。

| 量 | 定义 | 用 $s$ 表示 | 用 $\epsilon$ 表示 | 代码 |
|---|---|---|---|---|
| $\epsilon$ | 前向噪声 | $-\sigma_\tau s$ | — | `z` |
| $s$ | $\nabla_\xi\log p_\tau$ | — | $-\epsilon/\sigma_\tau$ | `-grad_energy` |
| $v$ | 概率流速度 | $-\sigma_\tau\dot\sigma_\tau s$ | $\dot\sigma_\tau\epsilon$ | 无 |
| $\nabla_\xi E$ | 能量梯度 | $-s$ | $\epsilon/\sigma_\tau$ | `grad_energy` |

### 4.2 代码实际预测什么

**代码不预测 $\epsilon$ 也不预测 $v$，只输出标量 $E_\alpha$，再对输入求导**（`denoising_loss.py:44-48`）：

```python
energy = model(perturbed_H, random_t, batch=batch, dual=True)
grad_energy = torch.autograd.grad(energy.sum(), perturbed_x, only_inputs=True,
                                  retain_graph=True, create_graph=True)[0]
```

`perturbed_x` 是 $\xi_\tau$ 且标了 `requires_grad_(True)`（同文件 41 行），所以梯度是“输出对输入坐标”的导数，不是对参数或真值。收敛后 $\nabla E\approx\epsilon/\sigma_\tau$。

仓库另有直接回归 6 维向量场的 `NaiveSE3DiffusionModel`（`grasp_dif.py:17-57`，末行 `return v/(std**2)`），但**双臂流程没有实例化它**；`diffusion.py` 里的 DDPM（Denoising Diffusion Probabilistic Models，去噪扩散概率模型）`beta/alpha_hat/forward_images` 也未被引用，属上游遗留。读代码时别把它们当 DAGDiff 的前向过程。

### 4.3 为什么用能量而不是直接回归向量

可排序（标量能给 300 个候选排序）；可加引导（贝叶斯合成作用在概率/能量上，取对数后是梯度相加）；无归一化（能量零点任意，网络不必学随 $\tau$ 变化的尺度）。代价是能量没有物理量纲，数值不可解释，只能用梯度（第 11 节）。

## 5. 得分函数

### 5.1 定义

$$
s(H,P,\tau)=\nabla_H\log p_\tau(H\mid P). \tag{M9}
$$

> 来源：论文第 III-A 节 “$s(H,P,t)=\nabla_H\log p_t(H|P)$”。

梯度只对位姿求，点云 $P$ 是条件不是变量；$p_\tau$ 是加噪后的分布；$\tau$ 是这族分布的编号，同一 $H$ 在不同 $\tau$ 下得分不同。

### 5.2 与噪声的关系（Tweedie）

由 $p(\xi_0\mid\xi_\tau)=p_{\text{data}}(\xi_0)\mathcal N(\xi_\tau;\xi_0,\sigma_\tau^2I)/p_\tau(\xi_\tau)$ 对 $\xi_\tau$ 求梯度并对 $\xi_0$ 取期望：

$$
\nabla_{\xi_\tau}\log p_\tau=\frac{\mathbb E[\xi_0\mid\xi_\tau]-\xi_\tau}{\sigma_\tau^2},\qquad
\mathbb E[z\mid\xi_\tau]=-\sigma_\tau s,\qquad
\mathbb E[\xi_0\mid\xi_\tau]=\xi_\tau+\sigma_\tau^2 s. \tag{M10}
$$

它说明两件事：“猜噪声”和“算得分”只差 $-\sigma_\tau$；“去噪”就是从 $\xi_\tau$ 沿得分走 $\sigma_\tau^2$ 到达后验均值。

### 5.3 为什么负梯度指向高密度区

沿 $s$ 走一小步 $\delta s$（$\delta>0$），一阶泰勒展开：

$$
\log p_\tau(\xi+\delta s)\approx\log p_\tau(\xi)+\delta\,s^{\mathsf T}s=\log p_\tau(\xi)+\delta\|s\|^2\ \ge\ \log p_\tau(\xi). \tag{M11}
$$

只要 $s\ne0$，沿 $s$ 走对数密度必增，沿 $-s$ 必减。又 $E=-\log p+\text{const}$，故沿 $\nabla E$ 走能量增、概率减，沿 $-\nabla E$ 走才是概率增。**不是“指向最近训练样本”**：期望对整个后验取，权重 $w_i\propto\exp(-\|\xi-\xi_i\|^2/2\sigma_\tau^2)$，得分是各样本方向的加权平均，只有 $\sigma_\tau\to0$ 才退化为最近邻。

### 5.4 一维手算例

设 $p$ 是中心在 $-1$ 与 $+1$、标准差 $0.3$ 的等权混合，问 $x=0.1$ 处得分。权重 $w_-=e^{-6.722}\approx0.00120$，$w_+=e^{-4.5}\approx0.01111$，则

$$
s(0.1)=\frac{\sum_i w_i(\mu_i-x)/\sigma^2}{\sum_i w_i}
=\frac{0.00120\times(-12.22)+0.01111\times10.0}{0.01231}\approx7.83>0 .
$$

$s>0$ 表示往右概率变大，右边正是权重更大的峰 $+1$；在 $x=0$ 处两权重相等、$s=0$，是不稳定平衡点。这个例子同时说明得分处处有定义，不只在峰上。

### 5.5 条件化与 $\log$ 的作用

$P$ 只在条件里，$\nabla_H\log p(H\mid P)=\nabla_H\log p(H,P)-\nabla_H\log p(P)$，而 $\nabla_H\log p(P)=0$，所以条件化在求梯度这一步是免费的：不需要算 $p(P)$。取 $\log$ 有三个作用：归一化常数 $Z$ 满足 $\nabla\log(p/Z)=\nabla\log p-\nabla\log Z=\nabla\log p$，高维下算不出的配分函数自动消失；多个独立约束相乘取对数变相加，第 9 节的引导才能“加”进去；密度绝对数值可小到下溢，对数后仍可比较。

## 6. 训练目标：去噪损失从哪来

### 6.1 从变分下界到噪声回归

设前向为马尔可夫链、反向为 $p_\theta$，则

$$
\log p_\theta(\xi_0)\ge\mathbb E_q\Big[\log p_\theta(\xi_T)-\sum_{t=1}^{T}\log\frac{q(\xi_t\mid\xi_{t-1})}{p_\theta(\xi_{t-1}\mid\xi_t)}\Big]. \tag{M12}
$$

> 来源：标准结果（Ho et al. 2020）。证据下界（Evidence Lower Bound，ELBO）的中间项可写成两个高斯的 KL 散度（Kullback–Leibler divergence，相对熵）。以 DDPM 记法 $q(\xi_{t-1}\mid\xi_t,\xi_0)=\mathcal N(\tilde\mu_t,\tilde\beta_tI)$，

$$
\tilde\mu_t=\frac{1}{\sqrt{\alpha_t}}\Big(\xi_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\Big),\qquad
\mathrm{KL}=\frac{\|\tilde\mu_t-\mu_\theta\|^2}{2\tilde\beta_t}
=\frac{\beta_t^2}{2\tilde\beta_t\alpha_t(1-\bar\alpha_t)}\|\epsilon-\epsilon_\theta\|^2 . \tag{M13}
$$

系数与 $\theta$ 无关，可并入权重。所以**最小化变分下界等价于最小化噪声预测误差**——这就是“去噪损失”的来历。VE 连续版本把式 (M13) 换成对 $\tau$ 的积分，结论相同；代码实际用的是 VE 分支（第 3.2 节），此处只借 DDPM 的离散推导说明“为什么是噪声回归”。

### 6.2 从得分匹配到同一目标

去噪得分匹配（Denoising Score Matching，DSM）的目标是 $J(\theta)=\mathbb E\|s_\theta-\nabla\log p_\tau\|^2$。真实得分未知，但 Vincent 恒等式说

$$
J(\theta)=\mathbb E_{\xi_0,\xi_\tau}\big\|s_\theta(\xi_\tau)-\nabla_{\xi_\tau}\log q(\xi_\tau\mid\xi_0)\big\|^2+C,
\qquad \nabla_{\xi_\tau}\log q(\xi_\tau\mid\xi_0)=-\frac{z}{\sigma_\tau}, \tag{M14}
$$

$C$ 与 $\theta$ 无关（证明：展开平方，交叉项用 $\mathbb E[\nabla\log q(\xi_\tau\mid\xi_0)\mid\xi_\tau]=\nabla\log p_\tau(\xi_\tau)$）。于是“得分匹配”与“噪声回归”是同一目标的两种写法：回归 $s_\theta$ 目标取 $-z/\sigma_\tau$，回归 $\nabla E=-s$ 目标取 $+z/\sigma_\tau$。

### 6.3 代码的损失

$$
\mathcal L_{\text{diff}}=\frac{1}{10}\Big\|\nabla_\xi E_\alpha(\xi_\tau,P,\tau)-\frac{z}{\sigma_\tau}\Big\|_1 . \tag{M15}
$$

> 来源：`denoising_loss.py:51-53`（`L1Loss(grad_energy, z/std)/10`）。与式 (M14) 对照，代码回归 $\nabla E$、目标 $+z/\sigma_\tau$，与第 5 节 $\nabla E=\epsilon/\sigma$ 一致。

### 6.4 与论文式 (4) 的符号差异

论文式 (4) 写 $\|s_\alpha-\epsilon_\tau/\sigma_\tau\|_1$。代入论文式 (1) $s_\alpha=-\nabla E$ 得 $\|\nabla E+\epsilon/\sigma\|_1$，与代码的 $\|\nabla E-\epsilon/\sigma\|_1$ 差一个负号。

> 不一致：论文式 (4) 与式 (1) 联立后符号自相矛盾；代码（`denoising_loss.py:53`）回归 $\nabla E\approx+\epsilon/\sigma$。本文以代码为准：$\nabla E$ 拟合 $+\epsilon/\sigma$，$s=-\nabla E$。读论文时把式 (4) 的 $s_\alpha$ 理解为 $+\nabla E$ 才自洽。

### 6.5 L1 与 L2、时间采样

式 (M14) 用 L2 时最优解是条件均值 $\mathbb E[-z/\sigma\mid\xi_\tau]$，恰等于得分，无偏；换 L1 后最优解是条件**中位数**。若后验是对称的高斯混合，中位数等于均值、两者同解；真实数据权重不对称，中位数会偏离，L1 学到“稳健版得分”，尾部更稳、峰附近有偏。除以 10 只是全局缩放，不改最优点，但改变它与其它损失（分类器损失 /5、SDF 损失 ×5）的相对权重。

训练时 $\tau\sim U(10^{-5},1)$（`denoising_loss.py:36`），每样本独立采一个。式 (M14) 对每个 $\tau$ 非负，故不加权仍是合法得分匹配目标，只是各噪声级别的精度不同；代码**没有**乘 $\sigma_\tau^2$ 之类的平衡权重，小 $\tau$ 与大 $\tau$ 对梯度贡献相同。是否最优：未验证。

## 7. 反向采样

### 7.1 朗之万动力学

过阻尼朗之万随机微分方程 $\mathrm d\xi=\frac12\nabla\log p\,\mathrm dt+\mathrm dw$ 的平稳分布是 $p$：把漂移 $-\nabla U$ 与扩散系数 $\sqrt2$ 代入 Fokker–Planck 方程，$p\propto e^{-U}$ 使概率流为零。这是“带噪声的梯度上升能采样整个分布”的依据。

### 7.2 离散更新式

对朗之万方程取步长 $\Delta t=\eta^2$ 的 Euler–Maruyama 离散：

$$
\xi_{k+1}=\xi_k+\frac{\eta^2}{2}\nabla\log p(\xi_k)+\eta\epsilon_k
=\xi_k-\frac{\eta^2}{2}\nabla E(\xi_k)+\eta\epsilon_k,\qquad \epsilon_k\sim\mathcal N(0,I). \tag{M16}
$$

> 来源：论文式 (3)；`grasp_samplers.py:88-92`：`delta = -0.5*c_lr*d_phi + np.sqrt(c_lr)*noise`，`d_phi` 是 $\nabla E$，`np.sqrt(c_lr)` 就是 $\eta$。**$c_{lr}$ 不是学习率，而是步长的平方**。

三处细节：更新发生在坐标上（先算 $\xi$ 增量再 `exp_map`，96-98 行），等价于 $\xi\leftarrow\xi+\delta$；论文式 (3) 从排版看在 $H_t$ 处做 $\mathrm{Expmap}_2$（群上收缩），与坐标相加差 BCH 高阶项，前几步步长按 $c_{lr}\approx0.54$、噪声系数 0.37 估算在 0.1–0.5 rad 量级（估算，未实测），不可忽略——以代码为准。梯度是坐标梯度 $\partial E/\partial\xi$，不是 $SE(3)$ 黎曼梯度，链式法则含 $\mathrm{Exp}$ 的雅可比，由 autograd 处理。左右臂按 6+6 切开、各自加噪步进（88-92 行）。

### 7.3 步长调度

退火朗之万取 $c_{lr}=\alpha\sigma_i^2/\sigma_T^2$，$\alpha=10^{-3}$，$\sigma_i=\sigma(\text{phase})$，$\sigma_T=\sigma(10^{-3})$（`grasp_samplers.py:37-43`，$\sigma$ 用 `0.5`）。`phase=(T-t)/T+1e-3` 随迭代从约 1 衰减到约 0.006，步长按 $\sigma_i^2$ 衰减。代入 $T=200$：

| 迭代 | `phase` | $\sigma_i$ | $c_{lr}$ | $\eta=\sqrt{c_{lr}}$ |
|---|---|---|---|---|
| $t=0$ | 1.001 | 0.7356 | 0.542 | 0.736 |
| $t=100$ | 0.501 | 0.601 | 0.361 | 0.601 |
| $t=199$ | 0.006 | 0.0773 | 0.00598 | 0.0773 |

（按式 (M4)、(M16) 计算，非实测。）由于 $\alpha=10^{-3}$ 与 $\sigma_T^2=9.99\times10^{-4}$ 几乎相等，$c_{lr}\approx\sigma_i^2$、$\eta\approx\sigma_i$，步长与噪声等级同步下降——这是 NCSN（Noise Conditional Score Network，噪声条件得分网络）退火采样的标准做法。

### 7.4 每步噪声的作用

1. **收敛到分布而非某个峰**：去掉噪声就退化为梯度上升，只走到最近局部极大；加噪声后平稳分布才是 $p_\tau$，不同种子才能落到不同峰，得到左右手真正不同的解。
2. **补偿前向抹掉的信息**：得分定义在噪声等级 $\sigma_i$ 下，不加同量级噪声，样本会跑到 $p_{\sigma_i}\approx0$ 的区域，得分外推失真。退火就是让“当前噪声级别”与“当前分布”始终匹配。
3. **修正离散化偏差**：Euler–Maruyama 有 $\mathcal O(\eta^2)$ 偏差，噪声项让离散链平稳分布更接近连续解。

**一个代码偏差**：`noise_std=0.5`（`grasp_samplers.py:34`），实际注入 $0.5\sqrt{c_{lr}}\epsilon$，而严格朗之万要求 $\sqrt{c_{lr}}\epsilon$。对 $\mathrm d\xi=a\nabla\log p\,\mathrm dt+b\,\mathrm dw$，平稳分布是 $p^{2a/b^2}$；代入 $a=0.5c_{lr}$、$b^2=0.25c_{lr}$ 得 $p^4$。主循环有效温度是目标的 $1/4$，更偏峰、多样性更低。是否有意：**未验证**。

### 7.5 三段时间表

| 段 | 步数 | 更新内容 | 噪声 | 目的 |
|---|---|---|---|---|
| 主循环 | `T=200` | $-\frac12c_{lr}\nabla E+\frac12c_{lr}phase^2\nabla\operatorname{logit}(C^{FC})$ | 有 | 走到高密度、力封闭区 |
| 拟合 | `T_fit=25` | 只留 $-\frac12c_{lr}\nabla E$（`noise_off=True`，步长固定 0.003） | 无 | 收到位姿峰上 |
| 精修 | 100（硬编码） | 能量项与碰撞项按二次调度混合 | 无 | 推开碰撞 |

> 不一致：论文写 $T=250$、“最后 50 步碰撞精修”；代码是 200+25+100。以代码为准。`noise_off=True` 时 `c_lr` 被强制设为 0.003（44-45 行），与第 7.3 节调度无关。

## 8. 能量与输出头

### 8.1 能量定义

$$
E_\alpha(H,P,\tau)=-\log p_\tau(H\mid P)+\text{const},\qquad s_\alpha(H,P,\tau)=-\nabla_H E_\alpha(H,P,\tau). \tag{M17}
$$

> 来源：论文式 (1)。常数任意，因为只用梯度。“能量低”指在训练分布的高密度区，**不等于物理可行**；两者只在训练数据质量足够时一致。

### 8.2 三个头

| 头 | 输入 | 输出 | 形状 | 损失 | 作用 |
|---|---|---|---|---|---|
| 能量 `decoder` | 一对抓取的 60 点特征拼平 | 标量 $E_\alpha$ | $BG\times1$ | 式 (M15) | 生成动力学、排序 |
| 力封闭 `classifier` | 同一个 `psi_flatten` | $C^{FC}$（Sigmoid） | $BG\times1$ | 二元交叉熵（Binary Cross-Entropy，BCE）/5 | 测试时引导稳定性 |
| 碰撞 `collision_predictor` | **单臂** 30 点特征拼平 | $C^{Col}$（Sigmoid） | $2BG\times1$ | BCE/5 | 测试时推开碰撞 |

> 来源：`loader.py:92-149`（三层 MLP 定义）、`grasp_dif.py:181-207`（`part_forward`/`collision_forward`）。

**为什么能量头和力封闭头看一对、碰撞头只看单臂**：力封闭是“两臂接触力能否抵消任意外力旋量”，本质成对；碰撞是“这个夹爪是否穿过表面”，本质单臂。代码正对应这个物理区别：`part_forward` 把 60 点拼成 420 维（$60\times7$），`collision_forward` 每臂 210 维（$30\times7$）。**耦合点**：能量头与力封闭头吃同一个 `psi_flatten`，所以不是两个独立网络，而是共享特征的两个读出。论文表 II 的消融（事后冻结编码器单训 FC 头，FCE 从 60.14% 掉到 32.37%）支持这一点；**该数字来自论文，本文未复现**。

### 8.3 SDF 辅助头

7 个输出通道中第 0 通道被解释为有符号距离场（Signed Distance Function，SDF）：`compute_sdf` 返回 `psi[...,0]*8.`（`grasp_dif.py:168`），损失为截断 L1：

$$
\mathcal L_{\text{sdf}}=5\cdot\frac1N\sum_n\big|\operatorname{clip}(\hat d_n,-10,0.6)-\operatorname{clip}(d_n,-10,0.6)\big|,
\qquad \operatorname{clip}(a,l,u)=\min(u,\max(l,a)). \tag{M18}
$$

> 来源：`sdf_loss.py:20-23`。小于下界截成下界、大于上界截成上界、中间保留；上界 0.6 表示“表面外 0.6 以外不再区分”，把监督集中在表面附近，乘 5 是损失权重。SDF 只给特征场几何锚，**推理不用它做碰撞检测**（论文第 III-C 节：可微碰撞检测不好做，SDF 梯度也不保证能推出碰撞）。碰撞约束的唯一来源是 8.2 的碰撞头。

### 8.4 分阶段训练与“冻结什么”

论文描述三阶段：①视觉编码器+特征编码器+能量头，损失 = SDF+去噪；②加力封闭头与能量头**联合**训练（不能事后补）；③碰撞头在其余收敛后单独训练。

代码的实际机制与“冻结”有出入：`configs/dual_arm_params.yaml:70-74` 的 `Losses` 列表决定哪些损失参与，当前为 `sdf_loss`、`dual_projected_denoising_loss`、`classifier_loss`，**`collision_classifier_loss` 被注释掉**（推断这份配置对应阶段二）；`NetworkSpecs.pretrained_checkpoint.to_load`（`loader.py:152-167`）决定加载哪些权重（`all` 全载、`none` 不载、其他为子串匹配）；`trainer_script.py:99` 只建一个 Adam（Adaptive Moment Estimation，自适应矩估计）优化器覆盖全部参数；`trainer.py:143-150` 没有任何 `requires_grad=False` 或参数过滤。

**结论：代码里没有参数级冻结**。分阶段靠“换损失列表 + 只加载部分权重 + 换训练脚本”实现，优化器仍更新所有参与前向的参数（未参与损失的参数梯度为 0，等效冻结，但不是显式冻结）。仓库另有 `CollisionGraspTrainer`（`se3dif/trainer/collision_grasp_trainer.py`）训练独立的点云碰撞分类器（`self.model(pcds, grasps)`），它与 `ConvGraspDiffusionFields.collision_predictor` 是否同一模块：**未验证**。

## 9. 分类器引导

### 9.1 贝叶斯来源

把“力封闭”和“不碰撞”当作对 $H$ 的观测，独立地作用于同一先验：

$p(H\mid P,FC)\propto p(H\mid P)C^{FC}_\beta(H,P)$，且 $p(H\mid P,\neg Col)\propto p(H\mid P)(1-C^{Col}_\gamma(H,P))$。假设两个标签在给定 $H$ 时条件独立，联合起来是乘积：

$$
p(H\mid P,FC,\neg Col)\propto p(H\mid P)\,C^{FC}_\beta(H,P)\big(1-C^{Col}_\gamma(H,P)\big). \tag{M19}
$$

> 来源：论文第 III-B 节。$\propto$ 表示只差一个与 $H$ 无关的归一化因子，求梯度时为零。

### 9.2 引导项

对式 (M19) 取对数再求梯度，乘积变加法：

$$
\tilde s(H,P,\tau)=\underbrace{\nabla_H\log p_\tau(H\mid P)}_{\text{能量头得分}}
+\underbrace{\nabla_H\log C^{FC}_\beta}_{\text{力封闭}}
+\underbrace{\nabla_H\log(1-C^{Col}_\gamma)}_{\text{避碰}}. \tag{M20}
$$

> 来源：论文式 (8)（论文把碰撞项写成分段：$t<t_c$ 为 0，$t\ge t_c$ 启用）。这就是分类器引导：不改变采样器结构、只在采样时把分类器对数概率的梯度当外力叠加。$\log C$ 而非 $C$ 是为了让乘积变加法；$\log(1-C^{Col})$ 而非 $\log C^{Col}$ 是因为要“不碰撞”的概率。

### 9.3 代码加在哪

力封闭引导在主循环（`grasp_samplers.py:74-79`）：

```python
logits = torch.log(self.model.pred_label / (1 - self.model.pred_label + 1e-8))
classifier_grad = torch.autograd.grad(logits.sum(), phi0_in)[0]
d_phi = d_phi - (1 * phase ** 2) * classifier_grad
```

`pred_label` 是 Sigmoid 输出，故 `logits` 是对数几率 $\log\frac{C}{1-C}=\operatorname{logit}(C)$。注意 $\nabla\log C=\nabla\operatorname{logit}(C)+\nabla\log(1-C)$，所以代码用对数几率与式 (M20) 的 $\nabla\log C$ 相差一项 $\nabla\log(1-C)$；该项在 $C\to1$ 时趋于 $-\infty$，代码的写法数值更稳。这是论文未区分的实现细节。代入更新方向 $-\frac12c_{lr}d_\phi$：

$$
\Delta\xi=\underbrace{\tfrac12c_{lr}s}_{\text{基础得分}}
+\underbrace{\tfrac12c_{lr}phase^2\nabla\operatorname{logit}(C^{FC})}_{\text{力封闭引导}}
+\underbrace{0.5\sqrt{c_{lr}}\,\epsilon}_{\text{噪声}}. \tag{M21}
$$

引导项与基础项的比值是 $phase^2$，这就是“缩放系数”。

### 9.4 缩放系数 $phase^2$ 的作用

$phase=(T-t)/T+10^{-3}$ 从 $t=0$ 的 $1.001$ 衰减到 $t=T-1$ 的 $0.006$：

| 迭代 | `phase` | $phase^2$ | 引导/基础 |
|---|---|---|---|
| $t=0$ | 1.001 | 1.00 | 1.00 |
| $t=100$ | 0.501 | 0.251 | 0.25 |
| $t=199$ | 0.006 | $3.6\times10^{-5}$ | $3.6\times10^{-5}$ |

**力封闭引导先强后弱，到采样末尾基本关闭**：代码在噪声最大时给分类器最大的相对权重，在位姿已收敛时几乎不再施加稳定性约束。缩放系数有三个作用：控制引导与先验的相对强度（$phase^2=1$ 时等权）；随退火自动衰减，避免低噪声阶段把样本推离数据流形；与基础步长解耦——基础项按 $c_{lr}\propto\sigma_i^2$ 衰减，引导项再额外乘 $phase^2$，所以相对权重恰好是 $phase^2$。

> 不一致：仓内旧文档 `DAGDiff_扩散抓取原理与实现.md` 第 11.2 节写“早期引导弱、后期引导强”，与 `grasp_samplers.py:36,79` 的实际方向相反。以代码为准。

### 9.5 碰撞引导与标签语义

碰撞引导在独立精修段（`grasp_samplers.py:101-136`）：

```python
delta = torch.autograd.grad(e.sum(), phi0_in)[0]            # ∇E
collision_logits = torch.log(collision_pred/(1 - collision_pred + 1e-8))
collision_grad   = torch.autograd.grad(collision_logits.sum(), phi0_in)[0]
mask = (collision_pred.reshape(-1) < 1.0).float()
damping_energy    = 5e-3 * ((refine_step/100) ** 2)
damping_collision = 0.005 * (1 - ((refine_step/100) ** 2))
delta   = mask[:, None] * (damping_energy * delta - collision_grad * damping_collision)
shifted = phi0_in.clone() - delta
```

展开符号得 $\xi\leftarrow\xi-d_E\nabla E+d_C\nabla\operatorname{logit}(C^{Col})$，所以碰撞项是**对数几率上升**。它“远离碰撞”还是“靠近碰撞”取决于标签 1 的含义：单臂碰撞数据集定义 1=不碰撞、0=碰撞（`se3dif/datasets/dg16m_single_collision_dataset.py:76,91`：默认 `label=1`，检测到碰撞才置 0）。若碰撞头用这份数据训练，`collision_pred` 实际是“**不碰撞**概率”，上升它就等于远离碰撞，与论文意图一致；论文把 $C^{Col}$ 定义为碰撞概率并用 $\log(1-C^{Col})$，两者数学等价、变量语义相反。当前 `dual_arm_params.yaml:74` 把碰撞损失注释掉了，碰撞头到底用哪份数据训练：**未验证**；若用 `collision_classifier_loss.py:91` 的 `ground_truth['labels']`（DG16M 力封闭标签），标签口径不一致，符号会反。

两个调度：$d_E=5\times10^{-3}(k/100)^2$ 从 0 升到 $4.9\times10^{-3}$，$d_C=0.005(1-(k/100)^2)$ 从 $5\times10^{-3}$ 降到 $10^{-4}$——**先推碰撞、后归位到低能量**。`mask` 中 Sigmoid 输出严格小于 1，float32 下只有 logit 大于约 17 才饱和到 1.0，故 mask 在绝大多数样本上恒为 1，只在分类器极度自信时整步清零；这与“只对碰撞样本生效”的直觉不同，效果**未验证**。

### 9.6 引导的失败情况

分类器饱和（$\nabla\operatorname{logit}\to0$）导致引导消失；分类器在 $\tau\approx0$ 训练却在高噪声处使用，梯度是分布外外推；引导过强会把样本推到分类器高分但先验低密度区（对抗样本）；标签语义反了则方向相反。

## 10. 代码对应

### 10.1 关键函数

| 函数/类 | 文件:行 | 职责 |
|---|---|---|
| `SO3_R3.log_map` / `exp_map` | `se3dif/utils/geometry_utils.py:22-29` | $(R,t)\leftrightarrow[t,\omega]$ |
| `marginal_prob_std` | `se3dif/losses/denoising_loss.py:18-19` | 式 (M4) |
| `DualProjectedSE3DenoisingLoss.loss_fn` | `denoising_loss.py:21-57` | 加噪+autograd+L1 |
| `GraspDiffusionFields.forward` | `se3dif/models/grasp_dif.py:83-93` | 查询点→特征→能量 |
| `part_forward` / `collision_forward` | `grasp_dif.py:170-199` | 一对能量与 FC；单臂碰撞 |
| `compute_sdf` | `grasp_dif.py:162-168` | 第 0 通道 ×8 |
| `DualGrasp_AnnealedLD._step` / `sample` | `se3dif/samplers/grasp_samplers.py:32-141` / `180-224` | 退火朗之万+引导；三阶段 |
| `load_dual_arm_pointcloud_grasp_diffusion_occupancy_encoder` | `se3dif/models/loader.py:40-169` | 组装编码器与三个头 |
| `get_losses` / `train` | `se3dif/losses/main.py:7-27` / `trainer.py:51-199` | 按 yaml 挂损失；单优化器无冻结 |

### 10.2 张量形状（$B=8,G=64$）

| 量 | 形状 | 说明 |
|---|---|---|
| `x_ene_pos` | $8\times64\times2\times4\times4$ | 每物体 64 对 |
| `xw` / `perturbed_x` | $512\times12$ | $B\cdot G$ |
| `perturbed_H` | $1024\times4\times4$ | $2BG$ |
| `p` | $1024\times30\times3$ | 每位姿 30 点 |
| `psi` / `psi_flatten` | $512\times60\times7$ / $512\times420$ | 能量路径，$60\times7$ |
| `energy` / `grad_energy` | $512\times1$ / $512\times12$ | 每对一个标量 |
| `pred_label` / `collision_pred` | $512\times1$ / $1024\times1$ | FC 成对、碰撞逐臂 |
| `visual_context` | $8\times1000\times3$ | 点云 |

> 来源：`denoising_loss.py:24-48`、`grasp_dif.py:181-207`、`loader.py:89`（`in_dim=30*7`，解码器输入 $2\cdot in\_dim=420$）。

### 10.3 组件接口总表

| 组件 | 输入 | 输出 | 单位/坐标系 | 作用 | 失败情况 |
|---|---|---|---|---|---|
| VN-PointNet+三平面+UNet | 点云 $8\times1000\times3$ | 三张 $32\times32$ 特征图 | 物体系 | 可查询的稠密特征场 | 点云缺失/多物体时特征串味 |
| LocalDecoder | 任意 3D 点 | 132 维特征 | 物体系 | 双线性插值取特征 | 超出特征图范围时边界失真 |
| `map_projected_points` | $H,P_q$ | $P_H=HP_q$ | 物体系 | 把位姿变成“查哪些点” | 位姿非法时查询点乱飞 |
| `TimeLatentFeatureEncoder` | $P_H,\tau$,场景特征 | $60\times7$（含 SDF） | 物体系 | 融合几何、时间、场景 | $\tau$ 分布外时输出漂移 |
| 能量头 | $512\times420$ | $512\times1$ | 无量纲 | 生成动力学、排序 | 无物理量纲，不能判可行 |
| 力封闭头 | $512\times420$ | $512\times1$ | $[0,1]$ | 稳定性引导 | 饱和后梯度消失 |
| 碰撞头 | $1024\times210$ | $1024\times1$ | $[0,1]$ | 避碰引导 | 单臂视野，看不到另一臂 |
| SDF 头 | 任意 3D 点 | 标量（×8） | 归一化长度 | 几何辅助监督 | 截断外无监督 |
| 采样器 | 初始位姿、特征、模型 | 位姿序列 | 物体系 | 反向扩散 | 步数/步长/噪声不匹配 |

## 11. 失败模式与边界

| 情况 | 现象 | 根因 | 依据 |
|---|---|---|---|
| 单视角/不完整点云 | 抓取穿模或悬空 | 训练数据是完整网格采样 | 论文把部分观测列为 future work |
| 多物体点云 | 抓取落到错误物体 | 模型假设“一张点云=一个物体” | 数据集每条样本一个 mesh |
| 归一化不一致 | 平移整体偏移 | 去均值/单位球/×8/旋转四步漏做 | `generate_dual_6d_grasp_poses.py:63-96` |
| 旋转角接近 $\pi$ | 位姿跳变、梯度异常 | Log 在 $\theta=\pi$ 奇异 | 式 (M1) |
| 长度与弧度混用 | 引导偏向某一维 | 单一 $\sigma$ 同时作用于米和弧度 | 第 1.2 节 |
| 训练/采样 $\sigma_{\max}$ 不一致 | 得分尺度与步长错配 | 0.25 vs 0.5 | `denoising_loss.py:18` vs `grasp_samplers.py:29` |
| 注入噪声偏小 | 多样性下降 | `noise_std=0.5`，有效温度 $1/4$ | `grasp_samplers.py:34,86` |
| 分类器饱和 | 引导无效 | $\nabla\operatorname{logit}\to0$ | 第 9.6 节 |
| 分类器分布外 | 引导方向错误 | 在 $\tau\approx0$ 训练、高噪声处用 | 第 9.6 节 |
| 碰撞标签语义反了 | 越修越撞 | 1 表示碰撞还是不碰撞 | 第 9.5 节，未验证 |
| 能量数值无意义 | 无法判可行性 | 只校准了梯度，没校准零点 | 第 8.1 节 |
| 确定性模式 | 只落到一个峰 | `noise_off=True` 后是梯度上升 | `grasp_samplers.py:44-45` |

**静默失败**：能量头不报错、不返回 NaN，只输出一个无法解释的标量。若下游直接用能量阈值筛抓取，会把“训练分布内”当成“物理可行”。必须用碰撞检测、力封闭判据、逆运动学可达性兜底。

## 12. 参数表

| 参数 | 代码名/位置 | 当前值 | 单位/含义 | 备注 |
|---|---|---|---|---|
| 主采样步数 | `T`，`grasp_samplers.py:14` | 200 | 步 | 论文 250 |
| 拟合步数 | `T_fit`，同文件 | 25 | 步 | 论文“最后 50 步” |
| 碰撞精修步数 | 硬编码，同文件 208 行 | 100 | 步 | 论文未给数 |
| 步长基数 | `alpha`，同文件 40 行 | $10^{-3}$ | 无量纲 | 第 7.3 节 |
| 采样噪声幅度 | `noise_std`，同文件 34 行 | 0.5 | 无量纲 | 严格朗之万要求 1.0 |
| 时间下限 | `eps`，同文件 35 行 | $10^{-3}$ | 无量纲 | 决定 $\sigma_T$ |
| 训练 $\sigma_{\max}$ | `denoising_loss.py:18` | 0.25 | 无量纲 | $\sigma_1\approx0.5815$ |
| 采样 $\sigma_{\max}$ | `grasp_samplers.py:29` | 0.5 | 无量纲 | $\sigma_1\approx0.7355$ |
| 引导权重 | `grasp_samplers.py:79` | $1\cdot phase^2$ | 无量纲 | 第 9.4 节 |
| 能量/碰撞阻尼 | `grasp_samplers.py:126-127` | $5\times10^{-3}(k/100)^2$；$0.005(1-(k/100)^2)$ | 无量纲 | 精修段 |
| 去噪/分类器/SDF 损失权重 | `denoising_loss.py:53`、`classifier_loss.py:20`、`sdf_loss.py:22` | $1/10$、$1/5$、$5$ | — | 全局缩放 |
| 查询点/输入点/抓取数 | `n_points` 等 | 30 / 1000 / 64（推理 300） | 个 | — |
| 特征通道/维度/平面分辨率/UNet 深度 | `dual_arm_params.yaml:39,51-56` | 7 / 132 / 32 / 5 | — | 1 SDF+6 特征 |
| 学习率/批大小 | 同文件 19,26 行 | $10^{-4}$ / 8 | — | Adam |

> $\sigma_{\max}$ 训练 0.25、采样 0.5 是代码既有事实：同一 $\tau$ 下两者之比为 $\sqrt{(0.75/1.3863)/(0.75/2.7726)}=\sqrt2$，训练目标把 $z$ 除以偏小的 $\sigma$，学到的 $\nabla E$ 比采样器假设的尺度大 $\sqrt2$ 倍。是否有意设计：未验证；复现时建议先统一再比较。

## 13. 质量检查清单

- [x] 开篇给出范围、输入输出、不在范围、一句话结论（第 0 节）
- [x] 英文缩写首次出现给全称和中文（SE(3)、SO(3)、VE-SDE、DDPM、DSM、ELBO、KL、BCE、SDF、NCSN、Adam 等）
- [x] 符号表覆盖符号、代码变量、形状、单位、坐标系（1.1 节）
- [x] 每个组件给出输入/输出/单位/坐标系/作用/失败情况（3.5、8.2、9.6、10.3 节）
- [x] 公式前有定义、后有符号解释与来源（论文式号或 `文件:行号`）
- [x] 更新式从目标函数推出（M16、M19→M20）
- [x] `clip`、`logit`、$\propto$ 等运算给出定义（8.3、9.2、9.3 节）
- [x] 区分论文说法、代码实际、未验证内容（6.4、7.5、8.4、9.4、9.5、12 节）
- [x] 参数表与代码默认值一致（第 12 节）
- [x] 失败模式有现象、根因、依据（第 11 节）
- [x] 没有编造实验数字；引用的 60.14%/32.37% 标注为论文表 II、未复现

## 14. 来源

- 论文：Karim et al., *DAGDiff*, arXiv:2509.21145v2，`work/paper_en.txt`。
- 代码：`dag/`（`se3dif/losses/denoising_loss.py`、`models/grasp_dif.py`、`models/loader.py`、`samplers/grasp_samplers.py`、`utils/geometry_utils.py`、`trainer/trainer.py`、`trainer_script.py`、`configs/dual_arm_params.yaml`）。
- 外部标准结果：Ho et al. 2020（变分下界与噪声回归等价）、Vincent 2011（去噪得分匹配恒等式）、Song et al. 2020（VE-SDE 与退火朗之万）、Zhou et al. 2019（6D 旋转表示）。仅用于补推导，不是 DAGDiff 论文内容。
- 事实核对：`DAGDiff_扩散抓取原理与实现.md`（发现两处与代码相反的描述，已在 9.4、9.5 节标注）。
