# DAGDiff 数学原理推导

DAGDiff 把双臂抓取对 $H=(H_1,H_2)$ 压成 12 维向量 $\varphi$，在 $\mathbb R^{12}$ 上学一个标量能量 $E_\alpha$，推理时用退火朗之万从这个能量场里采样出抓取对。

链条是：$\varphi=\mathrm{Logmap}_2(H)\to\varphi_\tau=\varphi_0+\sigma_\tau z\to\nabla_\varphi E_\alpha\approx z/\sigma_\tau\to$ 逐步降噪 $\to H=\mathrm{Expmap}_2(\varphi)$。

---

## 1. 符号

- $H=(H_1,H_2)$：双臂抓取对，$H_i=[R_i,t_i;0,1]\in SE(3)$，物体系，$t_i$ 单位米（归一化后）。
- $\varphi$：12 维切向量，$\varphi=\mathrm{Logmap}_2(H)=[t_1;\omega_1;t_2;\omega_2]$；论文记 $v$，代码 `xw`/`phi0_in`。
- $\omega_i=\theta_i n_i$：旋转向量，$\theta_i\in[0,\pi)$，$n_i$ 为单位轴。
- $P$：输入点云 $B\times1000\times3$，物体系，乘 8（`dg16m_dataset.py:203-210`）。
- $\tau$：归一化噪声等级，1 最糊、0 干净；代码 `phase`，$\tau=1-t_{\rm loop}/T$（`grasp_samplers.py:36`）。
- $\sigma_\tau$：噪声标准差（`denoising_loss.py:18-19`）。
- $z\sim\mathcal N(0,I_{12})$：标准高斯，代码 `z`。
- $E_\alpha$：能量标量场，代码 `energy`；$s_\alpha=-\nabla_\varphi E_\alpha$，代码 `grad_energy`$=-s_\alpha$。
- $C^{\rm FC}_\beta$：力封闭概率，`pred_label`；$C^{\rm Col}_\gamma$：碰撞概率，`collision_pred`。
- $c_{\rm lr}$：朗之万步长，`c_lr`；$b$：噪声系数，`noise_std`$=0.5$。

$SE(3)$ 是 Special Euclidean Group（特殊欧氏群），$SO(3)$ 是 Special Orthogonal Group（特殊正交群）。

---

## 2. 位姿表示：$SE(3)\times SE(3)\to\mathbb R^{12}$

### 2.1 为什么不能直接对 $4\times4$ 矩阵加噪

$$
H=\begin{bmatrix}R&t\\0&1\end{bmatrix},\quad R\in SO(3),\ t\in\mathbb R^3 .
$$

$SO(3)$ 是流形不是向量空间：两个旋转矩阵相加一般不再正交，$\det$ 也不再为 1。扩散的核心动作就是加噪，所以必须先找一个对加法封闭的坐标。$4\times4$ 矩阵直接加高斯，出来的是非法位姿。

### 2.2 对数与指数映射

取轴角 $\omega=\theta u$，$[\omega]_\times$ 为反对称矩阵。指数映射即 Rodrigues 公式：

$$
\mathrm{Exp}(\omega)=I+\frac{\sin\theta}{\theta}[\omega]_\times+\frac{1-\cos\theta}{\theta^2}[\omega]_\times^2,\qquad
\mathrm{Log}(R)=\frac{\theta}{2\sin\theta}(R-R^\top),\quad
\theta=\arccos\frac{\operatorname{tr}R-1}{2}. \tag{1}
$$

它把 3 个数的旋转向量和 3×3 旋转矩阵互相换算（theseus `so3.py`；`geometry_utils.py:22-23`）。

单臂 6 维坐标是平移直拼旋转向量，$\varphi_i=[t_i;\omega_i]$，**平移在前、旋转在后**，代码 `cat((t,w))`（`geometry_utils.py:22-23`）。双臂只是两段并列：

$$
\varphi=\mathrm{Logmap}_2(H)=\mathrm{Logmap}(H_1)\oplus\mathrm{Logmap}(H_2)\in\mathbb R^{12},\qquad H=\mathrm{Expmap}_2(\varphi). \tag{2}
$$

模型不显式区分左右手，两臂在向量里是对称的。

### 2.3 逆映射一定给出合法旋转

任意 12 维向量经 $\mathrm{Expmap}_2$ 都是合法位姿，不需要再投影或归一化。两条矩阵指数性质就够了：

$$
\exp(A)^{-1}=\exp(-A)\ \Rightarrow\ R^\top R=\exp(-[\omega]_\times)\exp([\omega]_\times)=I,
$$

$$
\det\exp(A)=e^{\operatorname{tr}A},\quad \operatorname{tr}[\omega]_\times=0\ \Rightarrow\ \det R=1 .
$$

$\mathrm{Exp}$ 的值域自动落在 $SO(3)$ 内，噪声把 $\omega$ 推多大都不会产生非正交矩阵。这是选轴角而不用四元数的根本理由：四元数要归一化，而归一化会扭曲加进去的噪声；欧拉角有万向锁和角度环绕。

**实现上不是完整的 $SE(3)$ 指数映射。** 真正的 $H=\exp([\rho,\omega]_\times)$ 中平移是 $t=V(\omega)\rho$，$V$ 是左雅可比；代码直接用 $t=\varphi[:3]$，是收缩映射 $(t,\omega)\mapsto(\mathrm{Exp}(\omega),t)$（`geometry_utils.py:25-29`）。所以 $\varphi$ 不是全局坐标卡：$\theta=\pi$ 处 Log 不唯一，噪声把 $\|\omega\|$ 推过 $\pi$ 时 Exp 绕回，轨迹不连续。这是这套参数化的固有限制。

---

## 3. 前向加噪

### 3.1 定义

训练时抽一个 $\tau$，直接在切空间加噪（论文式 (2)；`denoising_loss.py:36-39`）：

$$
\varphi_\tau=\varphi_0+\sigma_\tau z,\qquad q(\varphi_\tau\mid\varphi_0)=\mathcal N(\varphi_0,\sigma_\tau^2I_{12}). \tag{3}
$$

它是“真值抓取对按噪声等级 $\tau$ 糊开后的一个样本”。加噪发生在坐标上，不在矩阵元素上。

### 3.2 噪声调度

$$
\sigma_\tau^2=\frac{\sigma^{2\tau}-1}{2\ln\sigma},\qquad \sigma=0.25\ (\text{训练}),\quad \sigma=0.5\ (\text{采样}). \tag{4}
$$

它是方差爆炸 SDE（Variance Exploding Stochastic Differential Equation）$\mathrm d\varphi=g(\tau)\mathrm dw$ 取 $g=\sigma^\tau$ 后的边际方差：由伊藤等距，$\int_0^\tau g^2\mathrm ds=(\sigma^{2\tau}-1)/(2\ln\sigma)$，开方即上式（`denoising_loss.py:18`；`grasp_samplers.py:29`）。$\tau\to0$ 时 $\sigma_\tau\approx\sqrt\tau$，$\tau=1$ 时分别为 $0.581$ 和 $0.736$。代码只用闭式结果，没有真的积分 SDE。

### 3.3 为什么能一步跳到任意 $\tau$

高斯在加法下可合并。设 $\varphi_s=\varphi_0+\sigma_s z_1$，再取独立 $z_2$ 使 $\varphi_\tau=\varphi_s+\sqrt{\sigma_\tau^2-\sigma_s^2}\,z_2$，则

$$
\varphi_\tau=\varphi_0+\sigma_s z_1+\sqrt{\sigma_\tau^2-\sigma_s^2}\,z_2=\varphi_0+\sigma_\tau z,
\qquad q(\varphi_\tau\mid\varphi_0)=\int q(\varphi_s\mid\varphi_0)q(\varphi_\tau\mid\varphi_s)\mathrm d\varphi_s . \tag{5}
$$

任意两段可合成一段，所以训练时每个样本只采一个 $\tau$ 直接算 $\varphi_\tau$ 是合法的，不必逐步走 $T$ 次。**这条只在向量空间成立**：群上 $\mathrm{Exp}(a)\mathrm{Exp}(b)\ne\mathrm{Exp}(a+b)$，差异由 BCH 公式给出，$\sigma$ 大时“坐标上一步到位”与“群上逐步加噪”不是同一件事。

边缘分布是高斯混合（对干净样本积分）：

$$
p_\tau(\varphi\mid P)=\int p_{\text{data}}(\varphi_0\mid P)\,\mathcal N(\varphi;\varphi_0,\sigma_\tau^2I)\,\mathrm d\varphi_0 . \tag{6}
$$

$\tau$ 越大核越宽、混合越光滑。注意它在 $\mathbb R^{12}$ 上是高斯混合，推到 $SE(3)$ 上就不是了——密度会被 $\mathrm{Expmap}_2$ 扭曲。

---

## 4. 网络预测什么

### 4.1 $\epsilon$、得分、速度的换算

设 $\varphi_\tau=\varphi_0+\sigma_\tau z$。真值得分有解析式：

$$
\nabla_{\varphi_\tau}\log q(\varphi_\tau\mid\varphi_0)=-\frac{\varphi_\tau-\varphi_0}{\sigma_\tau^2}=-\frac{z}{\sigma_\tau},
\qquad s_\alpha=-\frac{\hat\epsilon}{\sigma_\tau}. \tag{7}
$$

它算的是“从含噪点指回真值点”的方向：得分就是注入噪声的条件期望除以 $-\sigma_\tau$。

三种预测量是同一件事的三种写法：

$$
\hat\epsilon=-\sigma_\tau s_\alpha,\qquad s_\alpha=-\frac{\hat\epsilon}{\sigma_\tau},\qquad v_\tau=\dot\sigma_\tau\epsilon .
$$

Tweedie 估计 $\hat\varphi_0=\varphi_\tau+\sigma_\tau^2s_\alpha$，即“沿得分走 $\sigma_\tau^2$ 到后验均值”。代码只回归 $\hat\epsilon/\sigma_\tau$，等价于 $-s_\alpha$，不预测速度 $v$。

### 4.2 代码实际只输出标量能量

网络没有 12 维输出头：$F_\theta$ 每查询点输出 7 维（1 个 SDF + 6 个特征），能量头把一对抓取的 $60\times7$ 个特征压成标量（`grasp_dif.py:181-195`）。12 维向量场是**对输入求导**得到的（`denoising_loss.py:47-48`）：

$$
\frac{\partial E_\alpha}{\partial\varphi}=\nabla_\varphi E_\alpha=-s_\alpha . \tag{8}
$$

它算的是能量在切空间上的梯度；`perturbed_x` 标了 `requires_grad_(True)`，所以这个梯度是对坐标求的，不是对参数或真值。

为什么用能量而不是直接回归向量场：标量能给 300 个候选排序；贝叶斯引导取对数后是梯度相加，正好接得上；能量零点任意，网络不必学随 $\tau$ 变化的尺度。代价是没有物理量纲，只能用梯度。

---

## 5. 训练目标

### 5.1 从得分匹配到噪声回归

去噪得分匹配（Denoising Score Matching，DSM）想最小化预测得分与真实得分的差距，但真实得分不知道。Vincent 恒等式给出等价目标：

$$
J(\theta)=\mathbb E\big\|s_\theta(\varphi_\tau)+\tfrac{z}{\sigma_\tau}\big\|^2+C,
\qquad \nabla_{\varphi_\tau}\log q(\varphi_\tau\mid\varphi_0)=-\frac{z}{\sigma_\tau}. \tag{9}
$$

常数 $C$ 与 $\theta$ 无关，所以“匹配得分”和“猜噪声”是同一目标。回归 $s_\theta$ 时目标取 $-z/\sigma_\tau$，回归 $\nabla E=-s$ 时目标取 $+z/\sigma_\tau$。

### 5.2 与变分下界的关系

在 DDPM 的高斯反向假设下，ELBO 的第 $t$ 项是两个高斯的 KL：

$$
\mathrm{KL}\big(q(\varphi_{t-1}\mid\varphi_t,\varphi_0)\,\|\,p_\theta(\varphi_{t-1}\mid\varphi_t)\big)
=\frac{\beta_t^2}{2\tilde\beta_t\alpha_t(1-\bar\alpha_t)}\|\epsilon-\epsilon_\theta\|^2 . \tag{10}
$$

系数与 $\theta$ 无关，可以并入权重，所以最小化变分下界等价于最小化噪声预测误差。这就是“去噪损失”这个名字的来历。VE 连续版本把求和换成对 $\tau$ 的积分，结论不变；代码走的是 VE 分支。

### 5.3 代码的损失与论文式 (4) 的符号

$$
\mathcal L_{\rm diff}=\frac{1}{10}\Big\|\frac{\partial E}{\partial\varphi}-\frac{z}{\sigma_\tau}\Big\|_1 . \tag{11}
$$

它回归 $\nabla E$ 到 $+z/\sigma_\tau$，与式 (8) 的 $\nabla E=-s$ 一致（`denoising_loss.py:50-53`）。

> 不一致：论文式 (4) 写 $\|s_\alpha-\epsilon_\tau/\sigma_\tau\|_1$，代入论文式 (1) $s_\alpha=-\nabla E$ 得 $\|\nabla E+\epsilon/\sigma\|_1$，与代码差一个负号。以代码为准：$\nabla E$ 拟合 $+\epsilon/\sigma$，$s=-\nabla E$。读论文时把式 (4) 的 $s_\alpha$ 理解成 $+\nabla E$ 才自洽。

两点实现细节：

- **L2 换 L1**：L2 的最优解是条件均值，恰等于得分，无偏；L1 的最优解是条件中位数，后验对称时两者同解，真实数据权重不对称时中位数会偏。L1 更稳，峰附近有偏。
- **除以 10**：只改全局尺度，不改最优点，但改变它与分类器损失（各除 5）、SDF 损失（乘 5）的相对权重。

$\tau\sim U(10^{-5},1)$，每样本独立采一个，没有按 $\sigma_\tau^2$ 加权平衡各噪声级别。

---

## 6. 反向采样

### 6.1 朗之万更新

过阻尼朗之万方程 $\mathrm d\varphi=\frac12\nabla\log p\,\mathrm dt+\mathrm dw$ 的平稳分布是 $p$：把它代入 Fokker–Planck，漂移与扩散对概率流的贡献恰好抵消。这是“带噪声的梯度上升能采样整个分布”的依据。取步长 $\Delta t=c_k$ 的 Euler–Maruyama 离散：

$$
\varphi^{(k+1)}=\varphi^{(k)}+\frac{c_k}{2}s_\alpha(\varphi^{(k)},\tau_k)+\sqrt{c_k}\,z_k,
\qquad c_k=\alpha\frac{\sigma_{\tau_k}^2}{\sigma_T^2}. \tag{12}
$$

它算的是“沿得分上升半步、再按步长开方注入噪声”（`grasp_samplers.py:40-43`）。$c_k\propto\sigma_\tau^2$ 让不同噪声等级的信噪比近似不变。

代码把分类器项并进漂移（`grasp_samplers.py:88-97`）：

$$
\Delta\varphi=-\frac{c_k}{2}\Big(\frac{\partial E}{\partial\varphi}-\tau^2\nabla_\varphi\log\frac{C^{\rm FC}}{1-C^{\rm FC}}\Big)+b\sqrt{c_k}\,z_k,\qquad b=0.5. \tag{13}
$$

它是能量下降、力封闭 logit 上升与噪声三者之和；逐臂切 6 维后各自 $\mathrm{Expmap}$ 回位姿。

> 不一致：论文式 (3) 在 $H_t$ 上左乘 $\mathrm{Expmap}$（群上收缩），代码在坐标 $\varphi$ 上直接相加；小步长下差 $O(\Delta\varphi^2)$，以代码为准。

### 6.2 步长与噪声

$\alpha=10^{-3}$、$\sigma_T^2=9.99\times10^{-4}$，两者几乎相等，所以 $c_k\approx\sigma_{\tau_k}^2$、$\sqrt{c_k}\approx\sigma_{\tau_k}$：步长与噪声等级同步下降。

代入 $T=200$：

| 迭代 | `phase` | $\sigma$ | $c_{lr}$ | $\sqrt{c_{lr}}$ |
|---|---|---|---|---|
| 0 | 1.001 | 0.736 | 0.542 | 0.736 |
| 100 | 0.501 | 0.601 | 0.361 | 0.601 |
| 199 | 0.006 | 0.077 | 0.006 | 0.077 |

（按式 (4) 估算，未实测。）

噪声有三个作用：维持稳态是 $p$ 而不是某个峰，多峰分布才能跨模式；补偿前向抹掉的信息，让“当前噪声级”与“当前分布”匹配；修正 Euler 离散的 $\mathcal O(\eta^2)$ 偏差。

**代码偏差**：`noise_std=0.5`，实际噪声是 $0.5\sqrt{c_k}$，严格朗之万要求 $\sqrt{c_k}$。对 $\mathrm d\varphi=a\nabla\log p\,\mathrm dt+b\,\mathrm dw$，平稳分布是 $p^{2a/b^2}$，代入 $a=c_k/2$、$b^2=c_k/4$ 得 $p^4$。主循环有效温度只有目标的 $1/4$，更偏峰、多样性更低。是否有意未验证。

### 6.3 三段时间表

| 段 | 步数 | 更新内容 | 噪声 |
|---|---|---|---|
| 主循环 | 200 | 式 (13) | 有 |
| 拟合 | 25 | 只留 $-\frac{c}{2}\nabla E$，$c$ 固定 0.003 | 无 |
| 精修 | 100 | 能量与碰撞按二次调度混合 | 无 |

> 不一致：论文写 $T=250$、最后 50 步精修；代码是 200+25+100。

---

## 7. 能量、三个头与分阶段训练

能量头定义 $E_\alpha:SE(3)\times SE(3)\times\mathbb R^{n\times3}\times\mathbb R\to\mathbb R$：训练用它的梯度监督，推理作生成动力学，还能给候选排序。

三个头分工：能量头输出 1 个标量，是去噪漂移的来源；力封闭头输出 1 个 sigmoid，与能量头共享 $F_\theta$ 特征联合训练，推理时给稳定性梯度；碰撞头也输出 sigmoid，按单臂计算，生成收敛后单独训练、只在精修阶段给梯度（`grasp_dif.py:170-199`；`loader.py:108-140`）。$F_\theta$ 第 0 通道是 SDF，`compute_sdf` 再乘 8，只做几何监督。

论文的协议是：先训编码器 + $F_\theta$ + 能量头（SDF + 去噪），再加力封闭头联合训练，最后单独训碰撞头。力封闭头不能事后补：论文 Table II 的 `Post-hoc FC Head` 冻结编码器与能量头、只训 FC 头，FCE 从 $60.14\%$ 掉到 $32.37\%$。

**代码里没有真正的冻结。** 没有 `requires_grad=False`，也没有分阶段优化器切换；阶段只由 `Losses` 列表（`configs/dual_arm_params.yaml:70-74`）和 `to_load`（`:68`）近似，靠换损失、换加载权重、换脚本实现。当前配置只开 SDF、去噪、FC，碰撞损失被注释；碰撞头另有 `collision_grasp_trainer.py`，不在同一前向图。论文说的“冻结编码器”消融在本工作区没有脚本，未验证。

---

## 8. 分类器引导

### 8.1 从贝叶斯到引导项

设 $C^{\rm FC}=p({\rm FC}=1\mid H,P)$、$C^{\rm Col}=p({\rm Col}=1\mid H,P)$，两条件在给定 $H,P$ 时独立。把“稳定且不碰撞”当作观测：

$$
p(H\mid P,{\rm FC},\neg{\rm Col})=\frac{p(H\mid P)\,C^{\rm FC}(1-C^{\rm Col})}{p({\rm FC},\neg{\rm Col}\mid P)}
\propto p(H\mid P)\,C^{\rm FC}(1-C^{\rm Col}). \tag{14}
$$

分母与 $H$ 无关，采样时不用算。两边取对数再对 $H$ 求梯度：

$$
\nabla_H\log p(H\mid P,{\rm FC},\neg{\rm Col})=
\underbrace{\nabla_H\log p(H\mid P)}_{s_\alpha}
+\underbrace{\nabla_H\log C^{\rm FC}}_{\text{力封闭}}
+\underbrace{\nabla_H\log(1-C^{\rm Col})}_{\text{避碰}} . \tag{15}
$$

它是“基础得分 + 两个分类器对数似然梯度”，即论文式 (8)。碰撞项用 $\log(1-C^{\rm Col})$，因为要的是不碰撞的概率。

### 8.2 代码怎么加，缩放系数怎么来的

每一步更新前把 FC 梯度并进 `d_phi`（`grasp_samplers.py:74-79`）：

```python
logits = torch.log(pred_label / (1 - pred_label + 1e-8))   # 力封闭 logit
classifier_grad = torch.autograd.grad(logits.sum(), phi0_in)[0]
d_phi = d_phi - (1 * phase ** 2) * classifier_grad          # d_phi 是 ∇E
```

它算的是“能量梯度减去力封闭 logit 梯度”，负号在下一步的 $-\frac{c}{2}d_\phi$ 里变成沿 logit 上升。

缩放系数有三层：

- **`phase ** 2`**：首步 $\tau\approx1$ 时为 1、末步趋 0，FC 引导早强晚弱；配合 $c_k\propto\sigma_\tau^2$，早期大步拉进稳定区，后期让能量精修。
- **logit 的 $1/(1-C)$**：$\nabla\log\frac{C}{1-C}=\frac{\nabla C}{C(1-C)}$，比式 (15) 的 $\nabla\log C=\frac{\nabla C}{C}$ 多一个 $1/(1-C)$，$C\to1$ 时步长被放大。
- **精修段**：碰撞权重 $0.005(1-(k/100)^2)$、能量权重 $5\times10^{-3}(k/100)^2$，前段几乎只推碰撞、后段几乎只降能量（`grasp_samplers.py:126-130`）。

碰撞引导的开关不是论文说的 $t\ge t_c$，而是主循环后的 100 步 `refine`（`grasp_samplers.py:101-136`）。

---

## 9. 更新条件

- 主循环 200 步，$\tau$ 从 $\approx1$ 降到 $\approx0$；`noise_off` 时噪声置零、$c_{\rm lr}$ 固定 0.003。
- FC 引导只在 `model.classifier` 非空时计算；碰撞头只在 `refine=True` 分支调用。
- `refine` 第一步能量权重为 0，只更新碰撞项。
- `mask = collision_pred < 1.0` 本意是关掉已判碰撞的夹爪，但 sigmoid 几乎恒小于 1，实际很少触发（`grasp_samplers.py:124`）。
- 不更新：SDF 不参与推理；当前配置不算碰撞损失；训练不裁剪梯度。
- 顺序：先用旧 $\varphi$ 前向、`autograd.grad` 取梯度，再算 $\Delta\varphi$ 并 Exp 回位姿；`refine` 的能量与碰撞是两次独立 autograd。

---

## 10. 关键点总结

### 10.1 公式清单

- 位姿：$\varphi=\mathrm{Logmap}_2(H)\in\mathbb R^{12}$，$H=\mathrm{Expmap}_2(\varphi)$，轴角 + Exp 自动合法。
- 前向：$q(\varphi_\tau\mid\varphi_0)=\mathcal N(\varphi_0,\sigma_\tau^2I)$，$\sigma_\tau^2=(\sigma^{2\tau}-1)/(2\ln\sigma)$，一步可跳。
- 换算：$s=-\epsilon/\sigma_\tau$，$\partial E/\partial\varphi=-s$。
- 训练：$\mathcal L_{\rm diff}=\frac1{10}\|\partial E/\partial\varphi-z/\sigma_\tau\|_1$。
- 采样：$\varphi\leftarrow\varphi+\frac c2(-\partial E+\tau^2\nabla\log{\rm logit}_{\rm FC})+b\sqrt c\,z$，$c\propto\sigma_\tau^2$。
- 引导：$\tilde s=s_\alpha+\nabla\log C^{\rm FC}+[\text{refine}]\nabla\log(1-C^{\rm Col})$。

### 10.2 容易写错的点

- **$\tau$ 方向**：`phase` 从 1 降到 0，与 DDPM 整数 $t$ 相反；写成“$t$ 越大越干净”会把加噪和去噪弄反。
- **式 (4) 符号**：论文式 (1) 与式 (4) 差一个负号，代码与 DSM 自洽。
- **引导权重**：`phase**2` 早强晚弱；碰撞精修先重碰撞、后重能量，与“先位置后碰撞”的直觉相反。
- **$\sigma$ 不一致**：训练 0.25、采样 0.5，同一 $\tau$ 下尺度差 $\sqrt2$，未验证是否有意。
- **$\theta=\pi$**：Log 不唯一，噪声跨过 $\pi$ 时 Exp 绕回，轨迹不连续。
- **$c_{lr}$ 不是学习率**：它是步长本身，噪声系数是 $\sqrt{c_{lr}}$。
