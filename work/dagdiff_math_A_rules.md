# DAGDiff 双臂抓取扩散：数学原理推导
## 1. 一句话开篇
DAGDiff 把双臂抓取对 $H=(H_1,H_2)$ 经 $\mathrm{Logmap}_2$ 压成 12 维 $\varphi$，在 $\mathbb R^{12}$ 上加高斯噪声、学标量能量 $E_\alpha$，再用退火朗之万把随机初始位姿采样成抓取对。去噪漂移是 $-\nabla_\varphi E_\alpha$，力封闭与碰撞分类器的对数似然梯度在采样时叠加。链条为 $\varphi\to\varphi_0+\sigma_\tau z\to\partial E/\partial\varphi\approx z/\sigma_\tau\to$ 逐步降噪 $\to\mathrm{Expmap}_2$ 回 $SE(3)\times SE(3)$。
## 2. 符号
- $H=(H_1,H_2)$：双臂抓取对，$H_i=[R_i,t_i;0,1]\in SE(3)$，物体系，$t_i$ 单位米；$SE(3)$ 是 Special Euclidean Group（特殊欧氏群，三维刚体变换群）。
- $\varphi$：12 维切向量，$\varphi=\mathrm{Logmap}_2(H)=[t_1;\omega_1;t_2;\omega_2]$；论文记 $v$，代码 `xw`/`phi0_in`。
- $\omega_i=\theta_i n_i$：旋转向量，$\theta_i\in[0,\pi)$，$n_i$ 为单位轴。
- $P$：输入点云 $B\times1000\times3$，物体系，训练时乘 8 再平移到原点（dg16m_dataset.py:203-210）。
- $\tau$：归一化噪声等级，1 最糊、0 干净；代码 `phase`，$\tau=1-t_{\rm loop}/T$（grasp_samplers.py:36）。
- $\sigma_\tau$：噪声标准差，`marginal_prob_std` 给出（denoising_loss.py:18-19）。
- $z$：标准高斯 $z\sim\mathcal N(0,I_{12})$，代码 `z`。
- $E_\alpha$：能量头标量场，代码 `energy`。
- $s_\alpha=-\nabla_\varphi E_\alpha$：得分函数，代码 `grad_energy`$=-s_\alpha$。
- $C^{\rm FC}_\beta$：力封闭（Force Closure，FC）概率，代码 `pred_label`。
- $C^{\rm Col}_\gamma$：碰撞概率，代码 `collision_pred`。
- $c_{\rm lr}$：朗之万步长，代码 `c_lr`。
- $b$：噪声系数，代码 `noise_std`$=0.5$。
- $P_q$：固定查询点模板 $30\times3$（configs/dual_arm_params.yaml:59）。
## 3. 单个单元的计算
### 3.1 一个抓取对怎么变成 12 维向量

逐臂取对数映射再拼接：

$$\varphi=\mathrm{Logmap}_2(H)=\mathrm{Logmap}(H_1)\oplus\mathrm{Logmap}(H_2),\qquad \mathrm{Logmap}(H_i)=[t_i;\omega_i]\in\mathbb R^6 ,$$

它把两个 $4\times4$ 位姿压成定长 12 维向量，平移在前、旋转向量在后（geometry_utils.py:22-23）。

旋转向量由 $\theta_i=\arccos((\operatorname{tr}R_i-1)/2)$、$\omega_i=\theta_i(R_i-R_i^\top)^\vee/(2\sin\theta_i)$ 给出，$(\cdot)^\vee$ 取反对称矩阵的三个独立分量；它算的是"绕哪根轴转多少度"。$\theta_i\to0$ 时 $\theta/\sin\theta$ 的极限为 1，代码用级数 $1+\theta^2/6$ 代替以避免 $0/0$，截断误差为 $O(\theta^4)$；$\theta_i\to\pi$ 用 theseus（可微非线性优化库）的 `near_pi` 分支恢复轴（theseus so3.py:288-317）。

旋转选轴角而非四元数或欧拉角：轴角恰好 3 个数、无单位范数约束，高斯噪声加在 $\mathbb R^3$ 上仍是 3 维向量；四元数要归一化且 $\pm q$ 二重覆盖，欧拉角有万向锁。

逆映射逐臂做指数映射：

$$R_i=\exp([\omega_i]_\times)=I+\frac{\sin\theta_i}{\theta_i}[\omega_i]_\times+\frac{1-\cos\theta_i}{\theta_i^2}[\omega_i]_\times^2,\qquad t_i=\varphi_i[:3],$$

即 Rodrigues 公式（theseus so3.py:196-233），把任意三维向量变回旋转矩阵。

合法性由 $(\exp A)^\top\exp A=\exp(A^\top)\exp(A)=\exp(-A)\exp(A)=I$ 与 $\det\exp A=e^{\operatorname{tr}A}=e^0=1$ 保证（$[\omega]_\times$ 无迹），所以任意 12 维向量经 $\mathrm{Expmap}_2$ 都是合法旋转，不需要再投影。实现是 $\mathbb R^3\times SO(3)$ 直积（$SO(3)$ 为 Special Orthogonal Group，三维旋转群），不是完整 $SE(3)$ 指数映射（完整版平移经左雅可比 $V(\omega)$ 耦合，geometry_utils.py:25-29 直接取 $t=\varphi[:3]$）；代价是 $\varphi$ 非全局坐标卡，$\theta=\pi$ 处 Log 不唯一，噪声把 $\|\omega\|$ 推过 $\pi$ 时 Exp 绕回、轨迹不连续。
### 3.2 一个时刻的加噪
训练时抽一个 $\tau$，直接在切空间加噪（论文式 (2)；denoising_loss.py:36-39）：

$$\varphi_\tau=\varphi_0+\sigma_\tau z,\quad z\sim\mathcal N(0,I_{12}),\qquad q(\varphi_\tau\mid\varphi_0)=\mathcal N(\varphi_0,\sigma_\tau^2I_{12}),$$

它算的是"真值抓取对按噪声等级 $\tau$ 糊开后的一个样本"及其条件分布；因为边缘分布是定义式，抽一个 $\tau$ 就能一步跳到该时刻，不必逐步加 $T$ 次。

$\sigma_\tau$ 由方差爆炸调度给出：

$$\sigma_\tau^2=\frac{\sigma^{2\tau}-1}{2\ln\sigma},\qquad \sigma=0.25\ (\text{训练}),\quad \sigma=0.5\ (\text{采样}),$$

它算的是噪声方差随等级增长的曲线：$\tau\to0$ 时 $\sigma_\tau^2/\tau\to1$，$\tau=1$ 时分别为 $0.581$ 和 $0.736$（denoising_loss.py:18；grasp_samplers.py:29）。

若要逐步复合，高斯卷积仍是高斯：DDPM（Denoising Diffusion Probabilistic Model，去噪扩散概率模型）分支 $\varphi_\tau=\sqrt{\bar\alpha_\tau}\varphi_0+\sqrt{1-\bar\alpha_\tau}\epsilon$，$\bar\alpha_\tau=\prod_{s\le\tau}(1-\beta_s)$（diffusion.py:19-21,30-36）；双臂训练走 VE（Variance Exploding，方差爆炸）分支，`forward_images` 只被接触点训练器调用（contact_point_diffusion_trainer.py:63）。方向别弄反：代码 `phase` 从 1 降到 0，$t_{\rm loop}=0$ 时最糊、$t_{\rm loop}=T-1$ 时干净（grasp_samplers.py:36,194）；论文整数 $t$ 越大越糊，除以 $T$ 后一致。
### 3.3 网络预测什么：$\epsilon$、$s$、$v$ 的换算
网络没有 12 维输出头：$F_\theta$ 每查询点输出 7 维（1 个 SDF（Signed Distance Function，符号距离函数）+ 6 个特征），能量头把一对抓取的 $60\times7$ 个特征压成标量 $E_\alpha$（grasp_dif.py:181-195；loader.py:92-106）。12 维向量场由对输入求导得到（denoising_loss.py:47-48）：

$$\frac{\partial E_\alpha}{\partial\varphi}=\nabla_\varphi E_\alpha=-s_\alpha ,$$

它算的是能量在切空间上的梯度，代码叫 `grad_energy`，与论文式 (1) 的得分差一个负号。

对高斯加噪，真值得分有解析式：

$$\nabla_{\varphi_\tau}\log q(\varphi_\tau\mid\varphi_0)=-\frac{\varphi_\tau-\varphi_0}{\sigma_\tau^2}=-\frac{z}{\sigma_\tau},$$

它算的是"从含噪点指回真值点"的方向。

三种预测量是同一件事的三种写法（$v$ 用 VP 的标准定义）：

$$\hat\epsilon=-\sigma_\tau s_\alpha,\qquad s_\alpha=-\frac{\hat\epsilon}{\sigma_\tau},\qquad v_\tau=\alpha_\tau\epsilon-\sigma_\tau\varphi_0,$$

它算的是同一预测量的三种等价参数化；其中 $\alpha_\tau$ 是 VP（Variance Preserving，方差保持）调度的信号系数，Tweedie 估计 $\hat\varphi_0=(\varphi_\tau-\sigma_\tau\hat\epsilon)/\alpha_\tau$，VE 下等于 $\varphi_\tau+\sigma_\tau^2s_\alpha$，消去 $\epsilon$、$\varphi_0$ 得 $v_\tau=-(\sigma_\tau/\alpha_\tau)(\varphi_\tau+s_\alpha)$（$\alpha_\tau^2+\sigma_\tau^2=1$）。代码只回归 $\hat\epsilon/\sigma_\tau$（等价于 $-s_\alpha$），不预测 $v$。
### 3.4 得分函数为什么指向高密度区
得分为对数密度梯度 $s(\varphi)=\nabla_\varphi\log p(\varphi)$。若 $p=\sum_iw_i\mathcal N(\varphi;\varphi_0^{(i)},\sigma^2I)$，则

$$s(\varphi)=\sum_i\bar w_i(\varphi)\frac{\varphi_0^{(i)}-\varphi}{\sigma^2},\qquad \bar w_i=\frac{w_i\mathcal N(\varphi;\varphi_0^{(i)},\sigma^2I)}{\sum_jw_j\mathcal N(\varphi;\varphi_0^{(j)},\sigma^2I)},$$

它算的是各真值方向的加权平均，权重是后验"该噪声点来自哪个真值"的概率，模长随离数据变远而增大。

取 $E=-\log p$（网络只能学到相差常数的版本），则 $-\nabla E=\nabla\log p=s$。$p$ 大处 $E$ 小，所以 $-\nabla E$ 指向密度上升最快的方向；对上面的高斯就是 $(\varphi_0-\varphi)/\sigma^2$，从含噪样本指向真值，这正是去噪。
## 4. 截断、约束、归一化
- 旋转角：$\theta\in[0,\pi)$，$\theta\to0$ 走级数、$\theta\to\pi$ 走 `near_pi`，否则 $\theta/\sin\theta$ 溢出（so3.py:205,212-217,288-317）。
- SDF：预测与真值都 `clip` 到 $[-10,0.6]$ 再算 L1 乘 5（sdf_loss.py:20-23）；抓取只关心表面附近 $0.6$（乘 8 后尺度）内的距离，远处只需符号正确。
- 损失量级：去噪 L1 除 10（denoising_loss.py:53），两个 BCE（Binary Cross Entropy，二元交叉熵）各除 5（classifier_loss.py:20；collision_classifier_loss.py:157），属工程配平。
- logit（对数几率）保护：`log(p/(1-p+1e-8))` 只截断分母（grasp_samplers.py:76,122），$p=1$ 时梯度仍有界，但 $1/(1-p)$ 的放大仍在。
- 梯度：`clip_grad=False`（trainer_script.py:116）；对 $\mathrm{Expmap}$ 求导保留二阶图（denoising_loss.py:47-48）。
## 5. 聚合、融合、求解
### 5.1 训练目标：从得分匹配到式 (4)

一个 batch 有 $B$ 个物体、每个 $64$ 个抓取对，共享物体 latent（隐编码）（grasp_dif.py:79-81）；损失对 $B\cdot64$ 个对取平均（trainer.py:109-118）。去噪得分匹配（DSM，Denoising Score Matching）让预测得分 $s_\theta$（即论文的 $s_\alpha$）逼近真值得分：

$$J_{\rm DSM}=\mathbb E\Big\|s_\theta+\frac{z}{\sigma_\tau}\Big\|_2^2=\mathbb E\Big\|\frac{\partial E}{\partial\varphi}-\frac{z}{\sigma_\tau}\Big\|_2^2,$$

它算的是预测得分与真值得分的均方误差，第二个等号代入 $s_\theta=-\partial E/\partial\varphi$ 与 3.3 的真值得分。代码把 L2 换成 L1 再除 10（denoising_loss.py:50-53）：

$$\mathcal L_{\rm diff}=\frac1{10}\Big\|\frac{\partial E}{\partial\varphi}-\frac{z}{\sigma_\tau}\Big\|_1 .$$

它算的是训练用的去噪损失；论文式 (4) 写 $\|s_\alpha-\epsilon_\tau/\sigma_\tau\|_1$，按式 (1) 真值得分应为 $-\epsilon_\tau/\sigma_\tau$，所以式 (4) 与式 (1) 差一个符号，代码与 DSM 自洽，哪一处是笔误未验证。

与变分下界的关系：在 DDPM 的高斯反向假设下，第 $\tau$ 项 KL（Kullback–Leibler divergence，KL 散度）是加权的均方误差

$$\mathrm{KL}\big(q(\varphi_{\tau-1}\mid\varphi_\tau,\varphi_0)\|p_\theta(\varphi_{\tau-1}\mid\varphi_\tau)\big)=\frac{\beta_\tau}{2\alpha_\tau(1-\bar\alpha_\tau)}\|\epsilon-\hat\epsilon\|^2+\text{const},$$

它算的是"真实反向一步"与"网络反向一步"两个高斯的差距；代码去掉权重、L2 换 L1、再除 10，所以式 (4) 是重加权后的去噪目标，不是精确的 ELBO（Evidence Lower Bound，证据下界）。

分类器损失是二元交叉熵 $\mathrm{BCE}(p,y)=-[y\log p+(1-y)\log(1-p)]$，$\mathcal L_{\rm fc}$、$\mathcal L_{\rm col}$ 分别监督力封闭与碰撞标签，总损失 $\mathcal L=\mathcal L_{\rm diff}+\mathcal L_{\rm fc}+\mathcal L_{\rm col}$（论文式 (5)(6)(7)）。
### 5.2 反向采样：离散更新与噪声
退火朗之万一步为

$$\varphi^{(k+1)}=\varphi^{(k)}+\frac{c_k}{2}s_\alpha(\varphi^{(k)},\tau_k)+\sqrt{c_k}z_k,\qquad c_k=\alpha\frac{\sigma_{\tau_k}^2}{\sigma_T^2},$$

它算的是"沿得分上升半步、再按步长开方注入噪声"；$c_k\propto\sigma_\tau^2$ 让不同噪声等级的信噪比近似不变（grasp_samplers.py:40-43）。代码把分类器项并进漂移（grasp_samplers.py:88-97）：

$$\Delta\varphi=-\frac{c_k}{2}\Big(\frac{\partial E}{\partial\varphi}-\tau^2\nabla_\varphi\log\frac{C^{\rm FC}}{1-C^{\rm FC}}\Big)+b\sqrt{c_k}z_k,\qquad b=0.5,$$

它算的是能量下降、力封闭 logit 上升与噪声三者之和；逐臂切 6 维后各自 $\mathrm{Expmap}$ 回位姿。论文式 (3) 的漂移为 $\eta_\tau^2/2\,s_\alpha$、噪声为 $\eta_\tau\epsilon$；令 $c_k=\eta_\tau^2$ 漂移一致，代码噪声多一个 $b=0.5$。论文以 $H_\tau$ 为基点做复合，代码在坐标 $\varphi$ 上相加再 Exp（grasp_samplers.py:91-96），两者是同一流形上的不同收缩。

$b$ 决定稳态温度。对 $d\varphi=-\frac c2\nabla E\,dt+b\sqrt c\,dW$，Fokker–Planck 方程

$$\partial_tp=-\nabla\!\cdot\!\Big(p\big(-\frac c2\nabla E\big)\Big)+\frac{b^2c}{2}\Delta p=0\Longrightarrow\nabla\!\cdot\!(p\nabla E)+b^2\Delta p=0\Longrightarrow p\propto e^{-E/b^2},$$

它算的是长期稳态分布；$b=1$ 时 $p\propto e^{-E}$，代码 $b=0.5$ 时 $p^4$，温度 $1/4$，分布更尖。

噪声的作用是维持稳态为 $p$ 而非只落到 $\min E$、在多峰抓取分布里跨模式、并配合退火步长早期探索后期收敛；去掉噪声退化成确定性下降，`T_fit` 25 步与 `refine` 100 步正是这样做的（grasp_samplers.py:44-45,83-86）。
### 5.3 能量与三个输出头、分阶段训练
能量头定义 $E_\alpha:SE(3)\times SE(3)\times\mathbb R^{n\times3}\times\mathbb R\to\mathbb R$，训练用其梯度监督，推理作生成动力学；能量越低越"贴在物体上"，还能给候选排序（论文 Sec III-A）。

三个头分工：能量头输出 1 个标量，是去噪漂移来源；力封闭头输出 1 个 sigmoid，与能量头共享 $F_\theta$ 特征联合训练，推理时给稳定性梯度；碰撞头也输出 1 个 sigmoid，按单臂计算，生成收敛后单独训练、只在精修阶段给梯度（grasp_dif.py:170-199；loader.py:108-140）。$F_\theta$ 第 0 通道是 SDF，`compute_sdf` 再乘 8（grasp_dif.py:162-168），既受几何损失监督，也作为特征通道进入能量头；论文明确推理时不用 SDF 数值做碰撞精修。

论文的协议是：先训编码器 + $F_\theta$ + 能量头（SDF + 去噪，不冻结），再加力封闭头与能量头联合训练，最后等三者收敛后单独训碰撞头（其余部分不再更新）。力封闭头不能事后补：论文 Table II 的 `Post-hoc FC Head` 冻结编码器与能量头、只训 FC 头，FCE（Force Closure Evaluation，力封闭评估）从 $60.14\%$ 掉到 $32.37\%$。

代码里没有 `requires_grad=False`，也没有分阶段优化器切换；阶段只由 `configs/dual_arm_params.yaml:70-74` 的 `Losses` 和 `:68` 的 `to_load` 近似。当前配置只开 SDF、去噪、FC，碰撞损失被注释；另有 `collision_grasp_trainer.py` 训练独立碰撞分类器（未接入入口脚本，未验证）。论文"冻结编码器"的消融在本工作区没有对应脚本，未验证。
### 5.4 分类器引导：从贝叶斯到式 (8)
设 $C^{\rm FC}=p({\rm FC}=1\mid H,P)$、$C^{\rm Col}=p({\rm Col}=1\mid H,P)$，两条件在给定 $H,P$ 时独立：

$$p(H\mid P,{\rm FC},\neg{\rm Col})=\frac{p(H\mid P)C^{\rm FC}(1-C^{\rm Col})}{p({\rm FC},\neg{\rm Col}\mid P)}\propto p(H\mid P)C^{\rm FC}(1-C^{\rm Col}),$$

它算的是把"稳定且不碰撞"作为观测后的位姿后验；分母与 $H$ 无关，采样时不用算。两边取对数再对 $H$ 求梯度：

$$\nabla_H\log p(H\mid P,{\rm FC},\neg{\rm Col})=\underbrace{\nabla_H\log p(H\mid P)}_{s_\alpha}+\underbrace{\nabla_H\log C^{\rm FC}}_{\text{力封闭}}+\underbrace{\nabla_H\log(1-C^{\rm Col})}_{\text{避碰}},$$

它算的是"基础得分 + 两个分类器对数似然梯度"，即论文式 (8)；碰撞项用 $\log(1-C^{\rm Col})$，因为要的是不碰撞的概率。

代码在每一步更新前把 FC 梯度并进 `d_phi`（grasp_samplers.py:74-79）：

```python
logits = torch.log(pred_label / (1 - pred_label + 1e-8))   # 力封闭 logit
classifier_grad = torch.autograd.grad(logits.sum(), phi0_in)[0]
d_phi = d_phi - (1 * phase ** 2) * classifier_grad          # d_phi 是 ∇E
```

它算的是"能量梯度减去力封闭 logit 梯度"，负号在下一步的 $-\frac c2d_\phi$ 里变成沿 logit 上升。

缩放系数有三层。`phase ** 2` 在首步 $\tau\approx1$ 时为 1、末步趋 0，FC 引导早强晚弱，与 $c_k\propto\sigma_\tau^2$ 一起让早期大步拉进稳定区、后期让能量精修。logit 梯度 $\nabla\log\frac{C}{1-C}=\frac{\nabla C}{C(1-C)}$ 比式 (8) 的 $\nabla\log C=\frac{\nabla C}{C}$ 多 $1/(1-C)$ 倍，$C\to1$ 时步长被放大。碰撞项只在 `refine` 分支出现，权重 $0.005(1-(k/100)^2)$，能量权重 $5\times10^{-3}(k/100)^2$，所以精修前段几乎只推碰撞、后段几乎只降能量（grasp_samplers.py:126-130）。碰撞引导的开关在代码里不是 $t\ge t_c$，而是主循环后的 100 步 `refine`（generate_dual_6d_grasp_poses.py:59,208-209）；论文写 $T=250$、最后 50 步精修（论文 Sec IV），与代码的 $200+25+100$ 不一致，以代码为准。
## 6. 更新条件
- 主循环 $T=200$ 步，$\tau$ 从 $\approx1$ 降到 $\approx0$；`noise_off` 时噪声置零、$c_{\rm lr}$ 固定 $0.003$（grasp_samplers.py:44-45,83-86）。
- FC 梯度在 `model.classifier` 非空时计算（grasp_samplers.py:74），但下一行无条件使用，所以该头实际上必须存在，空值会报错而不是跳过；碰撞头只在 `refine=True` 分支调用（grasp_samplers.py:101,118）。
- `refine` 第一步能量权重为 0，只更新碰撞项；$k$ 增大时能量权重升、碰撞权重降（grasp_samplers.py:126-130）。
- `mask = collision_pred < 1.0` 本意是关掉已判碰撞的夹爪，但 sigmoid 几乎恒小于 1，实际很少触发（grasp_samplers.py:124）。
- 不更新：SDF 数值不用于碰撞精修，但其通道仍是特征的一部分；当前配置不算碰撞损失（configs/dual_arm_params.yaml:70-74）；训练不裁剪梯度（trainer_script.py:116）。
- 顺序：先用旧 $\varphi$ 前向、`autograd.grad` 取梯度，再算 $\Delta\varphi$ 并 Exp 回位姿（grasp_samplers.py:59-97）；`refine` 的能量与碰撞是两次独立 autograd（grasp_samplers.py:108-123）。
## 7. 关键点总结
### 7.1 公式清单

- 位姿表示：$\varphi=\mathrm{Logmap}_2(H)\in\mathbb R^{12}$，$H=\mathrm{Expmap}_2(\varphi)$，旋转用轴角、Exp 自动合法。
- 前向：$q(\varphi_\tau\mid\varphi_0)=\mathcal N(\varphi_0,\sigma_\tau^2I)$，$\sigma_\tau^2=(\sigma^{2\tau}-1)/(2\ln\sigma)$，一步可跳。
- 换算：$s=-\epsilon/\sigma_\tau$，$\hat\epsilon=-\sigma_\tau s$，$\partial E/\partial\varphi=-s$。
- 训练：$\mathcal L_{\rm diff}=\frac1{10}\|\partial E/\partial\varphi-z/\sigma_\tau\|_1$，$\mathcal L=\mathcal L_{\rm diff}+\mathcal L_{\rm fc}+\mathcal L_{\rm col}$。
- 采样：$\varphi\leftarrow\varphi+\frac c2(-\partial E+\tau^2\nabla\log{\rm logit}_{\rm FC})+b\sqrt c\,z$，$c\propto\sigma_\tau^2$。
- 引导：$\tilde s=s_\alpha+\nabla\log C^{\rm FC}+[\text{refine}]\nabla\log(1-C^{\rm Col})$。
### 7.2 容易写错的点
- $\tau$ 方向：`phase` 从 1 降到 0，与 DDPM 整数 $t$ 相反；写成"$t$ 越大越干净"会把加噪和去噪弄反。
- 式 (4) 符号：论文式 (1) 与式 (4) 差一个负号；代码用 $\partial E/\partial\varphi$ 对 $+z/\sigma_\tau$ 回归，等价于对 $-\epsilon/\sigma_\tau$ 回归 $s_\alpha$。
- 引导权重：`phase**2` 早强晚弱；碰撞精修先重碰撞、后重能量，与"先位置后碰撞"的直觉相反。
- 训练/采样 $\sigma$ 不一致：训练 $0.25$、采样 $0.5$（denoising_loss.py:18；grasp_samplers.py:29），未验证是否有意。
- $\theta=\pi$：Log 不唯一，噪声跨过 $\pi$ 时 Exp 绕回、轨迹不连续，这是 $\varphi$ 坐标卡的固有限制。
### 7.3 代码对应
- 入口：`trainer_script.py` 组数据、损失、优化器；`grasp_samplers.py` 是推理主循环。
- 形状：`visual_context` $B\times1000\times3$；`x_ene_pos` $B\times64\times2\times4\times4$；展平位姿 $B\cdot128\times4\times4$、$\varphi$ $B\cdot64\times12$；查询点 $30\times3$；每对特征 $60\times7=420$；能量/FC 输出 $B\cdot64\times1$，碰撞按夹爪 $2N\times1$。
- 关键函数：`SO3_R3.log_map/exp_map`（geometry_utils.py:22-29）、`DualProjectedSE3DenoisingLoss.loss_fn`（denoising_loss.py:21-57）、`part_forward/collision_forward`（grasp_dif.py:170-199）、头组装（loader.py:92-149）、`DualGrasp_AnnealedLD._step`（grasp_samplers.py:32-141）。
