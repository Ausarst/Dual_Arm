# DAGDiff：引导双臂抓取扩散生成稳定且无碰撞的抓取

**Md Faizal Karim¹†**、**Vignesh Vembar¹†**、**Keshab Patra¹**、**Gaurav Singh²**、**K Madhava Krishna¹**

¹ 印度海得拉巴国际信息技术学院（IIIT Hyderabad）机器人研究中心　² 布朗大学（Brown University）
† 同等贡献（Equal Contribution）

> arXiv:2509.21145v2 [cs.RO]，2025 年 9 月 29 日
> 项目主页：https://dag-diff.github.io/dagdiff/

---

## 摘要

可靠的双臂抓取是操作大型、复杂物体的基础能力，但由于稳定性、碰撞与泛化性三方面要求，至今仍是一个极具挑战的问题。已有方法通常将该任务分解为两个独立的抓取提议，依赖区域先验或启发式规则；这既限制了泛化能力，也无法对稳定性给出有原理依据的保证。我们提出 **DAGDiff**——一个直接在 SE(3) × SE(3) 空间中去噪得到抓取对的端到端框架。我们的核心洞见是：相较于依赖显式的区域检测或物体先验，用分类器信号引导扩散过程可以更有效地施加稳定性与碰撞约束。为此，DAGDiff 集成了几何感知、稳定性感知与碰撞感知的引导项，将生成过程导向物理有效且满足力封闭的抓取。我们通过解析力封闭检验、碰撞分析以及大规模基于物理的仿真对 DAGDiff 进行了全面评估，结果表明其在上述指标上相较先前工作取得了一致提升。最后，我们证明该框架可以直接在未见物体的真实点云上生成双臂抓取，并在异构双臂平台上执行，使两个机械臂能够可靠地抓取并抬升物体。项目主页：dag-diff.github.io/dagdiff/

---

## I. 引言

操作显示器、箱子、椅子这类大型的“双臂相关”物体，不仅需要可行的抓取，还需要对力平衡以及两臂之间的稳定交互进行推理。设想拿起一台显示器的任务：人类会本能地把手放在显示器的两侧，而不是在随机位置抓取，以此来平衡力与力矩、确保稳定。然而对机器人来说，获得这种协调能力要复杂得多 [1]。培养这种双臂稳定性意识，是从单臂抓取迈向对真实物体进行协调的、物理鲁棒的操作的关键一步 [2]–[5]。

![图 1：DAGDiff 总体流程](figures/fig1.png)

**图 1**：我们提出 DAGDiff：双臂抓取扩散（Dual-Arm Grasp Diffusion），这是一个在 SE(3) × SE(3) 空间中的扩散框架，它以物体点云为输入，将含噪抓取对（红色系）去噪为稳定、无碰撞的双臂抓取（绿色系），整个过程由多头输出引导。这些预测的抓取进一步通过真实双臂执行进行验证，物体被成功抓取并抬升。（图中标注对应为：① 物体点云；② 初始化含噪抓取；③ 去噪后的抓取对；④ 移动到预抓取位姿；⑤ 抓取物体；⑥ 抬升物体。）

尽管抓取位姿生成在学术界已被广泛研究，但绝大多数工作仍集中于单臂场景。大多数方法 [6]–[11] 遵循一套通用范式：先构建由物理仿真器评估的真值抓取所组成的配对数据集，再在监督设置下训练编码器–解码器式模型。近来，扩散模型因其能够建模复杂的多模态分布，已成为机器人抓取领域强大的生成式框架 [12]–[16]。这使它们既能在整个物体上均匀采样，也能在限定部件上采样出多样且高质量的抓取位姿。

虽然这些方法提升了对复杂形状的鲁棒性与抓取质量，但它们是面向单臂抓取设计的，缺乏保证双臂稳定性的机制。此外，将这些方法扩展到双臂抓取并非易事：穷举式配对搜索代价高昂，而朴素的单臂扩展往往产生不稳定的解 [17]。更进一步，这些方法没有显式考虑碰撞，常常生成与物体表面相交的抓取——对于尺寸更大、几何更复杂的形状，这一问题愈发关键。一种可能的变通做法是提高点云或隐表示的分辨率以捕捉更精细的表面细节，但这会大幅增加计算量，且并不能保证抓取无碰撞。

在本工作中，我们提出 **DAGDiff：双臂抓取扩散（Dual-Arm Grasp Diffusion）**，一个端到端的双臂抓取生成框架，利用由分类器信号引导的扩散模型。我们的方法将 SE(3) 扩散扩展到双臂场景，以生成这样的抓取对：它同时在双臂力封闭意义下稳定，且相对于物体表面无碰撞。

我们将双臂抓取生成建模为在物体点云上生成两个抓取的任务：每个抓取落在合适的区域内，且二者联合稳定、物理有效（这里的“物理有效”指抓取无碰撞，并与物体形成稳定的表面接触）。关键挑战之一是**区域选择**：诸如选取最远区域 [12] 的启发式方法，在区域本身物理上不兼容时常常失败；而基于 VLM 的推理 [18] 在三维理解与物理理解方面仍然有限 [19]、[20]。这一困难还因另一事实而加剧：可抓取区域很少具有语义名称，因而没有可靠的预测依据。相比之下，我们的方法不依赖针对特定区域的训练，而是从引导信号中**隐式地**学习合适的抓取区域；我们观察到，它能够自然地发现用于稳定双臂抓取的恰当区域对（见补充视频）。具体而言，力封闭模块区分稳定与不稳定的抓取对，并提供把扩散过程偏置向稳定性的梯度；碰撞模块识别抓取与物体的相交，并将生成的抓取推离碰撞。二者共同引导扩散模型生成多样、稳定且物理有效的双臂抓取。

我们的评估证明了所提方法在双臂设置下生成稳定抓取的有效性。基于双臂力封闭判据 [17] 的解析评估确认，生成的抓取对满足基本稳定性要求；基于物理仿真的评估 [21] 则凸显了我们的方法在多样物体与抓取构型上的鲁棒性。最后，真实世界演示表明：我们的框架完全在合成数据上训练，却能有效迁移到真实点云，并在烹饪器具、水桶、无人机等此前未见过的物体上生成物理上可实现的双臂抓取，如图 1 所示。总结而言，我们的贡献如下：

1. 我们提出 DAGDiff，据我们所知，这是首个面向双臂抓取生成的框架，它将 SE(3) 扩散与引导信号相结合，从而能够在大尺寸、几何复杂的物体上合成同时满足力封闭稳定与无碰撞的抓取对。
2. 与依赖 VLM 或几何启发式进行区域识别的先前方法不同，我们的架构采用几何感知、稳定性感知与碰撞感知的多头输出，直接将扩散过程引导至双臂抓取空间中的有效区域（图 2）。
3. 我们通过解析指标与大规模仿真，展示了相较先前方法及适配基线的大幅提升（表 I）；并进一步在异构真实双臂平台上，使用真实点云与未见过的物体验证了可靠的零样本迁移（图 1）。

---

## II. 相关工作

### A. 双臂抓取与稳定性

双臂抓取要求两个平行夹爪抓取不仅各自稳定，还要联合满足诸如力封闭（force-closure）之类的稳定性判据，即接触力必须能够抵消作用在物体上的任意外部力旋量（wrench）[22]。基于网格（mesh）的方法，如 [17]、[23]，通过在物体网格上稠密采样单臂抓取，并用双臂力封闭测试评估所有抓取对来解决这一问题。虽然这在仿真中保证了稳定性，但对完整网格的依赖以及穷举式配对评估，使这些方法难以用于真实感知与实际部署。为降低这种组合复杂度，CGDF [12] 采用部件引导的扩散策略，在点云的两个最远区域生成抓取，进而构成双臂抓取对。进一步地，UniDiffGrasp [18] 通过引入 VLM 来识别用于双臂抓取的物体部件，扩展了这一思路。然而，这些方法仍把问题视为两个单臂提议的组合，并未显式地施加联合稳定性约束。相比之下，DualAfford [24] 通过协同可供性学习直接预测双臂抓取位姿，以一侧夹爪的抓取为条件生成另一侧夹爪的抓取。虽然这捕捉到了夹爪之间的依赖关系，但该方法依赖特定物体类别的训练以及繁琐的流程，限制了其泛化能力。为克服这些问题，我们提出一个端到端的扩散框架，在不依赖外部区域提议或物体中心式流程的前提下，隐式地学习稳定双臂抓取的分布。

### B. 用于抓取生成的扩散模型

扩散模型尤其适合刻画多模态分布，已成为替代以往经典方法与深度学习方法进行抓取合成的一类强有力方案 [7]–[9]、[11]、[22]、[25]。SE3Diff [13] 将扩散引入 SE(3) 空间以采样多样的单臂抓取，[26] 则将这一思想用于部分点云，并结合碰撞球进行精化。CGDF [12] 扩展了 SE(3) 中的扩散，并改进特征表示，用于复杂形状上的受限抓取。最近，[14] 将扩散与 Transformer 结合，把抓取生成扩展到大规模数据集，并取得很强的仿真到现实（sim-to-real）性能。在单臂场景之外，扩散也被探索用于灵巧手与多指手，近期工作 [15]、[16]、[27] 展示了其在高自由度夹爪设置下生成稳定且可泛化抓取的有效性。这些方法共同证明了扩散在简单抓取与高自由度抓取生成中的灵活性。然而，它们并不能自然地扩展到双臂场景——在双臂场景中，挑战不仅在于生成各自有效的抓取，还在于保证二者的联合稳定性。在本工作中，我们通过引入引导信号来应对这一挑战，将扩散过程导向既可行又满足双臂稳定性的抓取对。

---

## III. 方法

给定物体点云 P ∈ ℝ^(n×3)，我们的目标是在 P 上生成 M 对满足力封闭稳定且无碰撞的平行夹爪抓取位姿 Hᵢ = (Hᵢ,₁, Hᵢ,₂) ∈ SE(3) × SE(3)，i ∈ [1, M]。H 的可行性由两点共同决定：(i) 每个抓取是否与物体表面保持稳定、非碰撞的接触；(ii) 抓取对是否联合满足双臂力封闭约束 [17]。为此，我们将双臂抓取生成形式化为 SE(3) × SE(3) 中的扩散过程。从随机的初始位姿对出发，我们利用基于能量的模型所学到的得分函数（score function），将抓取候选迭代地精化为物理有效的构型。除此之外，我们联合训练两个分类器引导模块——力封闭分类器与碰撞分类器——在推理时提供梯度信号。这些组件共同使模型能够生成低能量、双臂稳定且无碰撞的抓取对，如图 2 所示。

![图 2：方法总览](figures/fig2.png)

**图 2**：所提方法总览。(a) 给定物体点云 P，我们的网络将几何特征编码为稠密特征图。随后，用随机初始化的双臂抓取 H 将固定的查询点云变换为查询点，再通过双线性插值进行特征采样。以噪声步 t 为条件，这些特征被送入 F_θ，由它同时预测查询点的 SDF 与一个特征向量。该向量供三个输出头使用，分别预测能量（E_α）、力封闭概率（C_β^FC）与碰撞概率（C_γ^Col），共同引导扩散过程。(b) 推理时，去噪从随机初始化（t = 250）进行到精化后的抓取（t = 0）。能量头驱动生成动力学，而力封闭头与碰撞头对生成施加偏置，直至涌现出稳定、无碰撞的双臂抓取。


为在 SE(3) × SE(3) 空间中形式化扩散，我们引入如下记号。双臂对数映射 Logmap₂ : SE(3) × SE(3) → ℝ¹² 定义为：

$$
v = \mathrm{Logmap}_2(H) := \mathrm{Logmap}(H_1) \oplus \mathrm{Logmap}(H_2)
$$

其中 ⊕ 表示竖直拼接（vertical concatenation）算子。类似地，我们定义双臂指数映射 Expmap₂ : ℝ¹² → SE(3) × SE(3) 为：

$$
H = \mathrm{Expmap}_2(v) := \left(\mathrm{Expmap}(v[:6]),\ \mathrm{Expmap}(v[6:])\right)
$$

其中 v[:6] 与 v[6:] 分别指向量 v ∈ ℝ¹² 的前六个分量与后六个分量。

本节首先讨论基于扩散的双臂抓取生成模型的形式化（A），然后给出用于力封闭与碰撞的分类器引导模块（B），最后概述完整生成模型的架构（C）。

### A. 基于扩散的双臂抓取生成

我们将 SE3Diff [13] 的扩散形式化适配到双臂设置。双臂抓取位姿 H 位于 SE(3) × SE(3) 中，其中每个元素属于一个不允许直接进行欧氏运算的李群。为此，我们用 Logmap₂ 将 H 映射为向量 v ∈ ℝ¹²，使扩散过程可以在 ℝ¹² 中进行；同时用 Expmap₂ 将扰动后的样本转换回 SE(3) × SE(3)。去噪器随后被定义为一个向量场 s_α：给定双臂抓取位姿 H、物体点云 P 以及噪声步 t ∈ [0, T)，它预测一个向量 d ∈ ℝ¹²，其中 T 为噪声步总数。

**基于能量的形式化。** 在标准扩散模型中，一种做法是直接预测每一个噪声步所加入的高斯噪声。然而，学习得分函数 [28] 已被证明能带来更稳定的训练与更好的似然建模，因为得分直接刻画了含噪分布的结构。形式上，得分定义为：

$$
s(H, P, t) = \nabla_H \log p_t(H \mid P)
$$

其中 p_t 是噪声步 t 处含噪抓取的分布。

因此，我们构建一个带可学习参数 α 的基于能量的模型 E_α，在双臂抓取位姿、输入物体点云以及当前噪声步上学习一个标量能量景观。形式上，E_α : SE(3) × SE(3) × ℝ^(n×3) × ℝ → ℝ。去噪向量场即为能量的负梯度：

$$
s_\alpha(H, P, t) = -\nabla_H E_\alpha(H, P, t) \in \mathbb{R}^{12} \tag{1}
$$

这一形式化与基于得分的扩散等价，其额外优势在于：能量函数还提供了一种对抓取候选进行排序的自然方式。能量越低，意味着抓取对是物理地“落在”物体上，而不是任意悬浮于自由空间之中。

**前向与逆向扩散。** 训练时，前向扩散过程通过在 ℝ¹² 中加噪来扰动真值的双臂抓取位姿。扰动后的向量再通过 Expmap₂ 转换回 SE(3) × SE(3)：

$$
\tilde{H}_t = \mathrm{Expmap}_2\left(\mathrm{Logmap}_2(H) + \epsilon_t\right), \quad \epsilon_t \sim \mathcal{N}\left(0, \sigma_t^2 I_{12}\right) \tag{2}
$$

其中 σ_t 是噪声步 t 处的标准差。该前向过程逐步产生越来越嘈杂的抓取位姿版本，用于训练模型去噪。推理时，去噪过程使用 Langevin 式更新迭代地去除噪声。给定含噪样本 H_t，逆向步定义为：

$$
H_{t-1} = \mathrm{Expmap}_2\left(\frac{\eta_t^2}{2} s_\alpha(H_t, P, t) + \eta_t \epsilon \;;\; H_t\right), \quad \epsilon \sim \mathcal{N}(0, I_{12}) \tag{3}
$$

其中 ε ∼ N(0, I_12)，η_t ≥ 0 是步相关的系数，用于控制更新幅度（式中第二个参数 H_t 为该指数映射的基点）。

**损失函数。** 扩散网络使用常规的去噪损失训练，即归一化后的采样噪声 ε_t/σ_t 与预测向量场 s_α(H_t, P, t) 之间的 L1 范数。形式上：

$$
\mathcal{L}_{\text{diff}} = \left\| s_\alpha(H_t, P, t) - \frac{\epsilon_t}{\sigma_t} \right\|_1 \tag{4}
$$

### B. 分类器引导模块

在双臂设置下朴素地训练扩散模型会导致泛化性较差，因为没有显式约束来强制生成稳定的双臂抓取。为此，我们采用分类器引导扩散 [29]：它在每个逆向步引入分类器的对数似然梯度，将生成过程导向样本空间中期望的区域，从而使生成偏向具备特定性质的样本。

我们采用两个分类器引导模块。第一个是力封闭分类器 C_β^FC = p(y = 1 | H, P; β)，其可学习参数为 β，用于预测物体点云 P 上的双臂抓取对 H 满足力封闭稳定性判据的概率。推理时，它关于抓取位姿的梯度引导扩散过程趋向力封闭稳定的构型。第二个是碰撞分类器 C_γ^Col = p(y = 1 | H, P; γ)，其可学习参数为 γ，用于预测抓取位姿 H 与物体点云发生碰撞的概率。推理时，它的梯度通过把生成的候选推离碰撞来对其精化。

两个分类器均以标准的二元交叉熵损失训练：

$$
\mathcal{L}_{\text{fc}} = \mathrm{BCE}\left(C_\beta^{\text{FC}}(H, P),\ y_{\text{fc}}\right) \tag{5}
$$

$$
\mathcal{L}_{\text{col}} = \mathrm{BCE}\left(C_\gamma^{\text{Col}}(H, P),\ y_{\text{col}}\right) \tag{6}
$$

其中 y_fc ∈ {0, 1} 表示该抓取对是否满足力封闭；y_col ∈ {0, 1} × {0, 1} 表示抓取对中哪一个（或哪些）抓取与物体发生碰撞。整体训练目标于是将扩散损失（式 4）与分类器损失（式 5、式 6）结合起来：

$$
\mathcal{L} = \mathcal{L}_{\text{diff}} + \mathcal{L}_{\text{fc}} + \mathcal{L}_{\text{col}} \tag{7}
$$

推理时，这些分类器的梯度与基础扩散得分相结合，将采样过程导向同时满足稳定性约束与碰撞约束的低能量区域，从而保证最终的抓取对既双臂稳定又物理有效。最终得分定义为：

$$
\tilde{s}(H, P, t) = s_\alpha(H, P, t) + \nabla_H \log C_\beta^{\text{FC}}(H, P) +
\begin{cases}
0, & \text{若 } t < t_c, \\[4pt]
\nabla_H \log\left(1 - C_\gamma^{\text{Col}}(H, P)\right), & \text{若 } t \ge t_c,
\end{cases} \tag{8}
$$

其中 t_c 表示预先定义的阈值；超过该阈值后启用碰撞引导，以逐步精化生成的抓取——因为当抓取仍处于自由空间时，并无精化的必要。相应的逆向更新则遵循式 3 所定义的相同形式。

### C. 模型架构

我们的框架（图 2）通过引入几何感知的视觉编码器以及一组专门的输出头，将基于扩散的抓取生成扩展到双臂设置，这些组件共同保证可行性、稳定性与无碰撞交互。

**特征编码。** 受 [12] 启发，输入点云 P 使用 VN-PointNet [30] 编码，以提取 SO(3)-等变的逐点特征；这些特征进一步经由多平面投影与 UNet 主干 [31] 处理。接着，双臂抓取位姿通过一个固定的查询点云 P_q ∈ ℝ^(30×3) 进行变换，得到 P_H，它表示物体点云上的局部抓取区域。随后，我们使用双线性插值在 P_H 的投影位置处检索平面特征。这些特征被聚合后送入特征编码器 F_θ，它以噪声步 t 为条件，联合预测 (i) 一个特征向量表示，以及 (ii) 查询点的 SDF，用于几何监督。

**多头输出。** 所得特征向量随后通过三个头，它们在生成步骤中扮演不同但紧密耦合的角色：

1. **能量头（Energy Head）**：输出标量能量 E_α(H, P, t) ∈ ℝ，能量越低对应越物理有效的抓取。它是扩散过程的骨干：训练时，其梯度教会模型将含噪样本去噪到低能量构型；推理时，它提供基础的生成动力学。
2. **力封闭头（FC Head）**：预测候选抓取对实现力封闭的概率。重要的是，它与能量头联合训练，从而确保骨干生成过程与物理上有意义的稳定性监督直接耦合。推理时，其梯度作为引导信号，将生成偏置到位姿空间中双臂稳定的区域。
3. **碰撞头（Collision Head）**：预测任一夹爪与物体点云相交的概率。该头在视觉编码器、能量头与 FC 头收敛之后才进行训练，使其能够专注于检测细粒度碰撞，而不干扰生成目标。推理时，其梯度在初始去噪阶段之后被激活，通过把候选抓取推离碰撞来逐步精化它们。虽然我们的网络也预测 SDF，但这些 SDF 并未用于碰撞精化，因为可微碰撞检测并非易事，且 SDF 梯度并不能保证有效的抓取精化。

这三个头共同构成一个协同架构：能量头驱动多样且物理有效的生成，FC 头施加联合抓取稳定性，碰撞头确保几何有效性。由此，我们的框架克服了先前方法 [12]、[18] 的缺陷——它们把双臂抓取视为独立单臂抓取提议的组合。


## IV. 实验

本节介绍数据集、评价指标，以及我们的方法与不同基线相比的性能。首先，我们从每个物体网格上均匀采样 1000 个点，构建推理时使用的输入点云。每次运行中，随机初始化一批 B 个双臂抓取 {Hᵢ ∈ SE(3) × SE(3)}，i = 1, …, B，并使用第 III 节定义的形式化执行 T = 250 步去噪。我们把最后 50 步用于碰撞精化，因为到这一阶段大多数抓取已收敛到可行区域，只有一小部分与物体表面存在轻微相交。该精化阶段的重要性在第 V 节的消融研究中得到了进一步支持。去噪与精化完成后，最终生成的双臂抓取集合使用本节后文讨论的指标进行评估。

**数据集。** 我们在 DG16M 数据集 [17] 上训练并评估模型与基线。该数据集包含 4,143 个物体，每个物体约有 2,000 个在改进的力封闭评估下验证过的正/负双臂抓取。实验中我们采用随机划分：保留 400 个物体用于测试，其余物体用于训练。所有报告的定量结果均在该未见过的测试划分上评估。此外，我们通过采样抓取位姿并检查其与物体的碰撞，构建了一个包含碰撞与非碰撞双臂抓取的合成数据集。该数据集仅用于训练碰撞头。

**基线。** 为评估我们框架的性能，我们与三类双臂抓取基线进行比较：(i) 最远区域抓取；(ii) 基于 VLM 的区域抓取；(iii) 基于可供性（affordance）的抓取。

**最远区域抓取。** CGDF [12] 采用部件引导策略，在点云的两个最远区域生成抓取，并将其组合为双臂抓取对。此外，VCGS [32] 使用变分抓取生成模型在受限区域内生成单臂抓取，我们按 [12] 中所用的相同设置将其用于评估。

**基于 VLM 的区域抓取。** UniDiffGrasp [18] 使用 GPT-4V [33] 与 VL-Part [34] 预测两个可抓取区域，然后应用 CGDF 的部件引导策略来形成双臂抓取对。为了研究不同 VLM 的影响，我们使用 RoboBrain 2.0 7B [35]（一个在具身推理任务上训练的模型）通过边界框预测与关键点预测来预测区域，从而对该基线进行适配。我们分别称这些适配后的基线为 RoboBrainGrasp-BB 与 RoboBrainGrasp-KP。

**基于可供性的抓取。** DualAfford [24] 预测用于双臂交互的功能性物体区域，并以第一个夹爪的位姿为条件依次生成第二个夹爪的位姿，从而得到抓取对。由于其训练流程复杂且依赖特定物体类别，我们没有在我们的评估数据集上重新训练该基线。取而代之，我们在 DualAfford 拾取任务所使用的测试类别物体上，以零样本方式评估我们的框架。

**指标。** 我们使用力封闭评估（Force Closure Evaluation, FCE）、抓取成功率（Grasp Success Rate, GSR）与抓取碰撞率（Grasp Collision Rate, GCR）来评估所提方法与基线。这些指标共同刻画了解析意义上的抓取稳定性、物理鲁棒性与几何可行性。

**力封闭评估（FCE）：** 沿用 DG16M [17] 中的相同形式化，该解析指标通过检验所施加的接触力在摩擦与夹爪力约束下能否抵抗任意外部力旋量，来验证抓取是否实现力封闭。FCE 提供了稳定性的理论保证，是我们衡量抓取质量的主要解析度量。

**抓取成功率（GSR）：** 该基于仿真的指标在 Isaac Gym [21] 中评估生成抓取的物理鲁棒性。每个抓取通过在预测的抓取位姿处初始化浮动夹爪、闭合手指、然后启用重力来执行。若物体被抬升到指定高度并保持稳定抓取，则该次试验记为成功。GSR 刻画了满足解析判据的抓取能否在动力学下转化为成功执行。

**抓取碰撞率（GCR）：** 该指标度量最终位姿与物体几何相交的生成抓取所占的百分比。碰撞率越低，说明几何有效性越好、碰撞引导机制越有效。

---

## V. 结果与消融实验

**定性结果。** 图 3 展示了各方法的定性比较。对于 CGDF 与 VCGS（图 3(a)、(b)），最远区域启发式常常选出物理上不兼容的抓取区域，例如在水桶上，一个夹爪被迫伸向不稳定的边角。即便所选区域恰好可抓（如椅子和凳子的情形），所得构型仍需要过大或不平衡的接触力。对于基于 VLM 的基线，如凳子和熨衣板所示，RoboBrain 系列方法（图 3(d)）预测的粗粒度边界框与关键点要么落在自由空间中，要么与可用区域对不齐。类似地，UniDiffGrasp（图 3(c)）常常退化为任意切分（例如水桶），从而导致不稳定的抓取。相比之下，DAGDiff（图 3(e)）不依赖启发式规则或语义标签，就能持续生成既稳定又无碰撞的双臂抓取，并且在全部三项指标上约为先前方法的两倍。我们的分类器引导扩散直接发现了物理一致的抓取区域，从而能够在多样且复杂的物体几何上可靠地生成双臂抓取。

![图 3：定性比较](figures/fig3.png)

**图 3**：双臂抓取的定性比较。VCGS 常常因抓取生成质量差以及其最远区域启发式而失败。CGDF 同样受后者限制，例如在水桶上，一个夹爪无法到达底部角落。UniDiffGrasp 依赖 GPT-4V 与 VLPart 进行语义分割，但当区域标签含糊时（例如最后两行），它会退化为朴素切分，产生不稳定的抓取。RoboBrainGrasp 预测关键点或边界框，但关键点常常错位（例如落在凳子内部），边界框又过于粗糙，难以精确抓取。相比之下，我们的方法直接通过对物理约束的推理生成稳定、无碰撞的双臂抓取，不依赖启发式规则或含糊的语义线索。（红圈表示发生碰撞或未能接触物体的抓取。RoboBrainGrasp-KP 与 RoboBrainGrasp-BB 统称为 RoboBrainGrasp。）

**定量结果。** 表 I 汇总了 DAGDiff 与其他基线的性能。最远区域启发式（CGDF、VCGS）在 FCE 与 GSR 上表现较差，因为它们把抓取选择与稳定性解耦。VCGS 还受制于对全局形状表示的依赖，这解释了其极高的 GCR。基于 VLM 的方法（UniDiffGrasp、RoboBrainGrasp）在所有指标上也表现不佳，因为它们语义预测出的区域往往粗糙或错位——受限于三维理解与物理推理能力，抓取被生成在不合适的物体区域。最后，与 DualAfford [24]（其报告的是类别特定模型的结果）相比，我们的单一统一模型在零样本设置下（相同的评估协议）取得了更高的 GSR，表明其对未见类别具有更强的泛化能力。总体而言，通过将扩散与显式的稳定性引导、碰撞引导相耦合，DAGDiff 克服了启发式方法、语义方法与可供性方法基线的核心局限，生成的抓取既联合稳定又具备泛化性。如表 I 所示，它达到 60.1% 的 FCE、72.5% 的 GSR 与 15.1% 的 GCR，稳定性与成功率约为基线的两倍，同时把碰撞减少了一半以上。

| 方法 | FCE (%) ↑ | GSR (%) ↑ | GCR (%) ↓ |
| --- | ---: | ---: | ---: |
| **DAGDiff（本文）** | **60.14** | **72.50** | **15.10** |
| CGDF [12] | 35.14 | 56.25 | 30.55 |
| VCGS [32] | 16.85 | 23.36 | 74.73 |
| UniDiffGrasp [18] | 10.10 | 31.68 | 59.90 |
| RoboBrainGrasp-KP [35] | 9.80 | 27.85 | 66.30 |
| RoboBrainGrasp-BB [35] | 7.12 | 27.81 | 70.26 |
| Ours-DA † | 56.45 | 68.80 | 18.59 |
| Dual-Afford †† [24] | – | 54.33 | – |

**表 I**：双臂抓取生成方法比较。FCE 与 GSR 越高越好，GCR 越低越好。
† 在 Dual-Afford 的物体上以零样本设置评估。†† 数值直接引自 DualAfford 论文。

**消融实验。** 我们框架中的关键设计选择是利用分类器梯度引导抓取生成，以确保最终的双臂抓取物理有效且稳定。为评估这一设计的必要性，我们开展消融研究以考察其贡献，如表 II 所示。

**(A) 不使用力封闭头（FC Head）的生成。** 在该变体中，我们移除力封闭头，仅依靠能量头的去噪目标进行抓取生成。这导致 FCE 与 GSR 显著下降，说明仅靠能量头无法可靠地捕捉双臂稳定性。由于 FC 头被显式训练以区分稳定与不稳定的双臂抓取对，其梯度在生成过程中提供了精确且有意义的引导。这凸显了显式力封闭引导对于生成稳定双臂抓取的必要性。

**(B) 不使用碰撞头（Collision Head）的生成。** 接下来，我们移除碰撞头，在无碰撞精化的情况下评估抓取，发现碰撞率从 15.10% 上升至 23.50%。这使抓取与物体表面产生错误接触，并对 FCE 与 GSR 也造成负面影响。碰撞头提供了避免碰撞的显式信号，而其他头无法施加这一约束。

**(C) 事后（post-hoc）训练 FC 头。** 为检验 FC 头能否以事后方式加入，我们先训练视觉编码器与能量头，然后冻结它们并单独训练 FC 头。这使 FCE 与 GSR 大幅下降，因为编码器无法适应分类目标，FC 头只能获得较弱的特征和较差的引导。这表明 FC 头并非即插即用模块，而必须与编码器联合训练，以学习能够有效引导抓取生成的稳定性感知表示。

| 变体 | FCE (%) ↑ | GSR (%) ↑ | GCR (%) ↓ |
| --- | ---: | ---: | ---: |
| **DAGDiff（本文）** | **60.14** | **72.50** | **15.10** |
| 无力封闭头（w/o FC Head） | 24.94 | 30.06 | 16.85 |
| 无碰撞头（w/o Collision Head） | 50.01 | 55.67 | 23.50 |
| 事后 FC 头（Post-hoc FC Head） | 32.37 | 46.42 | 18.36 |

**表 II**：消融研究，包含三个变体：无力封闭头、无碰撞头、以及事后 FC 头。报告指标为 FCE、GSR 与 GCR。

---

## VI. 真实环境实验

我们在异构双臂平台（图 4）上验证了该框架，平台由一台 XArm7 与一台 XArm6 Lite 组成，并使用两台 Intel RealSense D455 相机通过 ICP 进行点云融合。融合后的点云 P 被送入训练好的模型以生成双臂抓取，再经剪枝仅保留运动学上可达的抓取。在 10 次真实试验中（表 III），大多数执行都成功了，失败主要源于点云重建中细节的丢失，进而导致生成了错误的抓取。这些结果表明，我们的方法实现了向真实传感器数据的零样本迁移，能够处理无人机以及平底锅、托盘等厨房用具这类此前未见的物体。

![图 4：真实实验平台](figures/fig4.png)

**图 4**：真实世界实验平台。双臂系统由一台 XArm7 与一台 XArm6 Lite 组成，使用 AprilTag 进行标定，并由两台 RealSense D455 相机观测。

| 物体 | 托盘 | 水桶 | 炖锅 | 煎锅 | 无人机 |
| --- | :---: | :---: | :---: | :---: | :---: |
| 成功次数 / 尝试次数 | 6/10 | 8/10 | 7/10 | 6/10 | 5/10 |

**表 III**：真实世界双臂抓取执行结果。每项给出对应物体成功抓取次数与总尝试次数之比。

---

## VII. 结论

在本工作中，我们提出了 DAGDiff——一个新颖的基于扩散的框架，可直接在 SE(3) × SE(3) 空间中生成稳定且无碰撞的双臂抓取。通过以力封闭感知与碰撞感知的信号引导生成过程，我们的方法优于启发式流程或基于区域检测的流程，并在真实试验中对未见过的物体展示了可靠的零样本迁移。尽管行之有效，该框架目前仍假设点云是完整且已分割的，并且未考虑闭链运动学。此外，其推理速度受扩散迭代特性的限制。作为未来工作，我们希望将方法扩展到部分观测情形，并开展全面的真实世界评估，从而解决上述局限，为更具可扩展性与实用性的双臂操作铺平道路。

---

## 参考文献

（按原文保留英文，便于检索与引用。）

[1] C. Smith, Y. Karayiannidis, L. Nalpantidis, X. Gratal, P. Qi, D. V. Dimarogonas, and D. Kragic, “Dual arm manipulation—a survey,” *Robotics and Autonomous Systems*, vol. 60, no. 10, pp. 1340–1353, 2012.

[2] O. Kroemer, S. Niekum, and G. Konidaris, “A review of robot learning for manipulation: Challenges, representations, and algorithms,” 2020. arXiv:1907.03146.

[3] A. Billard and D. Kragic, “Trends and challenges in robot manipulation,” *Science*, vol. 364, no. 6446, p. eaat8414, 2019.

[4] H. Zhang, J. Tang, S. Sun, and X. Lan, “Robotic grasping from classical to modern: A survey,” 2022. arXiv:2202.03631.

[5] Y. Wang and H. Kasaei, “Learning dual-arm coordination for grasping large flat objects,” in *2025 IEEE International Conference on Robotics and Automation (ICRA)*, 2025, pp. 7997–8003.

[6] J. Mahler, J. Liang, S. Niyaz, M. Laskey, R. Doan, X. Liu, J. A. Ojea, and K. Goldberg, “Dex-net 2.0: Deep learning to plan robust grasps with synthetic point clouds and analytic grasp metrics,” 2017.

[7] H. Cheng, Y. Wang, and M. Q.-H. Meng, “Grasp pose detection from a single RGB image,” in *2021 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2021, pp. 4686–4691.

[8] M. Sundermeyer, A. Mousavian, R. Triebel, and D. Fox, “Contact-graspnet: Efficient 6-DoF grasp generation in cluttered scenes,” in *2021 IEEE International Conference on Robotics and Automation (ICRA)*, 2021, pp. 13 438–13 444.

[9] H.-S. Fang, C. Wang, H. Fang, M. Gou, J. Liu, H. Yan, W. Liu, Y. Xie, and C. Lu, “Anygrasp: Robust and efficient grasp perception in spatial and temporal domains,” *IEEE Transactions on Robotics*, vol. 39, no. 5, pp. 3929–3945, 2023.

[10] A. D. Vuong, M. N. Vu, H. Le, B. Huang, H. T. T. Binh, T. Vo, A. Kugi, and A. Nguyen, “Grasp-anything: Large-scale grasp dataset from foundation models,” in *2024 IEEE International Conference on Robotics and Automation (ICRA)*. IEEE, 2024, pp. 14 030–14 037.

[11] A. Mousavian, C. Eppner, and D. Fox, “6-DoF graspnet: Variational grasp generation for object manipulation,” in *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 2019, pp. 2901–2910.

[12] G. Singh, S. Kalwar, M. F. Karim, B. Sen, N. Govindan, S. Sridhar, and K. M. Krishna, “Constrained 6-DoF grasp generation on complex shapes for improved dual-arm manipulation,” in *2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*. IEEE, 2024, pp. 7344–7350.

[13] J. Urain, N. Funk, J. Peters, and G. Chalvatzaki, “SE(3)-diffusionfields: Learning smooth cost functions for joint grasp and motion optimization through diffusion,” in *2023 IEEE International Conference on Robotics and Automation (ICRA)*, 2023, pp. 5923–5930.

[14] A. Murali, B. Sundaralingam, Y.-W. Chao, W. Yuan, J. Yamada, M. Carlson, F. Ramos, S. Birchfield, D. Fox, and C. Eppner, “Graspgen: A diffusion-based framework for 6-DoF grasping with on-generator training,” 2025. arXiv:2507.13097.

[15] Z. Weng, H. Lu, D. Kragic, and J. Lundell, “Dexdiffuser: Generating dexterous grasps with diffusion models,” *IEEE Robotics and Automation Letters*, 2024.

[16] Y. Zhong, Q. Jiang, J. Yu, and Y. Ma, “Dexgrasp anything: Towards universal robotic dexterous grasping with physics awareness,” in *Proceedings of the Computer Vision and Pattern Recognition Conference*, 2025, pp. 22 584–22 594.

[17] M. F. Karim, M. S. Hashmi, S. Bollimuntha, M. R. Tapeti, G. Singh, N. Govindan, and K. M. Krishna, “DG16M: A large-scale dataset for dual-arm grasping with force-optimized grasps,” arXiv preprint arXiv:2503.08358, 2025.

[18] X. Guo, H. Hu, C. Song, J. Chen, Z. Zhao, Y. Fu, B. Guan, and Z. Liu, “Unidiffgrasp: A unified framework integrating VLM reasoning and VLM-guided part diffusion for open-vocabulary constrained grasping with dual arms,” 2025. arXiv:2505.06832.

[19] W. Chow, J. Mao, B. Li, D. Seita, V. Guizilini, and Y. Wang, “Physbench: Benchmarking and enhancing vision-language models for physical world understanding,” 2025. arXiv:2501.16411.

[20] H. Sun, Q. Gao, H. Lyu, D. Luo, Y. Li, and H. Deng, “Probing mechanical reasoning in large vision language models,” arXiv preprint arXiv:2410.00318, 2024.

[21] V. Makoviychuk, L. Wawrzyniak, Y. Guo, M. Lu, K. Storey, M. Macklin, D. Hoeller, N. Rudin, A. Allshire, A. Handa et al., “Isaac gym: High performance GPU-based physics simulation for robot learning,” arXiv preprint arXiv:2108.10470, 2021.

[22] R. M. Murray, S. S. Sastry, and L. Zexiang, *A Mathematical Introduction to Robotic Manipulation*, 1st ed. USA: CRC Press, Inc., 1994.

[23] G. Zhai, Y. Zheng, Z. Xu, X. Kong, Y. Liu, B. Busam, Y. Ren, N. Navab, and Z. Zhang, “DA2 dataset: Toward dexterity-aware dual-arm grasping,” *IEEE Robotics and Automation Letters*, vol. 7, no. 4, p. 8941–8948, 2022.

[24] Y. Zhao, R. Wu, Z. Chen, Y. Zhang, Q. Fan, K. Mo, and H. Dong, “Dualafford: Learning collaborative visual affordance for dual-gripper manipulation,” in *International Conference on Learning Representations*, 2023.

[25] A. Miller and P. Allen, “Graspit! a versatile simulator for robotic grasping,” *IEEE Robotics and Automation Magazine*, vol. 11, no. 4, pp. 110–122, 2004.

[26] J. Carvalho, A. T. Le, P. Jahr, Q. Sun, J. Urain, D. Koert, and J. Peters, “Grasp diffusion network: Learning grasp generators from partial point clouds with diffusion models in SO(3) × ℝ³,” arXiv preprint arXiv:2412.08398, 2024.

[27] Z. Zhang, L. Zhou, C. Liu, Z. Liu, C. Yuan, S. Guo, R. Zhao, M. H. A. Jr., and F. E. Tay, “Dexgrasp-diffusion: Diffusion-based unified functional grasp synthesis method for multi-dexterous robotic hands,” 2024. arXiv:2407.09899.

[28] Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, and B. Poole, “Score-based generative modeling through stochastic differential equations,” arXiv preprint arXiv:2011.13456, 2020.

[29] P. Dhariwal and A. Nichol, “Diffusion models beat GANs on image synthesis,” 2021. arXiv:2105.05233.

[30] C. Deng, O. Litany, Y. Duan, A. Poulenard, A. Tagliasacchi, and L. J. Guibas, “Vector neurons: A general framework for SO(3)-equivariant networks,” in *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 2021, pp. 12 200–12 209.

[31] O. Ronneberger, P. Fischer, and T. Brox, “U-net: Convolutional networks for biomedical image segmentation,” in *International Conference on Medical Image Computing and Computer-Assisted Intervention*. Springer, 2015, pp. 234–241.

[32] J. Lundell, F. Verdoja, T. N. Le, A. Mousavian, D. Fox, and V. Kyrki, “Constrained generative sampling of 6-DoF grasps,” in *2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*. IEEE, Oct. 2023, p. 2940–2946.

[33] J. Achiam, S. Adler, S. Agarwal, L. Ahmad, I. Akkaya, F. L. Aleman, D. Almeida, J. Altenschmidt, S. Altman, S. Anadkat et al., “GPT-4 technical report,” arXiv preprint arXiv:2303.08774, 2023.

[34] P. Sun, S. Chen, C. Zhu, F. Xiao, P. Luo, S. Xie, and Z. Yan, “Going denser with open-vocabulary part segmentation,” in *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 2023, pp. 15 453–15 465.

[35] B. R. Team, “Robobrain 2.0 technical report,” 2025. arXiv:2507.02029.

---

## 译者附注

本译文按原文章节顺序逐段完整翻译，公式编号、图表编号与原文一一对应；插图为原文图片截取；参考文献保留英文原貌以便检索。文中方括号编号（如 [17]）对应文末参考文献。
