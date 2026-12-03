# 推导规范：严格按标准样例写

## 一、总则

所有公式推导，一律按下面这套结构和句式写，不许自创章节，不许加解释性旁白。

判据只有一条：读者把符号换成自己问题里的量，就能照着往下写。

## 二、结构（八段，顺序固定）

| 段 | 写什么 |
|---|---|
| 0 开篇 | 一句"下面以 X 为例推导。核心是：……"，不超过三句 |
| 1 符号定义 | 只定义马上要用的量，一行一个，"设 A 为……" |
| 2 单个单元的计算 | 一个体素/像素/样本怎么算，含投影或变换 |
| 3 截断 | 为什么截、怎么截、截断距离怎么取 |
| 4 多帧融合 | 目标函数 → 求导 → 闭式解 → 增量式 → 饱和 |
| 5 更新条件 | 哪些不更新、为什么 |
| 6 伪代码 | 与公式同名同序 |
| 7 关键点总结 | 公式清单 + 一两条最容易写错的 |

没有内容的段写"本节无"，不要删段名，也不要新增段。

## 三、标准样例（TSDF）

### 0. 开篇

下面以 KinectFusion 中常用的 TSDF 为例推导。核心是：对每个体素，投影到当前深度图，计算它到观测表面的带符号距离，截断后做加权平均融合。

### 1. 符号定义

设体素中心在世界坐标为

$$
\mathbf x_w\in\mathbb R^3
$$

相机位姿为世界到相机变换

$$
\mathbf x_c=T_{cw}\mathbf x_w=[X,Y,Z]^\top
$$

深度图为

$$
D(\mathbf u)
$$

其中 $\mathbf u=(u,v)$ 是像素坐标，$D$ 是沿相机光轴 $Z$ 的深度。

投影模型：

$$
\pi(\mathbf x_c)=
\begin{bmatrix}
f_x\dfrac{X}{Z}+c_x\\[6pt]
f_y\dfrac{Y}{Z}+c_y
\end{bmatrix}
=\mathbf u
$$

### 2. 单帧 Signed Distance 计算

体素投影到像素 $\mathbf u$。若该像素深度有效，则观测表面在相机光轴上的深度为 $D(\mathbf u)$，而体素在光轴上的深度为 $Z$。

定义带符号距离近似：

$$
d(\mathbf x)=D(\mathbf u)-Z
$$

符号含义：

- $Z<D$：体素在相机与表面之间，属于自由空间，$d>0$；
- $Z=D$：体素在表面上，$d=0$；
- $Z>D$：体素在表面后方，$d<0$。

有些实现符号相反，只要全流程一致即可。

严格来说，深度图给的是光轴深度，而 SDF 是到表面的欧氏距离。沿像素射线方向

$$
\mathbf r=
\begin{bmatrix}
\dfrac{u-c_x}{f_x}\\[6pt]
\dfrac{v-c_y}{f_y}\\[6pt]
1
\end{bmatrix}
$$

有

$$
\mathrm{dist}(\mathbf x,\mathbf x_s)\approx|D-Z|\,\|\mathbf r\|
$$

KinectFusion 类 TSDF 通常直接用 $D-Z$，在近光轴或局部截断范围内近似成立。

### 3. 截断 Truncation

真实 SDF 在远处无意义，且深度图存在噪声和遮挡，因此只保留表面附近：

$$
\phi(\mathbf x)=\operatorname{clip}\left(\frac{d(\mathbf x)}{\eta},-1,1\right)
$$

即

$$
\phi(\mathbf x)=
\begin{cases}
1, & d\ge\eta\\
d/\eta, & -\eta<d<\eta\\
-1, & d\le-\eta
\end{cases}
$$

其中 $\eta$ 是截断距离，通常取几个体素大小。

这就是 Truncated Signed Distance Function，TSDF。

### 4. 多帧加权融合推导

对同一体素，第 $i$ 帧给出观测值 $\phi_i$，权重 $w_i$。希望融合值 $F$ 最小化加权平方误差：

$$
F^{*}=\arg\min_F\sum_i w_i(F-\phi_i)^2
$$

求导：

$$
\frac{\partial}{\partial F}\sum_i w_i(F-\phi_i)^2
=2\sum_i w_i(F-\phi_i)=0
$$

得到：

$$
F^{*}=\frac{\sum_i w_i\phi_i}{\sum_i w_i}
$$

写成增量形式。设上一时刻 $F_{i-1},W_{i-1}$，当前观测 $\phi_i$、权重 $w_i$，则：

$$
F_i=\frac{W_{i-1}F_{i-1}+w_i\phi_i}{W_{i-1}+w_i}
$$

$$
W_i=W_{i-1}+w_i
$$

通常限制最大权重：

$$
W_i=\min(W_{i-1}+w_i,W_{\max})
$$

权重常取 $w_i=1$，也可按深度不确定性取

$$
w_i\propto\frac{1}{\sigma_z^2}
$$

其中深度噪声近似随 $Z^2$ 增长。

### 5. 更新条件

不是所有体素都更新。常见条件：

- 体素在相机前方：$Z>0$；
- 投影在图像内；
- 深度有效；
- 不被遮挡或只更新截断范围内：$d\ge-\eta$。

因为 $d<-\eta$ 表示体素在表面后方较远处，可能被遮挡，不应更新。

KinectFusion 中常见更新：

$$
d=D(\mathbf u)-Z
$$

若 $d<-\eta$，跳过；否则

$$
\phi=\min\left(1,\frac{d}{\eta}\right)
$$

再做加权平均。

### 6. 伪代码

```text
for each voxel x_w:
    x_c = T_cw * x_w
    X, Y, Z = x_c

    if Z <= 0: continue

    u = fx * X / Z + cx
    v = fy * Y / Z + cy

    if u,v outside image: continue

    D = depth(u,v)
    if D invalid: continue

    d = D - Z

    if d < -eta: continue      # 被遮挡，不更新

    phi = clamp(d / eta, -1, 1)

    w = 1.0                    # 或按深度方差设置

    F = (W * F + w * phi) / (W + w)
    W = min(W + w, W_max)
```

### 7. 关键点总结

单帧距离：

$$
d=D(\pi(T_{cw}\mathbf x))-Z
$$

截断：

$$
\phi=\operatorname{clip}(d/\eta,-1,1)
$$

融合：

$$
F\leftarrow\frac{WF+w\phi}{W+w},\qquad W\leftarrow\min(W+w,W_{\max})
$$

$D-Z$ 是沿光轴距离近似；严格欧氏距离需乘射线方向模长。

只更新 $d\ge-\eta$ 的体素，避免表面后方遮挡污染。

---

## 四、句式

用数学陈述句，不用解释性旁白：

- 设 $A$ 为……
- 若……，则……
- 定义……为……
- 其中……是……
- 即……
- 通常……
- 严格来说，……
- 有些实现……，只要……即可。

禁止出现：

- "它算的是……"
- "这句话的意思是……"
- "这一步的作用是……"
- "需要注意的是……"
- "综上所述……"

## 五、粒度

- 每个公式后最多一句说明，多数情况下不写；
- 一个段落 1～3 个公式；
- 整篇通常 100～150 行，不超过 200 行。

## 六、换主题时的改法

保持八段和句式不变，只替换量：

| 样例里的量 | 换成本主题的量 |
|---|---|
| 体素 $\mathbf x_w$ | 待计算的样本 |
| 深度图 $D$ | 观测量 |
| 投影 $\pi$ | 该问题的映射关系 |
| 截断 $\eta$ | 该问题的有效范围 |
| 多帧 $i$ | 多样本或多次观测 |

段名可以换成主题名，但段数、顺序、"设/若/则/即/其中"的句式不能变。

## 七、交付前自检

1. 八段是否齐全、顺序是否对？
2. 每个符号是否在第一次出现处定义，且能指回一个具体的量？
3. 有没有出现"它算的是""作用是"这类旁白？
4. 伪代码变量能否在公式里找到同名？
