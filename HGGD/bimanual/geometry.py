"""双抓取几何工具（无 ROS / 无 open3d 依赖，numpy + scipy 即可）。

约定（与 HGGD / GraspNet 的 6D 抓取表示一致）::

    T = [ a  b  n  c ]        a,b,n 为 3x1 列向量, c 为抓取中心
        0  0  0  1

    a = 接近轴 (approach, 夹爪从 -a 方向靠近物体, 指尖朝 +a)
    b = 开合轴 (closing, 两指沿 ±b 分开)
    n = 夹爪高度方向 (height)

    抓取宽度 width 是两指之间的全开度, 因此两个指面接触点近似为
        c + b * width/2      (正侧指)
        c - b * width/2      (负侧指)

HGGD 的 translation 就是抓取中心（dataset/graspnet_utils.get_6d_key_points 的
keypoint 0），不要把它误当成夹爪基座。可视化里多画出的 depth_base 只是夹爪
模型的外形偏移。

如果你的实际夹爪标定显示接触点不在抓取中心平面，可在 pairing 里用
``refine_contacts`` 用点云最近点把接触点吸附到物体表面。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

EPS = 1e-9


# ---------------------------------------------------------------------------
# 基本位姿
# ---------------------------------------------------------------------------
def rotz(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def T_from_xyz_rpy(xyz, rpy) -> np.ndarray:
    """与 ROS tf 的 sxyz 约定一致: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    from scipy.spatial.transform import Rotation as SR

    return make_T(SR.from_euler("xyz", rpy).as_matrix(), xyz)


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return points @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------------------
# 抓取几何
# ---------------------------------------------------------------------------
@dataclass
class GraspGeometry:
    T: np.ndarray
    width: float
    score: float = 1.0
    depth: float = 0.02
    height: float = 0.02
    index: int = -1

    @property
    def center(self) -> np.ndarray:
        return self.T[:3, 3].copy()

    @property
    def approach(self) -> np.ndarray:
        return self.T[:3, 0].copy()

    @property
    def closing(self) -> np.ndarray:
        return self.T[:3, 1].copy()

    @property
    def height_axis(self) -> np.ndarray:
        return self.T[:3, 2].copy()


def grasp_nominal_contacts(g: GraspGeometry) -> Tuple[np.ndarray, np.ndarray]:
    """返回两个指面名义接触点 (2,3) 与向内的法向 (2,3)。

    正侧指 (c + b*w/2) 对物体施加的力指向 -b; 负侧指指向 +b。
    """
    b = g.closing
    half = 0.5 * max(float(g.width), 1e-4)
    p = np.stack([g.center + b * half, g.center - b * half], axis=0)
    n = np.stack([-b, b], axis=0)
    return p, n


def _pca_normal(points: np.ndarray) -> np.ndarray:
    """局部邻域最小特征向量作为法向。"""
    if len(points) < 4:
        return np.zeros(3)
    q = points - points.mean(axis=0)
    cov = q.T @ q / max(len(points) - 1, 1)
    w, v = np.linalg.eigh(cov)
    return v[:, 0]


def refine_contacts(
    points: Optional[np.ndarray],
    normals: Optional[np.ndarray],
    g: GraspGeometry,
    com: Optional[np.ndarray] = None,
    max_snap: float = 0.03,
    normal_k: int = 16,
    normal_weight: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用点云把名义接触点吸附到最近表面, 并估计向内法向。

    关键点: 不能只取"最近点"。在盒子棱边/尖角处, 最近点可能落在相邻面上,
    法向与夹爪开合方向差 90 度, 会让后续力闭合 QP 误判。这里在 k 近邻里
    同时惩罚距离和法向偏差, 优先选法向与名义向内法向一致的点。

    Returns
    -------
    p : (2,3) 接触点
    n : (2,3) 向内法向 (指向物体内部)
    surface_dist : (2,) 名义点到最近表面的距离, 用于判断抓取是否贴着物体
    """
    p0, n0 = grasp_nominal_contacts(g)
    if points is None or len(points) == 0:
        return p0, n0, np.zeros(2)

    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(pts)
        k = int(min(max(4, normal_k), len(pts)))
        dist, idx = tree.query(p0, k=k)
        dist = np.atleast_2d(dist)
        idx = np.atleast_2d(idx)
    except Exception:
        d = np.linalg.norm(pts[None, :, :] - p0[:, None, :], axis=2)
        idx = np.argsort(d, axis=1)[:, : min(normal_k, len(pts))]
        dist = np.take_along_axis(d, idx, axis=1)

    p = p0.copy()
    n = n0.copy()
    out_dist = np.full(2, np.inf)
    ref = com if com is not None else pts.mean(axis=0)

    for i in range(2):
        best = None
        for rank in range(idx.shape[1]):
            j = int(idx[i, rank])
            nj = None
            if normals is not None and len(normals) == len(pts):
                nj = np.asarray(normals, dtype=float)[j]
            else:
                try:
                    _, nn = tree.query(pts[j], k=min(normal_k, len(pts)))
                    nj = _pca_normal(pts[np.atleast_1d(nn)])
                except Exception:
                    nj = n0[i]
            nj = np.asarray(nj, dtype=float)
            nn = np.linalg.norm(nj)
            if nn < EPS:
                continue
            nj = nj / nn
            if np.dot(nj, ref - pts[j]) < 0:
                nj = -nj
            align = float(np.dot(nj, n0[i]))
            # 距离 + 法向偏差的等价代价 (米)
            cost = float(dist[i, rank]) + normal_weight * (1.0 - align)
            if best is None or cost < best[0]:
                best = (cost, j, nj, align, float(dist[i, rank]))
        if best is None:
            continue
        _, j, nj, align, dmin = best
        out_dist[i] = dmin
        if dmin <= max_snap:
            # 位置吸附到表面; 法向只在可信时采用, 否则用夹爪开合方向的名义法向。
            # 对平行夹爪, 名义法向 ∓b 本身就是最可靠的先验, 点云法向只做修正。
            p[i] = pts[j]
            n[i] = nj if align >= 0.5 else n0[i]
        # 否则保留名义点/名义法向 (常见于点云缺失或纯平面抓取)
    out_dist[np.isinf(out_dist)] = 1.0
    return p, n, out_dist


def refine_contacts_face(
    points: Optional[np.ndarray],
    normals: Optional[np.ndarray],
    g: GraspGeometry,
    com: Optional[np.ndarray] = None,
    finger_length: float = 0.07,
    finger_height: float = 0.02,
    finger_back: float = 0.0,
    max_snap: float = 0.03,
    normal_weight: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用夹爪指面矩形把接触点吸附到物体表面。

    指面局部坐标（a=接近轴, b=开合轴, n=高度轴）::

        x = a·(q-c) ∈ [-finger_back, finger_length-finger_back]
        y = b·(q-c) = ±width/2
        z = n·(q-c) ∈ [-finger_height/2, +finger_height/2]

    与 ``refine_contacts`` 的区别：不是只拿中心平面上的两个点找最近邻，
    而是在整条 7cm 指面（含 2cm 高度）上找离物体最近的点。圆柱抓取时，
    接触点会落在圆柱侧面，而不是中心平面上的近似点。

    Returns
    -------
    p : (2,3) 接触点
    n : (2,3) 向内法向
    surface_dist : (2,) 指面到最近物体点的距离
    """
    p0, n0 = grasp_nominal_contacts(g)
    if points is None or len(points) == 0:
        return p0, n0, np.zeros(2)

    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    a = g.approach
    b = g.closing
    n_axis = g.height_axis
    c = g.center
    rel = pts - c[None, :]
    x = rel @ a
    y = rel @ b
    z = rel @ n_axis

    w = max(float(g.width), 1e-4)
    half_w = 0.5 * w
    half_h = 0.5 * max(float(finger_height), 1e-4)
    x_min = -float(finger_back)
    x_max = float(finger_length) - float(finger_back)

    p = p0.copy()
    n = n0.copy()
    out_dist = np.full(2, np.inf)
    ref = com if com is not None else pts.mean(axis=0)

    for i, s in enumerate((1.0, -1.0)):
        y_face = s * half_w
        # 只取夹爪内侧、且在同一侧半空间内的点，避免把另一侧指面也算进来
        side = (s * y) >= -0.01
        side &= (s * y) <= half_w + 0.02
        dz = np.maximum(0.0, np.abs(z) - half_h)
        dx = np.maximum(0.0, np.maximum(x_min - x, x - x_max))
        dy = np.abs(y - y_face)
        dface = np.sqrt(dx * dx + dy * dy + dz * dz)
        dface = np.where(side, dface, np.inf)
        j = int(np.argmin(dface))
        dmin = float(dface[j])
        if not np.isfinite(dmin):
            continue
        out_dist[i] = dmin
        if dmin <= max_snap:
            nj = None
            if normals is not None and len(normals) == len(pts):
                nj = np.asarray(normals, dtype=float)[j]
            if nj is None:
                nj = n0[i]
            nj = np.asarray(nj, dtype=float)
            norm = np.linalg.norm(nj)
            if norm > EPS:
                nj = nj / norm
                if np.dot(nj, ref - pts[j]) < 0:
                    nj = -nj
                if float(np.dot(nj, n0[i])) < 0.3:
                    nj = n0[i]
            else:
                nj = n0[i]
            p[i] = pts[j]
            n[i] = nj
    out_dist[np.isinf(out_dist)] = 1.0
    return p, n, out_dist


# ---------------------------------------------------------------------------
# 点云 / 物体
# ---------------------------------------------------------------------------
def load_points(path: str) -> np.ndarray:
    """读取 npy / txt / csv / ply / pcd 点云 (只取 xyz)。

    ply/pcd 优先用 open3d; 没有 open3d 时退回 plyfile/文本解析。
    """
    import os

    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
        return np.asarray(arr, dtype=float).reshape(-1, arr.shape[-1])[:, :3]
    if ext in (".txt", ".csv", ".xyz"):
        arr = np.loadtxt(path, delimiter="," if ext == ".csv" else None)
        return np.asarray(arr, dtype=float).reshape(-1, arr.shape[-1])[:, :3]
    if ext in (".ply", ".pcd"):
        try:
            import open3d as o3d

            pc = o3d.io.read_point_cloud(path)
            return np.asarray(pc.points, dtype=float)
        except Exception as exc:  # pragma: no cover - 依赖环境
            raise RuntimeError(
                "读取 %s 需要 open3d (conda activate hggd_env), 或先转成 .npy" % path
            ) from exc
    raise ValueError("不支持的点云格式: %s" % path)


def estimate_normals(points: np.ndarray, k: int = 24) -> np.ndarray:
    """PCA 法向, 朝外(远离质心)。"""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(pts) < k:
        k = max(4, len(pts))
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=min(k, len(pts)))
    normals = np.zeros_like(pts)
    centroid = pts.mean(axis=0)
    for i in range(len(pts)):
        n = _pca_normal(pts[np.atleast_1d(idx[i])])
        if np.dot(n, pts[i] - centroid) < 0:
            n = -n
        normals[i] = n
    return normals


# ---------------------------------------------------------------------------
# OBB / 碰撞
# ---------------------------------------------------------------------------
def gripper_obb(g: GraspGeometry, depth_base: float = 0.02) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """夹爪近似 OBB: (center, R, half_extents)。

    夹爪本体在抓取中心后方 -a 方向, 指尖朝 +a。尺寸按 HGGD 的
    finger_width=0.004, tail_length=0.04, depth_base=0.02 取一个保守包络。
    """
    finger = 0.004
    length = g.depth + depth_base + 0.04  # 本体 + 指尖包络
    half = np.array([0.5 * length, 0.5 * max(g.width, 0.02) + finger, 0.5 * max(g.height, 0.02)])
    # 本体中心: 从抓取中心往 -a 退 length/2
    center = g.center - g.approach * (0.5 * length - 0.02)
    return center, g.T[:3, :3].copy(), half


def _obb_axes(R: np.ndarray) -> list:
    return [R[:, 0], R[:, 1], R[:, 2]]


def obb_overlap(c1, R1, h1, c2, R2, h2, margin: float = 0.0) -> bool:
    """OBB-OBB SAT 相交检测 (15 条分离轴)。"""
    c1 = np.asarray(c1, dtype=float)
    c2 = np.asarray(c2, dtype=float)
    R1 = np.asarray(R1, dtype=float)
    R2 = np.asarray(R2, dtype=float)
    h1 = np.asarray(h1, dtype=float)
    h2 = np.asarray(h2, dtype=float)
    d = c2 - c1

    axes = []
    axes.extend(_obb_axes(R1))
    axes.extend(_obb_axes(R2))
    for a in _obb_axes(R1):
        for b in _obb_axes(R2):
            ax = np.cross(a, b)
            n = np.linalg.norm(ax)
            if n > 1e-8:
                axes.append(ax / n)

    for ax in axes:
        r1 = np.sum(h1 * np.abs(R1.T @ ax))
        r2 = np.sum(h2 * np.abs(R2.T @ ax))
        if abs(np.dot(d, ax)) > r1 + r2 + margin:
            return False
    return True


def segment_distance(p1, p2, q1, q2) -> float:
    """两条线段之间的最近距离 (用于粗略的指-指碰撞)。"""
    p1, p2, q1, q2 = map(lambda x: np.asarray(x, dtype=float), (p1, p2, q1, q2))
    u, v, w = p2 - p1, q2 - q1, p1 - q1
    a, b, c, d, e = np.dot(u, u), np.dot(u, v), np.dot(v, v), np.dot(u, w), np.dot(v, w)
    denom = a * c - b * b
    if denom < 1e-12:
        s = 0.0
        t = (b * s + e) / c if c > 1e-12 else 0.0
    else:
        s = (b * e - c * d) / denom
        t = (a * e - b * d) / denom
    s = np.clip(s, 0.0, 1.0)
    t = np.clip(t, 0.0, 1.0)
    # 夹紧后再投影一次, 近似最优
    for _ in range(2):
        t = np.clip((b * s + e) / c, 0.0, 1.0) if c > 1e-12 else 0.0
        s = np.clip((b * t - d) / a, 0.0, 1.0) if a > 1e-12 else 0.0
    return float(np.linalg.norm((p1 + s * u) - (q1 + t * v)))


# ---------------------------------------------------------------------------
# 配对几何
# ---------------------------------------------------------------------------
def com_projection(com: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> Tuple[float, float, float]:
    """物体质心到两抓取中心连线的投影。

    Returns
    -------
    t : 归一化投影位置 (0=抓取1, 1=抓取2)
    perp : 质心到连线的垂直距离 (m)
    span : 两抓取中心距离 (m)
    """
    d = c2 - c1
    span = float(np.linalg.norm(d))
    if span < EPS:
        return 0.5, float(np.linalg.norm(com - c1)), 0.0
    t = float(np.dot(com - c1, d) / (span * span))
    perp = float(np.linalg.norm((com - c1) - t * d))
    return t, perp, span


def support_margin(com: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> float:
    """质心投影落在两抓取点之间时为正, 越靠中间越大 (0~0.5)。"""
    t, perp, span = com_projection(com, c1, c2)
    if span < EPS:
        return 0.0
    lateral = max(0.0, 1.0 - perp / (0.5 * span + EPS))
    along = max(0.0, 0.5 - abs(t - 0.5))
    return float(along * lateral)
