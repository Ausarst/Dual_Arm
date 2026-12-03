"""HGGD 按物体 / 左右 ROI 生成抓取位姿。

这个模块把原来的 `demo_serv.inference()` 拆成两步：

    1. AnchorGraspNet 全图 forward 一次，得到整张图的 loc_map / cls_mask / offsets；
    2. 对每个物体 mask：
         - 用 mask 限制 loc_map（物体外置零）
         - 用物体 2D 中心把 loc_map 左右置零
         - 左右各跑一次 detect_2d_grasp
         - 合并后跑 data_process + PointMultiGraspNet -> 6D
         - 碰撞检测 / NMS

它不修改 HGGD 的网络结构，也不改内参；只是把“一次全图检测”改成
“一次 forward + 每个物体多次 2D 检测”。

坐标约定（和 demo_serv.py 保持一致）：
- 输入 RGB 用 `permute(2,1,0)`，depth 用 `.T[None]`；
- 因此 HGGD 内部的 `loc_map` 形状是 (B,1,W_hm,H_hm)，
  第一个空间轴是图像 u/width，第二个是 v/height；
- 左右切分是切 **u 轴（倒数第二维）**，不是最后一维。

注意：完整模型推理需要 CUDA + HGGD checkpoint；本模块的纯函数
（mask_to_heatmap / split_heatmap / center_to_heatmap）可以单独测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F



# ---------------------------------------------------------------------------
# 纯函数：mask / heatmap 处理
# ---------------------------------------------------------------------------
from object_heatmap import (mask_to_heatmap, center_to_heatmap,
                             split_heatmap, concat_rect_groups)


def set_hggd_intrinsics(K: np.ndarray) -> None:
    """让 HGGD 的 center2dtopc / convert_2d_to_3d / detect_6d 使用真实内参。

    HGGD 原代码在 dataset/config.py 里写死了一组 realsense 内参，且
    dataset.pc_dataset_tools / dataset.evaluation / dataset.utils 在 import
    时就把 get_camera_intrinsic 绑定了。这里直接替换这些模块里的函数，
    避免改原文件、也避免影响已有 demo（只在当前进程生效）。
    """
    K = np.asarray(K, dtype=float).reshape(3, 3)
    import dataset.config as cfg
    import dataset.evaluation as ev
    import dataset.pc_dataset_tools as pct
    import dataset.utils as du

    fn = lambda: K
    cfg.get_camera_intrinsic = fn
    ev.get_camera_intrinsic = fn
    pct.get_camera_intrinsic = fn
    du.get_camera_intrinsic = fn


# ---------------------------------------------------------------------------
# 配置 / 数据结构
# ---------------------------------------------------------------------------
@dataclass
class ObjectPipelineConfig:
    checkpoint_path: str
    input_h: int = 360
    input_w: int = 640
    ratio: int = 8
    anchor_k: int = 6
    anchor_num: int = 7
    anchor_w: float = 50.0
    anchor_z: float = 20.0
    sigma: int = 10
    all_points_num: int = 25600
    group_num: int = 512
    center_num: int = 64
    local_k: int = 10
    heatmap_thres: float = 0.001
    local_thres: float = 0.01
    grid_size: int = 2
    grasp_nms: int = 6
    rotation_num: int = 1
    min_object_pixels: int = 200
    min_points: int = 32
    # single 模式的中心来源：
    #   "heatmap"   = 原来的 loc_map top-k
    #   "mask_grid" = 物体 mask 内的 cls_mask/offset 网格（用于覆盖瓶身中下部）
    single_center_mode: str = "heatmap"
    grid_center_max: int = 256
    device: str = "cuda"


@dataclass
class ObjectMask:
    object_id: int
    mask: np.ndarray
    class_name: str = "object"
    score: float = 1.0


@dataclass
class GraspCandidate:
    object_id: int
    class_name: str
    side: str
    translation: np.ndarray
    rotation: np.ndarray
    width: float
    height: float
    depth: float
    score: float

    def to_dict(self) -> dict:
        return {
            "object_id": int(self.object_id),
            "class_name": self.class_name,
            "side": self.side,
            "score": float(self.score),
            "width": float(self.width),
            "height": float(self.height),
            "depth": float(self.depth),
            "translation": np.asarray(self.translation).tolist(),
            "rotation": np.asarray(self.rotation).tolist(),
        }


# ---------------------------------------------------------------------------
# 输入 helper（仿 demo_serv.PointCloudHelper，但支持任意分辨率）
# ---------------------------------------------------------------------------
class SceneHelper:
    def __init__(self, all_points_num: int, intrinsics: np.ndarray,
                 img_h: int, img_w: int, device: str, hm_w: int = 80, hm_h: int = 45):
        self.all_points_num = all_points_num
        self.K = np.asarray(intrinsics, dtype=np.float64)
        self.img_h, self.img_w = img_h, img_w
        self.device = device
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]

        # 注意：和 demo_serv 一致，meshgrid 用 (img_h,img_w) 得到 (W,H) 形状
        ymap, xmap = np.meshgrid(np.arange(img_h), np.arange(img_w))
        self.points_x = torch.from_numpy((xmap - cx) / fx).float()
        self.points_y = torch.from_numpy((ymap - cy) / fy).float()

        # 80x45 网格，用于 feature_fusion 的 xyz maps
        ymap, xmap = np.meshgrid(np.arange(hm_h), np.arange(hm_w))
        factor_w = img_w / float(hm_w)
        factor_h = img_h / float(hm_h)
        self.points_x_ds = torch.from_numpy((xmap - cx / factor_w) / (fx / factor_w)).float()
        self.points_y_ds = torch.from_numpy((ymap - cy / factor_h) / (fy / factor_h)).float()

    def to_scene_points(self, rgbs: torch.Tensor, depths: torch.Tensor):
        """rgbs: (1,3,W,H), depths: (1,W,H) -> (1,N,6)。"""
        feature_len = 6
        points_all = -torch.ones((1, self.all_points_num, feature_len),
                                 dtype=torch.float32, device=self.device)
        masks = (depths > 0)
        cur_zs = depths / 1000.0
        cur_xs = self.points_x.to(self.device) * cur_zs
        cur_ys = self.points_y.to(self.device) * cur_zs
        points = torch.stack([cur_xs[0], cur_ys[0], cur_zs[0]], axis=-1)
        mask = masks[0]
        points = points[mask]
        colors = rgbs[0][:, mask].T
        if len(points) == 0:
            raise ValueError("no valid depth points")
        if len(points) >= self.all_points_num:
            idxs = np.random.choice(len(points), self.all_points_num, replace=False)
            points = points[idxs]
            colors = colors[idxs]
        else:
            # 小物体/小 mask：有放回补足，避免形状不匹配
            idxs = np.random.choice(len(points), self.all_points_num, replace=True)
            points = points[idxs]
            colors = colors[idxs]
        points_all[0] = torch.concat([points, colors], axis=1)
        return points_all

    def to_xyz_maps(self, depths: torch.Tensor):
        downsample_depths = F.interpolate(depths[:, None], size=(80, 45),
                                          mode="nearest").squeeze(1).to(self.device)
        cur_zs = downsample_depths / 1000.0
        cur_xs = self.points_x_ds.to(self.device) * cur_zs
        cur_ys = self.points_y_ds.to(self.device) * cur_zs
        xyzs = torch.stack([cur_xs, cur_ys, cur_zs], axis=-1)
        return xyzs.permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------
class HGGDObjectPipeline:
    def __init__(self, cfg: ObjectPipelineConfig):
        self.cfg = cfg
        if cfg.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("HGGDObjectPipeline 需要 CUDA；当前 torch.cuda.is_available()=False")
        self.device = cfg.device
        self.anchornet, self.localnet, self.anchors = self._load_models()

    def _load_models(self):
        from models.anchornet import AnchorGraspNet
        from models.localgraspnet import PointMultiGraspNet
        ckpt = torch.load(self.cfg.checkpoint_path, map_location="cpu")
        anchornet = AnchorGraspNet(in_dim=4, ratio=self.cfg.ratio,
                                   anchor_k=self.cfg.anchor_k).to(self.device)
        localnet = PointMultiGraspNet(info_size=3,
                                      k_cls=self.cfg.anchor_num ** 2).to(self.device)
        anchornet.load_state_dict(ckpt["anchor"])
        localnet.load_state_dict(ckpt["local"])
        anchornet.eval()
        localnet.eval()
        anchors = {"gamma": ckpt["gamma"], "beta": ckpt["beta"]}
        return anchornet, localnet, anchors

    # ------------------------------------------------------------------
    def _prepare_inputs(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray):
        """返回 (view_points, xyzs, x, loc_map,...)。"""
        cfg = self.cfg
        H, W = depth.shape
        if rgb.shape[:2] != (H, W):
            raise ValueError("rgb/depth shape mismatch")
        # 和 demo_serv 一样的转置约定
        # 注意：HGGD 的 demo_serv/cam_image.py 把 RGB 除以了 255；
        # 这里如果直接喂 0..255，heatmap 会几乎全 0，候选全灭。
        rgb_f = rgb.astype(np.float32)
        if float(rgb_f.max()) > 1.5:
            rgb_f = rgb_f / 255.0
        ori_rgb = torch.from_numpy(rgb_f).permute(2, 1, 0)[None].float().to(self.device)
        ori_depth = torch.from_numpy(depth.astype(np.int32)).T[None].float().to(self.device)

        helper = SceneHelper(cfg.all_points_num, K, H, W, self.device)
        view_points = helper.to_scene_points(ori_rgb, ori_depth)
        xyzs = helper.to_xyz_maps(ori_depth)

        rgb_in = F.interpolate(ori_rgb, (cfg.input_w, cfg.input_h))
        depth_in = F.interpolate(ori_depth[None], (cfg.input_w, cfg.input_h))[0]
        depth_in = depth_in / 1000.0
        depth_in = torch.clip((depth_in - depth_in.mean()), -1, 1)
        x = torch.concat([depth_in[None], rgb_in], 1).to(self.device)
        return view_points, xyzs, x, ori_depth, helper

    def _detect_2d_from_mask_grid(self, mask, cls_mask, theta_offset,
                                  depth_offset, width_offset, cfg):
        """单臂 dense 版本：物体 mask 内每个 cls 网格取一个中心。

        不使用 loc_map top-k；只使用第一网络的 cls_mask/offset。
        返回 RectGraspGroup，后续仍然走 data_process -> localnet。
        """
        from dataset.grasp import RectGraspGroup

        # cls_mask/offset 的空间尺寸，例如 (80,45)：
        # 第一空间轴是 u，第二是 v，不要写反。
        cls_u_dim, cls_v_dim = cls_mask.shape[-2], cls_mask.shape[-1]
        mask_cls = mask_to_heatmap(
            mask, cls_u_dim, cls_v_dim, mask.shape[0], mask.shape[1], dilate=0)
        cells = np.argwhere(mask_cls)  # (N,2)，顺序是 (u_cls, v_cls)
        if len(cells) == 0:
            return RectGraspGroup()
        if len(cells) > cfg.grid_center_max:
            # 只按 cls 分数保留前 grid_center_max 个，避免一次跑太多
            vals = np.array([float(cls_mask[:, int(u), int(v)].max())
                             for u, v in cells])
            keep = np.argsort(vals)[-cfg.grid_center_max:]
            cells = cells[keep]

        ratio = int(round(cfg.input_w / cls_u_dim))
        centers, thetas, widths, depths, scores = [], [], [], [], []
        for u_c, v_c in cells:
            u_c, v_c = int(u_c), int(v_c)
            cls_vec = cls_mask[:, u_c, v_c]
            anchor = int(np.argmax(cls_vec))
            da = float(theta_offset[anchor, u_c, v_c])
            # offset 的第一个维度是 anchor_k，必须和 theta 使用同一个 anchor。
            # 原实现取 [0,u,v] 会把所有中心都当成第 0 个角度 anchor 的深度/宽度。
            if depth_offset.ndim == 2:
                dz = float(depth_offset[u_c, v_c])
                dw = float(width_offset[u_c, v_c])
            else:
                dz = float(depth_offset[anchor, u_c, v_c])
                dw = float(width_offset[anchor, u_c, v_c])

            # 与 jit_detect_2d 完全相同的解码公式
            theta = (np.pi / cfg.anchor_k) * (anchor + da + 0.5) - np.pi / 2
            depth = dz * cfg.anchor_z * 2.0
            width = cfg.anchor_w * np.exp(dw)

            # 高分辨率中心：一个 cls 单元对应 ratio×ratio 个 loc_map 像素
            centers.append([u_c * ratio + ratio // 2,
                            v_c * ratio + ratio // 2])
            thetas.append(theta)
            widths.append(width)
            depths.append(depth)
            scores.append(float(cls_vec[anchor]))

        return RectGraspGroup(
            centers=np.asarray(centers, dtype=np.int64),
            heights=np.full((len(centers),), 25),
            widths=np.asarray(widths, dtype=float),
            depths=np.asarray(depths, dtype=float),
            scores=np.asarray(scores, dtype=float),
            thetas=np.asarray(thetas, dtype=float),
        )

    @torch.no_grad()
    def infer(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray,
              objects: Sequence[ObjectMask],
              object_points: Optional[Dict[int, np.ndarray]] = None,
              arm_mode: str = "single") -> dict:
        """对一个场景里的每个物体生成 6D 候选。

        arm_mode:
          "single": 单臂兜底，整张物体 heatmap 不切左右；
          "dual":   双臂模式，保留原来的左右切分，供 pair_object_candidates 使用。

        object_points: 可选，{object_id: (N,3)}；用于后续配对；不传则返回空。
        """
        cfg = self.cfg
        from dataset.evaluation import (anchor_output_process, collision_detect,
                                        detect_2d_grasp, detect_6d_grasp_multi)
        from dataset.pc_dataset_tools import data_process, feature_fusion

        set_hggd_intrinsics(K)
        view_points, xyzs, x, ori_depth, helper = self._prepare_inputs(rgb, depth, K)

        pred_2d, perpoint_features = self.anchornet(x)
        loc_map, cls_mask, theta_offset, height_offset, width_offset = \
            anchor_output_process(*pred_2d, sigma=cfg.sigma)

        # 特征融合只做一次
        points_all = feature_fusion(view_points[..., :3], perpoint_features, xyzs)
        points_all_flat = points_all.squeeze(0)

        # anchor_output_process 返回 numpy；转成 torch 方便 mask/左右切
        loc_map_t = torch.from_numpy(np.asarray(loc_map)).float().to(self.device)
        if loc_map_t.ndim == 2:
            loc_map_t = loc_map_t[None, None]
        elif loc_map_t.ndim == 3:
            loc_map_t = loc_map_t[None]
        hm_w, hm_h = loc_map_t.shape[-2], loc_map_t.shape[-1]
        print("[object_pipeline] loc_map", tuple(loc_map_t.shape),
              "min/max/sum", float(loc_map_t.min()), float(loc_map_t.max()),
              float(loc_map_t.sum()))
        out = {"objects": [], "candidates": []}

        for obj in objects:
            mask = np.asarray(obj.mask).astype(bool)
            if mask.sum() < cfg.min_object_pixels:
                out["objects"].append({
                    "object_id": obj.object_id, "class_name": obj.class_name,
                    "skipped": "too_small", "num_candidates": 0})
                continue

            mask_hm = mask_to_heatmap(mask, hm_w, hm_h, depth.shape[0], depth.shape[1],
                                      dilate=1)
            # 单臂模式不需要左右切分；只有双臂模式才计算物体中心 u_h。
            if arm_mode == "dual":
                u_h, v_h = center_to_heatmap(mask, hm_w, hm_h,
                                             depth.shape[0], depth.shape[1])
            else:
                u_h, v_h = None, None
            print("[object_pipeline] obj", obj.object_id, "mask_px", int(mask.sum()),
                  "mask_hm", tuple(mask_hm.shape), "sum", int(mask_hm.sum()),
                  "arm_mode", arm_mode, "center", (u_h, v_h))
            if mask_hm.sum() == 0:
                out["objects"].append({
                    "object_id": obj.object_id, "class_name": obj.class_name,
                    "skipped": "empty_heatmap_mask", "num_candidates": 0})
                continue
            loc_obj = loc_map_t * torch.from_numpy(mask_hm).float().to(self.device)[None, None]
            lm = loc_map_t[0, 0].detach().cpu().numpy()
            u_max, v_max = np.unravel_index(int(np.argmax(lm)), lm.shape)
            ys, xs = np.nonzero(mask)
            print("[object_pipeline] obj", obj.object_id,
                  "loc_map max_at", (int(u_max), int(v_max)),
                  "mask bbox u", (int(xs.min()), int(xs.max())),
                  "v", (int(ys.min()), int(ys.max())),
                  "loc_obj sum", float(loc_obj.sum()))

            obj_candidates: List[GraspCandidate] = []
            # 双臂：保留原来的左右切分，左右各自跑 2D/6D。
            # 单臂：整张物体 heatmap 只跑一次，不做左右切分。
            if arm_mode == "dual":
                side_specs = [
                    ("left", split_heatmap(loc_obj, u_h, "left")),
                    ("right", split_heatmap(loc_obj, u_h, "right")),
                ]
            elif arm_mode == "single":
                side_specs = [("all", loc_obj)]
            else:
                raise ValueError("arm_mode must be 'single' or 'dual'")

            for side, loc_side in side_specs:
                loc_side_np = loc_side[0, 0].detach().cpu().numpy()
                if arm_mode == "single" and cfg.single_center_mode == "mask_grid":
                    # 单臂 dense：物体 mask 内的 cls 网格，每格取 top-1 anchor。
                    rect = self._detect_2d_from_mask_grid(
                        mask, cls_mask, theta_offset, height_offset, width_offset, cfg)
                    print("[object_pipeline] obj", obj.object_id, "side", side,
                          "mask_grid cells", rect.size)
                else:
                    rect = detect_2d_grasp(
                        loc_side_np, cls_mask, theta_offset, height_offset, width_offset,
                        ratio=cfg.ratio, anchor_k=cfg.anchor_k, anchor_w=cfg.anchor_w,
                        anchor_z=cfg.anchor_z, mask_thre=cfg.heatmap_thres,
                        center_num=cfg.center_num, grid_size=cfg.grid_size,
                        grasp_nms=cfg.grasp_nms, rotation_num=cfg.rotation_num,
                        reduce="max")
                    print("[object_pipeline] obj", obj.object_id, "side", side,
                          "loc_side sum/max", float(loc_side.sum()), float(loc_side.max()),
                          "rect", rect.size)
                if rect.size == 0:
                    continue

                # 局部点云 / 6D
                rect_ggs = [rect]
                try:
                    pc_group, valid_centers = data_process(
                        points_all, ori_depth, rect_ggs, cfg.center_num,
                        cfg.group_num, (cfg.input_w, cfg.input_h),
                        min_points=cfg.min_points, is_training=False)
                except Exception as exc:
                    print("[object_pipeline] data_process failed:", exc)
                    continue
                print("[object_pipeline] obj", obj.object_id, "side", side,
                      "pc_group", tuple(pc_group.shape), "valid", len(valid_centers))
                if pc_group.shape[0] == 0:
                    continue

                rect = rect_ggs[0]
                g_thetas = rect.thetas[None]
                g_ws = rect.widths[None]
                g_ds = rect.depths[None]
                grasp_info = torch.from_numpy(
                    np.vstack([g_thetas, g_ws, g_ds]).T
                ).to(dtype=torch.float32, device=self.device)

                _, pred, offset = self.localnet(pc_group, grasp_info)
                _, pred_rect = detect_6d_grasp_multi(
                    rect, pred, offset, valid_centers,
                    (cfg.input_w, cfg.input_h), self.anchors, k=cfg.local_k)

                print("[object_pipeline] obj", obj.object_id, "side", side,
                      "pred_rect", pred_rect.size)
                if pred_rect.size == 0:
                    continue
                pred_grasp = pred_rect.to_6d_grasp_group(depth=0.02)
                pred_gg, _ = collision_detect(points_all_flat, pred_grasp,
                                              mode="graspnet")
                print("[object_pipeline] obj", obj.object_id, "side", side,
                      "collision_ok", len(pred_gg))
                if len(pred_gg) == 0:
                    continue
                pred_gg = pred_gg.nms()
                print("[object_pipeline] obj", obj.object_id, "side", side,
                      "nms", len(pred_gg))
                for g in pred_gg:
                    obj_candidates.append(GraspCandidate(
                        object_id=obj.object_id,
                        class_name=obj.class_name,
                        side=side,
                        translation=np.asarray(g.translation).copy(),
                        rotation=np.asarray(g.rotation).copy(),
                        width=float(g.width),
                        height=float(g.height),
                        depth=float(g.depth),
                        score=float(g.score),
                    ))

            out["objects"].append({
                "object_id": obj.object_id,
                "class_name": obj.class_name,
                "skipped": None,
                "num_candidates": len(obj_candidates),
                "center_heatmap": ([int(u_h), int(v_h)]
                                   if u_h is not None else None),
            })
            out["candidates"].extend([c.to_dict() for c in obj_candidates])

        return out


# ---------------------------------------------------------------------------
# 文件输入
# ---------------------------------------------------------------------------
def load_rgb_depth(rgb_path: str, depth_path: str) -> Tuple[np.ndarray, np.ndarray]:
    # HGGD demo_serv 走 cv_bridge bgr8；离线也用 BGR，保持一致
    import cv2
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None:
        raise ValueError("cannot read rgb/depth: %s %s" % (rgb_path, depth_path))
    return rgb, depth


def load_objects_npz(path: str) -> List[ObjectMask]:
    """masks.npz:
       masks:   (N,H,W) bool/uint8
       ids:     (N,) int
       classes: (N,) str, optional
    """
    d = np.load(path, allow_pickle=True)
    masks = d["masks"]
    ids = d["ids"] if "ids" in d else np.arange(len(masks))
    classes = d["classes"] if "classes" in d else np.array(["object"] * len(masks))
    out = []
    for i in range(len(masks)):
        out.append(ObjectMask(int(ids[i]), masks[i].astype(bool), str(classes[i])))
    return out
