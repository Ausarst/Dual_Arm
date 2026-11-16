"""HGGD 物体 heatmap 工具（纯 numpy/torch，不依赖 CUDA/cupoch）。

HGGD 内部坐标约定（与 demo_serv.py 一致）：
- loc_map 形状 (B,1,W_hm,H_hm)，第一空间轴是图像 u/width，第二是 v/height；
- 所以“左右切”切的是倒数第二维（u），不是最后一维；
- 原图 mask 是 (H,W)，转置成 (W,H) 后再映射到 heatmap。
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def mask_to_heatmap(mask: np.ndarray,
                    hm_w: int,
                    hm_h: int,
                    img_h: int,
                    img_w: int,
                    dilate: int = 1) -> np.ndarray:
    """把原图 mask (H,W) 映射到 loc_map 的 (hm_w,hm_h) 网格。

    用 max_pool 而不是最近邻，避免小物体/细结构被丢掉。
    """
    mask = np.asarray(mask).astype(np.float32)
    if mask.shape != (img_h, img_w):
        raise ValueError("mask shape %s != image (%d,%d)" % (mask.shape, img_h, img_w))

    m = torch.from_numpy(mask.T)[None, None]  # (H,W) -> (W,H)
    fw = img_w / float(hm_w)
    fh = img_h / float(hm_h)
    if abs(fw - round(fw)) < 1e-6 and abs(fh - round(fh)) < 1e-6:
        kw, kh = int(round(fw)), int(round(fh))
        m = F.max_pool2d(m, kernel_size=(kh, kw), stride=(kh, kw))
    else:
        m = F.interpolate(m, size=(hm_w, hm_h), mode="nearest")
    if dilate > 0:
        m = F.max_pool2d(m, kernel_size=3, stride=1, padding=dilate)
    return (m[0, 0].numpy() > 0.5)


def center_to_heatmap(mask: np.ndarray, hm_w: int, hm_h: int,
                      img_h: int, img_w: int) -> Tuple[int, int]:
    """物体 mask 的 2D 质心 -> loc_map 坐标 (u_h,v_h)。"""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("empty mask")
    u = float(xs.mean())
    v = float(ys.mean())
    u_h = int(round(u * hm_w / float(img_w)))
    v_h = int(round(v * hm_h / float(img_h)))
    u_h = int(np.clip(u_h, 1, hm_w - 2))
    v_h = int(np.clip(v_h, 1, hm_h - 2))
    return u_h, v_h


def split_heatmap(loc_map: torch.Tensor, u_h: int, side: str) -> torch.Tensor:
    """按 u 轴（倒数第二维）切 loc_map。

    loc_map: (B,1,W_hm,H_hm)
    side='left'  : 保留 u < u_h
    side='right' : 保留 u >= u_h
    """
    if side not in ("left", "right"):
        raise ValueError("side must be left/right")
    out = loc_map.clone()
    if side == "left":
        out[..., u_h:, :] = 0
    else:
        out[..., :u_h, :] = 0
    return out


def concat_rect_groups(groups: Sequence):
    """把多个 RectGraspGroup 合并；只依赖 dataset.grasp 的纯数据类。"""
    groups = [g for g in groups if g is not None and g.size > 0]
    from dataset.grasp import RectGraspGroup
    if not groups:
        return RectGraspGroup()
    centers = np.concatenate([g.centers for g in groups], axis=0)
    heights = np.concatenate([g.heights for g in groups], axis=0)
    widths = np.concatenate([g.widths for g in groups], axis=0)
    depths = np.concatenate([g.depths for g in groups], axis=0)
    scores = np.concatenate([g.scores for g in groups], axis=0)
    thetas = np.concatenate([g.thetas for g in groups], axis=0)
    betas = np.concatenate([g.betas for g in groups], axis=0)
    gammas = np.concatenate([g.gammas for g in groups], axis=0)
    object_ids = np.concatenate([g.object_ids for g in groups], axis=0)
    return RectGraspGroup(centers=centers, heights=heights, widths=widths,
                          depths=depths, scores=scores, thetas=thetas,
                          betas=betas, gammas=gammas, object_ids=object_ids)
