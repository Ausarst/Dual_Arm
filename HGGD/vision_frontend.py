#!/usr/bin/env python3
"""YOLO 检测 + SAM/SAM2 分割，输出 HGGD object_pipeline 需要的 masks.npz。

依赖（不在 HGGD 的 torch 环境里也能单独跑）：
    pip install ultralytics
    # SAM2 权重可以用 ultralytics 的 sam2.1_b.pt，或 sam_b.pt

用法：
    python vision_frontend.py --rgb color.png \
        --classes cup bottle bowl box \
        --yolo yolov8s-world.pt --sam sam2.1_b.pt \
        --out masks.npz

输出：
    masks:   (N,H,W) uint8
    ids:     (N,)
    classes: (N,)
    scores:  (N,)
    boxes:   (N,4)
"""

import argparse
import json
import os

import cv2
import numpy as np


def detect_and_segment(rgb_bgr, classes, yolo_path, sam_path,
                       conf=0.25, device="cuda"):
    from ultralytics import YOLO, SAM

    yolo = YOLO(yolo_path)
    try:
        yolo.set_classes(list(classes))
    except Exception:
        # 普通 YOLOv8 没有 set_classes；用它的 COCO 类别
        pass
    det = yolo.predict(rgb_bgr, conf=conf, device=device, verbose=False)[0]

    sam = SAM(sam_path)
    H, W = rgb_bgr.shape[:2]
    out = []
    if det.boxes is None:
        return out
    for i, box in enumerate(det.boxes):
        xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
        cls_id = int(box.cls[0].item())
        cls_name = det.names.get(cls_id, str(cls_id))
        score = float(box.conf[0].item())
        try:
            sam_res = sam(rgb_bgr, bboxes=[xyxy], verbose=False)
            m = sam_res[0].masks
            if m is None or m.data is None or len(m.data) == 0:
                continue
            mask = np.squeeze(m.data[0].detach().cpu().numpy())
            # Ultralytics SAM 的 mask 可能是 bool，cv2.resize 不接受 bool
            mask = mask.astype(np.uint8)
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 0).astype(np.uint8)
        except Exception as exc:
            print("[vision_frontend] SAM failed for box %s: %s" % (xyxy, exc))
            continue
        if mask.sum() < 30:
            continue
        out.append({
            # 1-based：0 留给 object_id_mask 背景，保证图上标签 = 服务 id。
            "id": i + 1,
            "class": cls_name,
            "score": score,
            "box": xyxy,
            "mask": mask,
        })
    return out


def _mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union + 1e-9)


def merge_amg_masks(rgb_bgr, objects, sam2_config, sam2_checkpoint,
                    device="cuda", min_area=100, iou_thr=0.5):
    """用 SAM2 AMG 的无标签 mask 兜底，和 YOLO mask 去重合并。

    需要官方 sam2 包：
        pip install git+https://github.com/facebookresearch/sam2.git
    """
    try:
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    except Exception as exc:
        print("[vision_frontend] sam2 AMG unavailable: %s" % exc)
        return objects
    try:
        model = build_sam2(sam2_config, sam2_checkpoint, device=device)
        gen = SAM2AutomaticMaskGenerator(
            model, points_per_side=32, pred_iou_thresh=0.8,
            stability_score_thresh=0.9, min_mask_region_area=min_area)
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        masks = gen.generate(rgb)
    except Exception as exc:
        print("[vision_frontend] SAM2 AMG failed: %s" % exc)
        return objects

    H, W = rgb_bgr.shape[:2]
    for m in masks:
        mask = np.asarray(m["segmentation"]).astype(np.uint8)
        if mask.shape != (H, W):
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
        if int(mask.sum()) < min_area:
            continue
        # 和已有 mask 去重：IoU 高则跳过
        if any(_mask_iou(mask.astype(bool), o["mask"].astype(bool)) > iou_thr
               for o in objects):
            continue
        x, y, w, h = m["bbox"]
        objects.append({
            "id": len(objects) + 1,
            "class": "unknown",
            "score": float(m.get("predicted_iou", 1.0)),
            "box": [x, y, x + w, y + h],
            "mask": mask,
        })
    return objects


def _object_color(idx):
    # 固定 HSV 色环，避免每帧颜色乱跳
    h = int((idx * 47) % 180)
    hsv = np.uint8([[[h, 220, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_objects(rgb_bgr, objects, alpha=0.45):
    """在原图上画 SAM mask + YOLO box/class/score，返回 BGR 图。"""
    vis = rgb_bgr.copy()
    H, W = vis.shape[:2]
    for i, o in enumerate(objects):
        mask = np.asarray(o["mask"]).astype(bool)
        if mask.shape != (H, W):
            mask = cv2.resize(mask.astype(np.uint8), (W, H),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        color = _object_color(i)
        overlay = np.zeros_like(vis)
        overlay[mask] = color
        vis[mask] = ((1.0 - alpha) * vis[mask] + alpha * overlay[mask]).astype(np.uint8)

        # mask 轮廓
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, color, 2)

        # YOLO box + 标签
        x0, y0, x1, y1 = [int(v) for v in o["box"]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
        label = "%d:%s %.2f" % (int(o.get("id", i)), str(o.get("class", "object")),
                                float(o.get("score", 1.0)))
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(0, y0 - th - 6)
        cv2.rectangle(vis, (x0, ty), (x0 + tw + 8, ty + th + 6), color, -1)
        cv2.putText(vis, label, (x0 + 4, ty + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return vis


def save_masks(objects, path):
    if not objects:
        np.savez_compressed(path, masks=np.zeros((0, 1, 1), np.uint8),
                            ids=np.zeros((0,), int),
                            classes=np.array([], dtype=object),
                            scores=np.zeros((0,), float),
                            boxes=np.zeros((0, 4), float))
        return
    masks = np.stack([o["mask"] for o in objects], 0).astype(np.uint8)
    ids = np.array([o["id"] for o in objects], int)
    classes = np.array([o["class"] for o in objects], dtype=object)
    scores = np.array([o["score"] for o in objects], float)
    boxes = np.stack([o["box"] for o in objects], 0).astype(float)
    np.savez_compressed(path, masks=masks, ids=ids, classes=classes,
                        scores=scores, boxes=boxes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--yolo", default="yolov8s-world.pt")
    ap.add_argument("--sam", default="sam_b.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="masks.npz")
    ap.add_argument("--vis", default=None)
    ap.add_argument("--amg", action="store_true", help="用 SAM2 AMG 兜底未知物体")
    ap.add_argument("--sam2-config", default="sam2_hiera_small.yaml")
    ap.add_argument("--sam2-checkpoint", default=None)
    args = ap.parse_args()

    rgb = cv2.imread(args.rgb)
    if rgb is None:
        raise SystemExit("cannot read %s" % args.rgb)
    objects = detect_and_segment(rgb, args.classes, args.yolo, args.sam,
                                 conf=args.conf, device=args.device)
    if args.amg and args.sam2_checkpoint:
        objects = merge_amg_masks(rgb, objects, args.sam2_config,
                                  args.sam2_checkpoint, device=args.device)
    save_masks(objects, args.out)

    if args.vis:
        vis = draw_objects(rgb, objects)
        cv2.imwrite(args.vis, vis)
        print("vis -> %s" % args.vis)

    print("objects=%d -> %s" % (len(objects), args.out))
    print(json.dumps([
        {"id": o["id"], "class": o["class"], "score": o["score"],
         "area": int(o["mask"].sum())} for o in objects
    ], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
