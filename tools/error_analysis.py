"""用最终权重做一次错误分析，为论文 4.4.5/4.4.6 提供可引用的证据。

输出 `03_training/logs/error_analysis.json`：
- 每类 AP50 / AP50-95 / 实例数
- 漏检（FN）按类别与目标尺寸分桶
- 误检（FP）中「背景误检」与「类别互混」的占比
- 最容易互混的类别对（GT 类 -> 预测类）
- 挑好的样例图片清单（成功 / 漏检 / 误检），供图 4-6 选图

跑法：
    python tools\\error_analysis.py
    python tools\\error_analysis.py --weights 03_training/weights/baseline.pt --conf 0.25
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "03_training" / "weights" / "baseline.pt"
DEFAULT_DATA = ROOT / "02_data" / "processed" / "pku_yolo" / "data.yaml"
DEFAULT_OUT = ROOT / "03_training" / "logs" / "error_analysis.json"

SMALL_AREA = 32 * 32      # 与论文里「小目标」口径一致：边长的 1/20 以内视作小目标


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4)  b: (M,4) -> (N,M) 的 IoU 矩阵。"""
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def load_labels(label_path: Path, w: int, h: int) -> np.ndarray:
    """读 YOLO 标签为 (N,5)：[cls, x1, y1, x2, y2]（像素、xyxy）。"""
    rows = []
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c = int(float(parts[0]))
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            rows.append([
                c,
                (cx - bw / 2) * w, (cy - bh / 2) * h,
                (cx + bw / 2) * w, (cy + bh / 2) * h,
            ])
    return np.asarray(rows, dtype=float).reshape(-1, 5)


def analyse(weights: Path, data_yaml: Path, conf: float, out: Path, split: str) -> int:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = [model.names[i] for i in sorted(model.names)]

    val = model.val(data=str(data_yaml), split=split, conf=conf, iou=0.6, plots=False, verbose=False)
    per_class = []
    for cls_id, ap50, ap in zip(val.box.ap_class_index, val.box.ap50, val.box.ap):
        per_class.append({
            "id": int(cls_id), "name": model.names[int(cls_id)],
            "ap50": float(ap50), "ap50_95": float(ap),
        })

    # 逐图匹配预测与标注
    root = data_yaml.parent
    img_dir = root / "images" / split
    lbl_dir = root / "labels" / split
    imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))

    fn_by_class: Counter = Counter()
    fn_small: Counter = Counter()
    fp_by_class: Counter = Counter()
    fp_confusion: Counter = Counter()      # (gt_name, pred_name) -> n
    fp_background = 0
    fp_duplicate = 0
    n_gt = n_pred = n_tp = 0
    # 混淆矩阵：行 = 真值类别，列 = 预测类别，最后一行/列表示背景
    n_cls = len(names)
    cm = np.zeros((n_cls + 1, n_cls + 1), dtype=int)
    samples: dict[str, list[dict]] = {"tp": [], "fn": [], "fp": []}

    import cv2  # ultralytics 依赖里已有

    for p in imgs:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = load_labels(lbl_dir / (p.stem + ".txt"), w, h)
        res = model.predict(img, conf=conf, verbose=False)[0]
        if res.boxes is not None and len(res.boxes):
            pb = res.boxes.xyxy.cpu().numpy()
            pc = res.boxes.cls.cpu().numpy().astype(int)
            ps = res.boxes.conf.cpu().numpy()
        else:
            pb = np.zeros((0, 4)); pc = np.zeros(0, int); ps = np.zeros(0)
        n_gt += len(gt); n_pred += len(pb)

        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        if len(gt) and len(pb):
            iou = iou_xyxy(gt[:, 1:5], pb)
            pairs = sorted(
                ((iou[i, j], i, j) for i in range(len(gt)) for j in range(len(pb)) if iou[i, j] >= 0.5),
                reverse=True,
            )
            for _v, i, j in pairs:
                if i in matched_gt or j in matched_pred:
                    continue
                matched_gt.add(i); matched_pred.add(j)
                n_tp += 1
                cm[int(gt[i, 0]), int(pc[j])] += 1
                if int(gt[i, 0]) != int(pc[j]):
                    fp_confusion[(names[int(gt[i, 0])], names[int(pc[j])])] += 1

        # 漏检
        for i in range(len(gt)):
            if i in matched_gt:
                continue
            cname = names[int(gt[i, 0])]
            fn_by_class[cname] += 1
            cm[int(gt[i, 0]), n_cls] += 1
            area = (gt[i, 3] - gt[i, 1]) * (gt[i, 4] - gt[i, 2])
            if area <= SMALL_AREA:
                fn_small[cname] += 1
            if len(samples["fn"]) < 40:
                samples["fn"].append({"image": p.name, "cls": cname, "area": float(area)})

        # 误检
        for j in range(len(pb)):
            if j in matched_pred:
                continue
            cname = names[int(pc[j])]
            fp_by_class[cname] += 1
            cm[n_cls, int(pc[j])] += 1
            # 与任意 GT 有重叠但类别不同 -> 类别互混；完全无重叠 -> 背景误检
            conf_pair = None
            if len(gt):
                iou = iou_xyxy(pb[j:j + 1], gt[:, 1:5])[0]
                k = int(iou.argmax())
                if iou[k] >= 0.1:
                    gt_name = names[int(gt[k, 0])]
                    # 同类重叠 = 重复框（同一个目标被检出两次），不算类别互混
                    if gt_name == cname:
                        fp_duplicate += 1
                        conf_pair = None
                    else:
                        conf_pair = (gt_name, cname)
            if conf_pair:
                fp_confusion[conf_pair] += 1
            else:
                fp_background += 1
            if len(samples["fp"]) < 40:
                samples["fp"].append({"image": p.name, "cls": cname, "conf": float(ps[j])})

        if len(samples["tp"]) < 20 and matched_gt:
            samples["tp"].append({"image": p.name, "n_gt": int(len(gt)), "n_matched": len(matched_gt)})

    total_fn = sum(fn_by_class.values())
    # 逐类的准确率/召回率（conf 阈值下，IoU 0.5），用于第 4 章正文引用
    cm_per_class = {}
    for c in range(n_cls):
        tp = int(cm[c, c])
        denom_r = int(cm[c, :].sum())
        denom_p = int(cm[:, c].sum())
        cm_per_class[names[c]] = {
            "tp": tp,
            "recall": round(tp / denom_r, 4) if denom_r else None,
            "precision": round(tp / denom_p, 4) if denom_p else None,
        }
    report = {
        "weights": str(weights),
        "split": split,
        "conf": conf,
        "images": len(imgs),
        "overall": {
            "instances_gt": n_gt, "predictions": n_pred, "true_positive_iou50": n_tp,
            "mAP50": float(val.box.map50), "mAP50_95": float(val.box.map),
            "precision": float(val.box.mp), "recall": float(val.box.mr),
            "recall_est": round(n_tp / max(n_gt, 1), 4),
        },
        "per_class": per_class,
        "fn_by_class": dict(fn_by_class.most_common()),
        "fn_small_by_class": dict(fn_small.most_common()),
        "fn_total": total_fn,
        "fn_small_share": round(sum(fn_small.values()) / max(total_fn, 1), 4),
        "fp_by_class": dict(fp_by_class.most_common()),
        "fp_background": fp_background,
        "fp_duplicate_same_class": fp_duplicate,
        "fp_confusion_top": [
            {"gt": a, "pred": b, "n": n} for (a, b), n in fp_confusion.most_common(10)
        ],
        "confusion": {
            "labels": list(names) + ["background"],
            "matrix": cm.tolist(),
            "per_class": cm_per_class,
        },
        "samples": samples,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] {out}")
    print(f"     mAP50 {report['overall']['mAP50']:.4f}  mAP50-95 {report['overall']['mAP50_95']:.4f}")
    print(f"     漏检 {total_fn} 个，其中 {report['fn_small_share'] * 100:.1f}% 是小目标")
    print(f"     背景误检 {fp_background} 个")
    for code, n in list(report["fn_by_class"].items())[:3]:
        print(f"     漏检最多：{code} {n}")
    for item in report["fp_confusion_top"][:3]:
        print(f"     互混：{item['gt']} -> {item['pred']} × {item['n']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="错误分析：漏检/误检/互混统计")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--split", default="val")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    weights = Path(args.weights)
    if not weights.is_file():
        print(f"[FATAL] 权重不存在：{weights}")
        return 2
    return analyse(weights, Path(args.data), args.conf, Path(args.out), args.split)


if __name__ == "__main__":
    sys.exit(main())