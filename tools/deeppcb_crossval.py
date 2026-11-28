"""Cross-dataset generalization check on DeepPCB (表 4-9：只测不训).

DeepPCB (https://github.com/tangsanli5201/DeepPCB) ships 1,500 aligned 640x640
``<id>_test.jpg`` / ``<id>_temp.jpg`` pairs; each ``<id>.txt`` lists defects as
``x1,y1,x2,y2,type`` with

    1 open   2 short   3 mousebite   4 spur   5 copper   6 pin-hole

Our six PKU classes are

    0 missing_hole  1 mouse_bite  2 open_circuit  3 short  4 spur  5 spurious_copper

so the mapping is a pure rename: 1->2, 2->3, 3->1, 4->4, 5->5, 6->0. Nothing is
trained here — the PKU-trained weights are simply evaluated on DeepPCB ground truth,
which is what makes the table a *generalization* measurement.

Usage:
    python tools\\deeppcb_crossval.py --convert          # 只转换数据
    python tools\\deeppcb_crossval.py --val              # 转换 + 评测
    python tools\\deeppcb_crossval.py --val --weights 03_training\\weights\\baseline.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "02_data" / "raw"
OUT = ROOT / "02_data" / "processed" / "deeppcb_yolo"
LOGS = ROOT / "03_training" / "logs"

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        pass

# DeepPCB type -> our class index (0-based), see module docstring
TYPE_MAP = {1: 2, 2: 3, 3: 1, 4: 4, 5: 5, 6: 0}
NAMES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]


def find_pairs(root: Path) -> list[tuple[Path, Path]]:
    """(test_image, annotation_txt) pairs.

    DeepPCB keeps them apart: images live in ``groupXXXXX/<n>/<n>NNN_test.jpg`` while the
    annotations live in the sibling ``groupXXXXX/<n>_not/<n>NNN.txt`` (the README does not
    mention the ``_not`` suffix, which is why the naive same-directory lookup finds nothing).
    """
    pairs: list[tuple[Path, Path]] = []
    for img in sorted(root.rglob("*_test.jpg")):
        stem = img.name.replace("_test.jpg", "")
        cands = [
            img.parent.parent / (img.parent.name + "_not") / f"{stem}.txt",
            img.with_name(f"{stem}.txt"),
        ]
        for ann in cands:
            if ann.is_file():
                pairs.append((img, ann))
                break
    return pairs


def convert(src: Path) -> int:
    pairs = find_pairs(src)
    if not pairs:
        print(f"[FATAL] {src} 下没找到 *_test.jpg + 同名 .txt 配对")
        return 2

    img_dir = OUT / "images" / "val"
    lab_dir = OUT / "labels" / "val"
    if OUT.exists():
        shutil.rmtree(OUT)
    img_dir.mkdir(parents=True)
    lab_dir.mkdir(parents=True)

    n_box = 0
    n_bad = 0
    per_cls = {i: 0 for i in range(6)}
    for img, ann in pairs:
        lines: list[str] = []
        for raw in ann.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            # README says "x1,y1,x2,y2,type" but the shipped files are space-separated
            parts = [p for p in raw.replace(",", " ").split() if p]
            if len(parts) < 5:
                n_bad += 1
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in parts[:4])
                t = int(float(parts[4]))
            except ValueError:
                n_bad += 1
                continue
            if t not in TYPE_MAP:
                n_bad += 1
                continue
            cls = TYPE_MAP[t]
            # DeepPCB boxes are absolute pixels in the 640x640 crop
            w, h = img_w_h(img)
            xc = max(0.0, min(1.0, (x1 + x2) / 2.0 / w))
            yc = max(0.0, min(1.0, (y1 + y2) / 2.0 / h))
            bw = max(0.0, min(1.0, abs(x2 - x1) / w))
            bh = max(0.0, min(1.0, abs(y2 - y1) / h))
            if bw <= 0 or bh <= 0:
                n_bad += 1
                continue
            lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            per_cls[cls] += 1
            n_box += 1
        if lines:
            shutil.copyfile(img, img_dir / img.name)
            (lab_dir / (img.stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")

    yaml_path = OUT / "data.yaml"
    yaml_path.write_text(
        "\n".join([
            f"path: {OUT.as_posix()}",
            "train: images/val",   # 不训练，train 指向同一批，仅为让 ultralytics 接受
            "val: images/val",
            "nc: 6",
            "names:",
            *[f"  {i}: {n}" for i, n in enumerate(NAMES)],
            "",
        ]),
        encoding="utf-8",
    )
    print(f"转换完成：{len(pairs)} 对图像，{n_box} 个框，非法行 {n_bad}")
    print("类别分布：" + "，".join(f"{NAMES[i]}={per_cls[i]}" for i in range(6)))
    print(f"data.yaml : {yaml_path}")
    return 0


_W_H: dict[Path, tuple[int, int]] = {}


def img_w_h(img: Path) -> tuple[int, int]:
    """Cached (width, height); DeepPCB crops are 640x640 but do not assume it."""
    if img not in _W_H:
        from PIL import Image  # noqa: PLC0415

        with Image.open(img) as im:
            _W_H[img] = im.size
    return _W_H[img]


def run_val(weights: Path, imgsz: int) -> int:
    yaml_path = OUT / "data.yaml"
    if not yaml_path.is_file():
        print("[FATAL] 还没转换数据，先跑 --convert")
        return 2
    if not weights.is_file():
        print(f"[FATAL] 权重不存在：{weights}")
        return 2

    from ultralytics import YOLO  # noqa: PLC0415

    print(f"评测：{weights.name} 在 {yaml_path.parent.name} 上（imgsz={imgsz}，零样本）")
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(yaml_path), imgsz=imgsz, conf=0.001, iou=0.6, verbose=False,
        project=str(LOGS / "runs"), name="deeppcb", exist_ok=True,
    )
    box = metrics.box
    names = metrics.names if isinstance(metrics.names, dict) else dict(enumerate(metrics.names))
    # box.ap50 is a numpy array: never use `or []` on it (truth value is ambiguous)
    ap50 = getattr(box, "ap50", None)
    per_cls = {
        names.get(i, str(i)): round(float(v), 4)
        for i, v in enumerate(ap50 if ap50 is not None else [])
    }
    ntc = getattr(metrics, "nt_per_class", None)
    instances = int(sum(float(v) for v in ntc)) if ntc is not None else 0

    # 低阈值抽样：区分「模型检不出」和「检出了但位置/类别全错」——前者是域差异，后者是标注差异
    all_img = sorted((OUT / "images" / "val").glob("*.jpg"))
    step = max(1, len(all_img) // 200)
    sample = all_img[::step][:200]
    n_box, max_conf = 0, 0.0
    for p in sample:
        r = model.predict(str(p), imgsz=imgsz, conf=0.01, verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            n_box += len(r.boxes)
            max_conf = max(max_conf, float(r.boxes.conf.max()))
    print(f"低阈值抽样：{len(sample)} 张，conf>=0.01 共 {n_box} 个框，最高置信度 {max_conf:.3f}")

    report = {
        "dataset": "DeepPCB (zero-shot, no training)",
        "weights": weights.name,
        "weights_size": weights.stat().st_size,
        "imgsz": imgsz,
        "images": len(list((OUT / "images" / "val").glob("*.jpg"))),
        "instances": instances,
        "mAP50": round(float(box.map50), 8),
        "mAP50-95": round(float(box.map), 8),
        "precision": round(float(box.mp), 6),
        "recall": round(float(box.mr), 6),
        "ap50_per_class": per_cls,
        "lowconf_sample": {
            "images": len(sample),
            "boxes_at_conf_0.01": n_box,
            "max_conf": round(max_conf, 3),
        },
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    out = LOGS / "crossval_deeppcb.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"mAP50 = {report['mAP50']:.4f}　mAP50-95 = {report['mAP50-95']:.4f}　"
          f"P = {report['precision']:.4f}　R = {report['recall']:.4f}　图片 {report['images']}")
    print(f"报告：{out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepPCB 跨数据集零样本评测（表 4-9）")
    ap.add_argument("--src", default="", help="DeepPCB 解压目录；留空则自动在 02_data/raw 下找")
    ap.add_argument("--convert", action="store_true")
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--weights", default=str(ROOT / "03_training" / "weights" / "baseline.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    src = Path(args.src) if args.src else None
    if src is None or not src.is_dir():
        cands = [p for p in RAW.glob("*") if p.is_dir() and any(p.rglob("*_test.jpg"))]
        if not cands:
            print(f"[FATAL] {RAW} 下没有 DeepPCB 解压目录")
            return 2
        src = cands[0]

    if args.convert or args.val:
        code = convert(src)
        if code != 0 or not args.val:
            return code
    return run_val(Path(args.weights), args.imgsz)


if __name__ == "__main__":
    sys.exit(main())