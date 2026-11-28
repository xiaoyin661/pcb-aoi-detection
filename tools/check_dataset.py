# -*- coding: utf-8 -*-
"""YOLO 数据集"体检"脚本。

拿到数据集后先跑这个，它会告诉你：
  1. 有多少张图、多少个标注文件、有没有对不上的
  2. 每类缺陷各有多少个框（判断类别是否严重不均衡）
  3. 标注框的大小分布（验证"小目标"这个说法是否成立）
  4. 图像分辨率分布
  5. 有没有越界、格式错误、空标签等脏数据

结果同时打印到屏幕、写成 Markdown 报告，可以直接当"数据集说明文档"用。

用法（在项目根目录 D:\\graduation_design 下）：
    .venv\\Scripts\\python.exe tools\\check_dataset.py 02_data\\raw\\PKU-Market-PCB
    .venv\\Scripts\\python.exe tools\\check_dataset.py 02_data\\processed --report 02_data\\reports\\体检.md
"""

import argparse
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(root: Path):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)


def find_label_for(img: Path, root: Path, label_roots):
    """给一张图找对应的 YOLO 标签文件，找得到就返回，否则 None。"""
    stem = img.stem
    try:
        rel = img.relative_to(root)
    except ValueError:
        rel = Path(img.name)
    parts = list(rel.parts)

    candidates = []
    # 1) 同名 .txt，就在图片旁边
    candidates.append(img.with_suffix(".txt"))

    # 2) images/ -> labels/ 平行替换（YOLO 标准布局）
    #    images/train/a.jpg  ->  labels/train/a.txt
    if parts and parts[0].lower() == "images":
        tail = Path(*parts[1:]).with_suffix(".txt")
        candidates.append(root / "labels" / tail)
        for lr in label_roots:
            candidates.append(lr / tail)

    # 3) 其他常见布局兜底
    for lr in label_roots:
        candidates.append(lr / rel.with_suffix(".txt"))
        candidates.append(lr / (stem + ".txt"))
    for c in candidates:
        if c.exists():
            return c
    return None


def image_size(path: Path):
    """读图片宽高。优先用 Pillow，没有就用标准库兜底（只支持部分格式）。"""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        pass
    try:
        import struct
        with open(path, "rb") as f:
            head = f.read(26)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", head[16:24])
            return w, h
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="数据集目录")
    ap.add_argument("--report", default=None, help="报告输出路径(.md)")
    ap.add_argument("--names", nargs="*", default=None,
                    help="类别名，按 id 顺序，例如 missing_hole mouse_bite ...")
    args = ap.parse_args()

    root = Path(args.dataset).resolve()
    if not root.is_dir():
        print("[X] 目录不存在:", root)
        return 1

    print("扫描目录:", root)
    images = collect_images(root)
    if not images:
        print("[X] 没找到任何图片文件")
        return 1

    # 找可能的 labels 目录
    label_roots = [p for p in root.rglob("labels") if p.is_dir()]
    label_roots += [p for p in root.rglob("*") if p.is_dir() and p.name.lower() in ("annotations", "yolo")]

    cls_count = Counter()
    cls_files = defaultdict(set)
    areas = []
    boxes_per_img = []
    missing_labels, empty_labels, bad_lines = [], [], []
    sizes = Counter()
    split_counter = Counter()

    for img in images:
        # 统计属于哪个 split（train/val/test）
        parts = [p.lower() for p in img.parts]
        split = "unknown"
        for s in ("train", "val", "test", "valid"):
            if s in parts:
                split = "val" if s == "valid" else s
                break
        split_counter[split] += 1

        lbl = find_label_for(img, root, label_roots)
        if lbl is None:
            missing_labels.append(img)
            continue
        lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if not lines:
            empty_labels.append(lbl)
            continue
        n = 0
        for ln in lines:
            parts2 = ln.split()
            if len(parts2) < 5:
                bad_lines.append((lbl, ln))
                continue
            try:
                cid = int(float(parts2[0]))
                _, _, w, h = (float(x) for x in parts2[1:5])
            except ValueError:
                bad_lines.append((lbl, ln))
                continue
            if not (0 <= w <= 1.01 and 0 <= h <= 1.01):
                bad_lines.append((lbl, ln))
                continue
            cls_count[cid] += 1
            cls_files[cid].add(str(lbl))
            areas.append(w * h)
            n += 1
        boxes_per_img.append(n)

        sz = image_size(img)
        if sz:
            sizes[sz] += 1

    # ---------- 输出 ----------
    total_boxes = sum(cls_count.values())
    names = list(args.names) if args.names else []
    if not names:
        # 没给 --names 就试着从 data.yaml 读，省得每次手敲六个别名
        for cand in (root / "data.yaml", root.parent / "data.yaml"):
            if not cand.exists():
                continue
            try:
                import yaml
                cfg = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
                nm = cfg.get("names")
                if isinstance(nm, dict):
                    names = [str(nm[k]) for k in sorted(nm)]
                elif isinstance(nm, list):
                    names = [str(x) for x in nm]
            except Exception:
                names = []
            if names:
                print("类别名取自:", cand)
                break
    def cname(i):
        return names[i] if i < len(names) else "class_%d" % i

    def pct(a, b):
        return "%.1f%%" % (100.0 * a / b) if b else "-"

    L = []
    def out(s=""):
        print(s)
        L.append(s)

    out("=" * 68)
    out("数据集体检报告")
    out("生成时间: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    out("目录    : " + str(root))
    out("=" * 68)
    out()
    out("## 1. 总体规模")
    out()
    out("| 项目 | 数量 |")
    out("| --- | --- |")
    out("| 图像文件 | %d |" % len(images))
    out("| 标注框总数 | %d |" % total_boxes)
    out("| 类别数 | %d |" % len(cls_count))
    out("| 平均每图框数 | %.2f |" % (total_boxes / len(images) if images else 0))
    out()
    out("按 train/val/test 分布：")
    out()
    out("| split | 图片数 |")
    out("| --- | --- |")
    for k, v in sorted(split_counter.items()):
        out("| %s | %d |" % (k, v))
    out()

    out("## 2. 类别分布（判断是否严重不均衡）")
    out()
    out("| 类别ID | 类别名 | 标注框数 | 占比 | 涉及图片数 |")
    out("| --- | --- | --- | --- | --- |")
    for cid in sorted(cls_count):
        out("| %d | %s | %d | %s | %d |" % (
            cid, cname(cid), cls_count[cid], pct(cls_count[cid], total_boxes), len(cls_files[cid])))
    out()
    if cls_count:
        mx, mn = max(cls_count.values()), min(cls_count.values())
        out("最多类 : %d 个框" % mx)
        out("最少类 : %d 个框" % mn)
        if mn and mx / mn >= 3:
            out("**警告：类别不均衡比 %.1f:1，超过 3:1，训练时可能出现少数类学不好。**" % (mx / mn))
            out("对策：数据增强、复制少数类、调整类别权重，或与导师商量合并/删除过少类别。")
        else:
            out("类别相对均衡（最大/最小 = %.1f:1），可以正常训练。" % (mx / mn if mn else 0))
    out()

    out("## 3. 目标尺寸分布（验证“小目标”说法）")
    out()
    if areas:
        areas.sort()
        def q(p):
            return areas[min(int(len(areas) * p), len(areas) - 1)]
        out("按标注框面积占全图比例统计：")
        out()
        out("| 分位 | 面积占比 | 折算边长占比 |")
        out("| --- | --- | --- |")
        for label, p in (("最小", 0.0), ("25%", 0.25), ("中位数", 0.5), ("75%", 0.75), ("最大", 1.0)):
            a = areas[min(int(len(areas) * p), len(areas) - 1)]
            out("| %s | %.5f | %.3f |" % (label, a, a ** 0.5))
        out()
        small = sum(1 for a in areas if a ** 0.5 < 0.05)
        out("边长占比 < 5%% 的框（典型小目标）: %d 个，占 %s" % (small, pct(small, len(areas))))
        out()
        if small / len(areas) > 0.5:
            out("**验证成立：超过一半是微小目标，确实是小目标检测问题。**")
            out("论文里可以据此说明为什么需要提高输入尺寸或使用 P2 小目标检测层。")
        else:
            out("小目标占比不高，属于常规目标检测难度。")
    out()

    out("## 4. 图像分辨率")
    out()
    out("| 分辨率 | 图片数 | 占比 |")
    out("| --- | --- | --- |")
    for sz, n in sizes.most_common(10):
        out("| %dx%d | %d | %s |" % (sz[0], sz[1], n, pct(n, len(images))))
    if len(sizes) > 10:
        out("| ……（其余 %d 种） | | |" % (len(sizes) - 10))
    out()

    out("## 5. 数据质量问题")
    out()
    out("| 问题 | 数量 | 是否阻塞训练 |")
    out("| --- | --- | --- |")
    out("| 有图无标签 | %d | %s |" % (len(missing_labels),
                              "**会报错，必须处理**" if missing_labels else "无"))
    out("| 空标签文件（纯背景图） | %d | 可以保留，算负样本 |" % len(empty_labels))
    out("| 格式错误/越界的行 | %d | %s |" % (len(bad_lines),
                                  "**会报错，必须修**" if bad_lines else "无"))
    out()
    if missing_labels:
        out("有图无标签的前 10 个：")
        for p in missing_labels[:10]:
            out("  - " + str(p.relative_to(root)))
        out()
    if bad_lines:
        out("格式错误的行（前 10 条）：")
        for lbl, ln in bad_lines[:10]:
            out("  - %s : %s" % (lbl.relative_to(root), ln))
        out()

    out("## 6. 下一步")
    out()
    blocker = bool(missing_labels or bad_lines)
    if blocker:
        out("1. **先修第 5 节的阻塞项，再训练。**")
    else:
        out("1. 没有阻塞项，可以直接训练。")
    out("2. 核对类别数 nc=%d 与 data.yaml 是否一致（本目录 data.yaml 若已存在，应可直接用于 ultralytics）。" % len(cls_count))
    out("3. 训练命令示例：`python 03_training\\train_yolo11.py --config 03_training\\configs\\baseline.yaml --device cpu`")
    out()
    if not (root / "data.yaml").exists():
        out("（本目录没有 data.yaml，可参考下面的模板新建）")
        out()
        out("```yaml")
        out("path: " + str(root).replace("\\", "/"))
        out("train: images/train")
        out("val: images/val")
        out("nc: %d" % len(cls_count))
        out("names:")
        for cid in sorted(cls_count):
            out("  %d: %s" % (cid, cname(cid)))
        out("```")

    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text("\n".join(L), encoding="utf-8")
        print("\n报告已写入:", rp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
