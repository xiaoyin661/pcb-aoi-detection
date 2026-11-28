#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tile_dataset.py  —  把高清大图切成 YOLO 训练用的小块（tiling / 切片训练）

为什么需要它：
    PKU-Market-PCB 的原图是 2282x2248、3034x1586 这类高清图，缺陷目标极小。
    直接缩到 YOLO 的 640 输入，缺陷只剩几个像素，模型学不到东西。
    工业质检的标准做法是切成 640x640 的块分别训练、分别推理，再把结果拼回原图。

它做四件容易被忽略但很重要的事：
    1. 边界框裁剪    —— 块边缘的框会被裁断，必须按块的坐标系重算归一化坐标
    2. 同源不跨集    —— 同一张原图切出的所有块，永远落在同一个 split 里
                        （否则验证集里混着训练集的兄弟块，指标虚高）
    3. 旋转副本去重  —— 官方数据集的 *_rot* 副本是原图转了个角度，
                        留着会导致"训练集里的图原样出现在验证集"，默认丢弃
    4. 负样本采样    —— 全背景的块也要留一小部分，否则模型学会"每块都有缺陷"

用法：
    # 先估算，不写文件（数据一到就可以拿它回答"能切多少块"）
    python tools/tile_dataset.py --src 02_data/processed/pku_yolo --dst 02_data/processed/pku_tiled --dry-run

    # 正式切
    python tools/tile_dataset.py --src 02_data/processed/pku_yolo --dst 02_data/processed/pku_tiled ^
        --tile 640 --overlap 0.2 --min-box-px 8 --neg-ratio 0.1

输入目录结构（tools/voc2yolo.py 的输出）：
    src/images/{train,val}/*.jpg
    src/labels/{train,val}/*.txt
    src/data.yaml

输出目录结构：
    dst/images/{train,val}/*.jpg
    dst/labels/{train,val}/*.txt
    dst/data.yaml        复制并校正 path
    dst/manifest.csv     每个块来自哪张原图（可追溯，写论文时有用）
    dst/report.md        统计报告

依赖：仅标准库 + Pillow（切图需要）
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    print("[FATAL] 缺少 Pillow，请先 pip install pillow")
    raise SystemExit(2)


# --------------------------------------------------------------------------
# 控制台编码（Windows 下 GBK 控制台会中文乱码）
# --------------------------------------------------------------------------
def enable_utf8_console() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------
@dataclass
class Box:
    """YOLO 格式的一个框：类别 + 归一化中心点 + 归一化宽高。"""
    cls: int
    cx: float
    cy: float
    w: float
    h: float


@dataclass
class Stats:
    sources_total: int = 0
    sources_tiled: int = 0
    sources_skipped_rot: int = 0
    sources_failed: int = 0
    missing_label: int = 0
    tiles_written: int = 0
    tiles_with_box: int = 0
    tiles_empty: int = 0
    boxes_in: int = 0
    boxes_kept: int = 0
    boxes_dropped_small: int = 0
    boxes_dropped_out: int = 0
    per_class_boxes: Counter = field(default_factory=Counter)
    per_class_tiles: Counter = field(default_factory=Counter)
    per_split: dict = field(default_factory=lambda: defaultdict(lambda: Counter()))
    source_wh: Counter = field(default_factory=Counter)


# --------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------
def read_yolo_labels(label_path: Path, n_classes_hint: int) -> tuple[list[Box], list[str]]:
    """读 YOLO txt。返回 (boxes, warnings)。坏行不抛异常，只记录。"""
    boxes: list[Box] = []
    warns: list[str] = []
    if not label_path.exists():
        return boxes, warns

    text = label_path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            warns.append(f"{label_path.name}:{lineno} 字段不足5个 -> {line[:40]}")
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            warns.append(f"{label_path.name}:{lineno} 数值解析失败 -> {line[:40]}")
            continue
        if cls < 0:
            warns.append(f"{label_path.name}:{lineno} 负类别号 {cls}")
            continue
        if not (0.0 < w <= 1.05 and 0.0 < h <= 1.05):
            warns.append(f"{label_path.name}:{lineno} 宽高异常 w={w:.3f} h={h:.3f}")
            continue
        boxes.append(Box(cls, cx, cy, w, h))
    return boxes, warns


def find_label_for(img_path: Path, src_root: Path, split: str) -> Path:
    return src_root / "labels" / split / (img_path.stem + ".txt")


# --------------------------------------------------------------------------
# 切块核心
# --------------------------------------------------------------------------
def tile_origins(length: int, tile: int, stride: int) -> list[int]:
    """生成一维起点列表。最后一块贴齐边缘，不足一块的图返回 [0]。"""
    if length <= tile:
        return [0]
    xs = list(range(0, length - tile + 1, stride))
    last = length - tile
    if xs[-1] != last:
        xs.append(last)
    return xs


def clip_box_to_tile(box: Box, W: int, H: int, x0: int, y0: int, tw: int, th: int) -> Box | None:
    """把原图坐标的框裁剪到块内，返回块坐标系下的归一化框；裁没了返回 None。"""
    # 原图像素坐标
    px1 = (box.cx - box.w / 2.0) * W
    px2 = (box.cx + box.w / 2.0) * W
    py1 = (box.cy - box.h / 2.0) * H
    py2 = (box.cy + box.h / 2.0) * H

    # 裁到块矩形
    nx1 = max(px1, x0)
    nx2 = min(px2, x0 + tw)
    ny1 = max(py1, y0)
    ny2 = min(py2, y0 + th)
    if nx2 <= nx1 or ny2 <= ny1:
        return None

    # 块内归一化
    ncx = ((nx1 + nx2) / 2.0 - x0) / tw
    ncy = ((ny1 + ny2) / 2.0 - y0) / th
    nw = (nx2 - nx1) / tw
    nh = (ny2 - ny1) / th
    return Box(box.cls, ncx, ncy, nw, nh)


def center_inside(box: Box, W: int, H: int, x0: int, y0: int, tw: int, th: int) -> bool:
    """框中心点是否落在块内（YOLO 的框归属规则：按中心点分配）。"""
    cx = box.cx * W
    cy = box.cy * H
    return (x0 <= cx < x0 + tw) and (y0 <= cy < y0 + th)


# --------------------------------------------------------------------------
# 旋转副本识别
# --------------------------------------------------------------------------
ROT_PATTERN = re.compile(r"(?:[\-_]?(?:rot|rotate|rotation)\d*|[\-_]?\d+deg|[\-_]?r\d{4,})$", re.IGNORECASE)


def is_rotation_copy(stem: str) -> bool:
    return bool(ROT_PATTERN.search(stem))


def base_id(stem: str) -> str:
    """把旋转副本还原成原图的 id，用于排查同源泄漏。"""
    return ROT_PATTERN.sub("", stem) or stem


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def read_class_names(src_root: Path) -> tuple[list[str], int]:
    """从 data.yaml 里抠 names 和 nc。

    支持两种常见写法（ultralytics 两种都吃）：
        names: ['a', 'b']        行内列表
        names:                   映射
          0: a
          1: b
        names:                   短横线列表
          - a
          - b

    返回 (names, nc)。names 可能为空列表（此时用 nc 兜底）。
    """
    yaml_path = src_root / "data.yaml"
    if not yaml_path.exists():
        return [], 0

    names_map: dict[int, str] = {}
    names_list: list[str] = []
    nc_declared = 0
    mode = ""

    for raw in yaml_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip()
        if re.match(r"^\s*nc\s*:", line):
            try:
                nc_declared = int(float(line.split(":", 1)[1].strip().strip("'\"")))
            except ValueError:
                pass
            mode = ""
            continue
        if re.match(r"^\s*names\s*:", line):
            inline = line.split(":", 1)[1].strip()
            if inline.startswith("["):
                names_list = [s.strip().strip("'\"") for s in inline.strip().strip("[]").split(",") if s.strip()]
                mode = ""
            else:
                mode = "names"
            continue
        if mode != "names":
            continue

        m_map = re.match(r"^\s+(\d+)\s*:\s*(.+?)\s*$", line)
        if m_map:
            names_map[int(m_map.group(1))] = m_map.group(2).strip("'\"")
            continue
        m_list = re.match(r"^\s*-\s*(.+?)\s*$", line)
        if m_list:
            names_list.append(m_list.group(1).strip("'\""))
            continue
        if line.strip() and not line.startswith((" ", "\t")):
            mode = ""

    if names_list:
        names = names_list
    elif names_map:
        n = max(names_map) + 1
        names = [names_map.get(i, f"class_{i}") for i in range(n)]
    else:
        names = []

    nc = max(len(names), nc_declared)
    return names, nc


def write_data_yaml(dst_root: Path, names: list[str], nc: int) -> None:
    lines = [
        "# 由 tools/tile_dataset.py 自动生成",
        f"path: {dst_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {nc}",
        "names:",
    ]
    for i in range(nc):
        nm = names[i] if i < len(names) else f"class_{i}"
        lines.append(f"  {i}: {nm}")
    (dst_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="高清大图切块，生成 YOLO 训练集（同源不跨集、边界框裁剪、负样本采样）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--src", required=True, help="输入 YOLO 数据集根目录（含 images/ labels/ data.yaml）")
    ap.add_argument("--dst", required=True, help="输出目录")
    ap.add_argument("--tile", type=int, default=640, help="块边长（像素）")
    ap.add_argument("--overlap", type=float, default=0.2, help="相邻块重叠比例 0~0.9")
    ap.add_argument("--min-box-px", type=float, default=8.0,
                    help="裁剪后框的最短边小于该像素值则丢弃（避免目标碎到学不到）")
    ap.add_argument("--neg-ratio", type=float, default=0.10,
                    help="保留全背景块的比例 0~1（0=全丢，1=全留）")
    ap.add_argument("--keep-rotations", action="store_true",
                    help="保留旋转副本原图（默认丢弃，避免同源泄漏）")
    ap.add_argument("--jpeg-quality", type=int, default=95, help="输出 JPEG 质量")
    ap.add_argument("--seed", type=int, default=42, help="负样本采样随机种子")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写文件（用于估算样本量）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张原图（调试用，0=不限）")
    args = ap.parse_args()

    enable_utf8_console()

    src_root = Path(args.src).expanduser().resolve()
    dst_root = Path(args.dst).expanduser().resolve()

    if not (src_root / "images").is_dir():
        print(f"[FATAL] 输入目录下找不到 images/：{src_root}")
        print("        请先跑 tools/voc2yolo.py 生成标准 YOLO 数据集")
        return 2
    if args.tile < 64:
        print("[FATAL] --tile 太小，至少 64")
        return 2
    if not (0.0 <= args.overlap < 0.9):
        print("[FATAL] --overlap 必须在 [0, 0.9) 之间")
        return 2
    if not (0.0 <= args.neg_ratio <= 1.0):
        print("[FATAL] --neg-ratio 必须在 [0, 1] 之间")
        return 2

    stride = max(1, int(round(args.tile * (1.0 - args.overlap))))
    rng = random.Random(args.seed)
    names, nc_declared = read_class_names(src_root)
    stats = Stats()
    warnings: list[str] = []
    manifest: list[dict] = []

    splits = [s for s in ("train", "val") if (src_root / "images" / s).is_dir()]
    if not splits:
        print(f"[FATAL] images/ 下没有 train 或 val 子目录：{src_root / 'images'}")
        return 2

    print("=" * 72)
    print("高清大图切块")
    print("=" * 72)
    print(f"输入      : {src_root}")
    print(f"输出      : {dst_root}")
    print(f"块边长    : {args.tile} px    重叠 {args.overlap:.0%}    步长 {stride} px")
    print(f"最小框边  : {args.min_box_px} px（裁剪后短边小于此值丢弃）")
    print(f"负样本率  : {args.neg_ratio:.0%}")
    print(f"旋转副本  : {'保留' if args.keep_rotations else '丢弃（防同源泄漏）'}")
    print(f"模式      : {'估算（不写文件）' if args.dry_run else '正式写出'}")
    print(f"类别      : {len(names)} 类 {names if names else '（data.yaml 未读到 names）'}")
    print("-" * 72)

    # 先收集待处理的图，判断是否存在同源跨集
    plan: dict[str, list[Path]] = {}
    stem_split: dict[str, str] = {}
    for split in splits:
        imgs = sorted(
            p for p in (src_root / "images" / split).iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        )
        if args.limit:
            imgs = imgs[: args.limit]
        plan[split] = imgs
        for p in imgs:
            stem_split.setdefault(p.stem, split)

    # 同源泄漏检测
    by_base: dict[str, set[str]] = defaultdict(set)
    for stem, split in stem_split.items():
        by_base[base_id(stem)].add(split)
    cross = {k: v for k, v in by_base.items() if len(v) > 1}
    if cross:
        warnings.append(
            f"检测到 {len(cross)} 组同源文件跨 train/val（例如 {list(cross)[:3]}）。"
            "若它们是旋转副本，请去掉 --keep-rotations 重跑。"
        )

    for split in splits:
        out_img_dir = dst_root / "images" / split
        out_lbl_dir = dst_root / "labels" / split
        if not args.dry_run:
            out_img_dir.mkdir(parents=True, exist_ok=True)
            out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in plan[split]:
            stats.sources_total += 1

            if not args.keep_rotations and is_rotation_copy(img_path.stem):
                stats.sources_skipped_rot += 1
                stats.per_split[split]["跳过_旋转副本"] += 1
                continue

            label_path = find_label_for(img_path, src_root, split)
            boxes, lbl_warns = read_yolo_labels(label_path, len(names))
            if lbl_warns:
                warnings.extend(lbl_warns[:3])
            if not label_path.exists():
                stats.missing_label += 1

            try:
                with Image.open(img_path) as im:
                    W, H = im.size
            except Exception as exc:
                stats.sources_failed += 1
                warnings.append(f"打开失败 {img_path.name}: {exc}")
                continue

            stats.source_wh[f"{W}x{H}"] += 1
            stats.sources_tiled += 1
            stats.boxes_in += len(boxes)

            xs = tile_origins(W, args.tile, stride)
            ys = tile_origins(H, args.tile, stride)
            tw = min(args.tile, W)
            th = min(args.tile, H)

            emitted_this_src = 0
            if not args.dry_run:
                try:
                    im = Image.open(img_path)
                    im.load()
                except Exception as exc:
                    stats.sources_failed += 1
                    warnings.append(f"重新打开失败 {img_path.name}: {exc}")
                    continue

            for y0 in ys:
                for x0 in xs:
                    if (W <= args.tile and H <= args.tile):
                        cur_tw, cur_th = W, H
                    else:
                        cur_tw = tw if x0 + tw <= W else W - x0
                        cur_th = th if y0 + th <= H else H - y0
                    if cur_tw <= 0 or cur_th <= 0:
                        continue

                    kept: list[Box] = []
                    for b in boxes:
                        if not center_inside(b, W, H, x0, y0, cur_tw, cur_th):
                            continue
                        nb = clip_box_to_tile(b, W, H, x0, y0, cur_tw, cur_th)
                        if nb is None:
                            stats.boxes_dropped_out += 1
                            continue
                        if nb.w * cur_tw < args.min_box_px or nb.h * cur_th < args.min_box_px:
                            stats.boxes_dropped_small += 1
                            continue
                        kept.append(nb)

                    is_empty = len(kept) == 0
                    if is_empty:
                        if args.neg_ratio <= 0.0:
                            continue
                        if rng.random() > args.neg_ratio:
                            continue
                        stats.tiles_empty += 1
                    else:
                        stats.tiles_with_box += 1
                        for b in kept:
                            stats.per_class_boxes[b.cls] += 1
                        for cls in {b.cls for b in kept}:
                            stats.per_class_tiles[cls] += 1

                    stats.boxes_kept += len(kept)
                    emitted_this_src += 1
                    stats.tiles_written += 1
                    stats.per_split[split]["块"] += 1

                    tile_stem = f"{img_path.stem}__x{x0}_y{y0}"
                    manifest.append({
                        "split": split,
                        "tile": tile_stem + ".jpg",
                        "source": img_path.name,
                        "source_w": W,
                        "source_h": H,
                        "x0": x0,
                        "y0": y0,
                        "tile_w": cur_tw,
                        "tile_h": cur_th,
                        "n_boxes": len(kept),
                    })

                    if not args.dry_run:
                        crop = im.crop((x0, y0, x0 + cur_tw, y0 + cur_th))
                        crop.save(out_img_dir / (tile_stem + ".jpg"), quality=args.jpeg_quality)
                        lines = [f"{b.cls} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}" for b in kept]
                        (out_lbl_dir / (tile_stem + ".txt")).write_text(
                            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                        )

            stats.per_split[split]["原图"] += 1
            if not args.dry_run and not emitted_this_src:
                warnings.append(f"{img_path.name} 没有产生任何块（可能是纯背景图）")

            if not args.dry_run:
                try:
                    im.close()  # type: ignore[possibly-undefined]
                except Exception:
                    pass

    # ---------------- 报告 ----------------
    nc = max([len(names), nc_declared,
              (max(stats.per_class_boxes) + 1 if stats.per_class_boxes else 0)] + [1])
    if not names:
        names = [f"class_{i}" for i in range(nc)]

    lines: list[str] = []
    A = lines.append
    A("# 切块数据集统计报告\n")
    A("> 由 `tools/tile_dataset.py` 自动生成\n")
    A("## 参数\n")
    A("| 参数 | 值 |")
    A("| --- | --- |")
    A(f"| 块边长 | {args.tile} px |")
    A(f"| 重叠 | {args.overlap:.0%}（步长 {stride} px） |")
    A(f"| 最小框短边 | {args.min_box_px} px |")
    A(f"| 负样本保留率 | {args.neg_ratio:.0%} |")
    A(f"| 旋转副本 | {'保留' if args.keep_rotations else '丢弃'} |")
    A(f"| 随机种子 | {args.seed} |")
    A("")

    A("## 总体\n")
    A("| 指标 | 数值 |")
    A("| --- | --- |")
    A(f"| 原图总数 | {stats.sources_total} |")
    A(f"| 实际切块的原图 | {stats.sources_tiled} |")
    A(f"| 跳过的旋转副本 | {stats.sources_skipped_rot} |")
    A(f"| 缺标签文件的原图 | {stats.missing_label} |")
    A(f"| 打开失败 | {stats.sources_failed} |")
    A(f"| **输出块总数** | **{stats.tiles_written}** |")
    A(f"| 含缺陷的块 | {stats.tiles_with_box} |")
    A(f"| 全背景块 | {stats.tiles_empty} |")
    A(f"| 输入框数 | {stats.boxes_in} |")
    A(f"| **保留框数** | **{stats.boxes_kept}** |")
    A(f"| 因过小丢弃的框 | {stats.boxes_dropped_small} |")
    A(f"| 因越界丢弃的框 | {stats.boxes_dropped_out} |")
    if stats.sources_tiled:
        A(f"| 平均每张原图出块 | {stats.tiles_written / stats.sources_tiled:.1f} |")
    if stats.tiles_written:
        A(f"| 含缺陷块占比 | {stats.tiles_with_box / max(1, stats.tiles_written):.1%} |")
    A("")

    A("## 各 split\n")
    A("| split | 原图 | 跳过旋转副本 | 输出块 |")
    A("| --- | --- | --- | --- |")
    for split in splits:
        c = stats.per_split[split]
        A(f"| {split} | {c.get('原图', 0)} | {c.get('跳过_旋转副本', 0)} | {c.get('块', 0)} |")
    A("")

    A("## 每类分布\n")
    A("| id | 类别 | 框数 | 占比 | 出现的块数 |")
    A("| --- | --- | --- | --- | --- |")
    total_b = max(1, stats.boxes_kept)
    for i in range(nc):
        cnt = stats.per_class_boxes.get(i, 0)
        A(f"| {i} | {names[i] if i < len(names) else '?'} | {cnt} | {cnt / total_b:.1%} | {stats.per_class_tiles.get(i, 0)} |")
    A("")

    A("## 原图分辨率分布（前 10）\n")
    A("| 分辨率 | 张数 |")
    A("| --- | --- |")
    for wh, c in stats.source_wh.most_common(10):
        A(f"| {wh} | {c} |")
    A("")

    if warnings:
        A("## 警告（最多列 40 条）\n")
        for w in warnings[:40]:
            A(f"- {w}")
        if len(warnings) > 40:
            A(f"- …… 另有 {len(warnings) - 40} 条")
        A("")

    report = "\n".join(lines)

    if args.dry_run:
        print(report)
        print("\n[DRY-RUN] 未写出任何文件。确认参数后去掉 --dry-run 重跑。")
        return 0

    dst_root.mkdir(parents=True, exist_ok=True)
    (dst_root / "report.md").write_text(report, encoding="utf-8")
    write_data_yaml(dst_root, names, nc)

    with open(dst_root / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()) if manifest else ["split"])
        writer.writeheader()
        writer.writerows(manifest)

    print(report)
    print("-" * 72)
    print(f"数据集  : {dst_root}")
    print(f"data.yaml: {dst_root / 'data.yaml'}")
    print(f"manifest : {dst_root / 'manifest.csv'}（{len(manifest)} 行，可追溯每个块的来源）")
    print(f"报告    : {dst_root / 'report.md'}")
    print("-" * 72)
    if stats.tiles_written >= 10000:
        print(f"✅ 样本量 {stats.tiles_written} >= 10000，达到答辩口径要求")
    else:
        print(f"⚠️  样本量 {stats.tiles_written} < 10000")
        print("   可调大 --overlap（如 0.35）或调小 --min-box-px 再切；")
        print("   也可调高 --neg-ratio 补充背景块。别用复制粘贴凑数。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
