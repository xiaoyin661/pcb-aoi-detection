#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
voc2yolo.py —— 把原始标注统一成 YOLO11 可直接训练的 YOLO 目录结构。

为什么不能只做"XML → txt"这一步：
  公开的 PCB 数据集（PKU-Market-PCB / HRIPCB、DeepPCB 等）除了原图，往往还附带
  若干"旋转副本"。如果按文件名随机划分 train/val，原图和它的旋转副本很可能一个
  进 train、一个进 val —— 验证集里混着训练集的近亲，指标会虚高。本脚本因此按下
  base_id（剥掉旋转后缀）分组，整组一起进同一个 split。

支持的输入（--format auto 自动探测）：
  voc         Pascal VOC XML（<annotation><object><bndbox>）
  coco        COCO JSON（annotations[].bbox = [x, y, w, h]）
  yolo        已经是 YOLO txt（只重排 + 划分，不改坐标）

用法:
  python tools/voc2yolo.py --src 02_data/raw/PKU-Market-PCB --dst 02_data/processed/pku_yolo
  python tools/voc2yolo.py --src ... --dst ... --val-ratio 0.2 --seed 42 --dry-run

只依赖标准库（PIL 可选，仅在 XML 缺 <size> 时用来读图像尺寸）。
图像按文件搬运、不做解码，因此不受"中文路径下 cv2.imread 返回 None"的影响。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# 类别：顺序固定，论文表格 / data.yaml / 训练参数都用这一套
# --------------------------------------------------------------------------
CLASSES = [
    "missing_hole",      # 漏孔
    "mouse_bite",        # 鼠咬
    "open_circuit",      # 开路
    "short",             # 短路
    "spur",              # 毛刺
    "spurious_copper",   # 杂铜
]
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}

# 各种写法的类名都归一化后再查这张表
ALIAS = {
    "missinghole": "missing_hole",
    "missing_hole": "missing_hole",
    "漏孔": "missing_hole",
    "mousebite": "mouse_bite",
    "mouse_bite": "mouse_bite",
    "鼠咬": "mouse_bite",
    "opencircuit": "open_circuit",
    "open_circuit": "open_circuit",
    "开路": "open_circuit",
    "short": "short",
    "shortcircuit": "short",
    "短路": "short",
    "spur": "spur",
    "毛刺": "spur",
    "spuriouscopper": "spurious_copper",
    "spurious_copper": "spurious_copper",
    "杂铜": "spurious_copper",
}

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp",
            ".JPG", ".JPEG", ".PNG", ".BMP")

ROT_PATTERN = re.compile(
    r"(?:[\-_]?(?:rot|rotate|rotation)\d*|[\-_]?\d+deg|[\-_]?r\d{4,})$", re.IGNORECASE)

# PKU-Market-PCB 实际给的是"裁剪版"：每张图 600×600，旋转是在**前缀**里标注的，
# 例如 rotation_90_light_01_missing_hole_01_1_600。旧的 ROT_PATTERN 只认后缀，
# 会把 5334 张旋转副本当成独立原图 → 同一块板的旋转版可能一张进训练、一张进验证，
# 指标虚高。这里补上前缀识别与"低光照变体"归一。
ROT_PREFIX = re.compile(r"^rotation[_-]?\d+[_-]", re.IGNORECASE)
TAKE_SUFFIX = re.compile(r"_\d+_600$")   # ..._<第几次拍摄>_<裁到 600>


def _strip_rotation_prefix(stem: str) -> str:
    return ROT_PREFIX.sub("", stem)


def _strip_take(stem: str) -> str:
    """light_01_missing_hole_01_2_600 -> light_01_missing_hole_01（去掉拍摄序号）"""
    return TAKE_SUFFIX.sub("", stem)


def enable_utf8_console() -> None:
    """Windows 控制台默认 GBK，中文与 emoji 会报 UnicodeEncodeError。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def norm(name: str) -> str:
    """'Open Circuit' / 'open-circuit' / 'Open_Circuit' -> 'open_circuit'"""
    return name.strip().lower().replace(" ", "").replace("-", "_")


def resolve_class(raw: str) -> str | None:
    key = norm(raw)
    if key in ALIAS:
        return ALIAS[key]
    return ALIAS.get(key.replace("_", ""))


def is_rotation_copy(stem: str) -> bool:
    return bool(ROT_PREFIX.match(stem) or ROT_PATTERN.search(stem))


def base_id(stem: str) -> str:
    """把同一场景的所有变体还原成同一个 id，用于同源分组。

    PKU-Market-PCB 的四种变体属于同一块板、同一个缺陷：
        light_01_missing_hole_01_1_600          ← 原始光照
        l_light_01_missing_hole_01_1_600        ← 低光照
        rotation_90_light_01_missing_hole_01_1_600   ← 旋转 90°
        rotation_270_light_01_missing_hole_01_1_600  ← 旋转 270°
    它们必须整组进同一个 split，否则验证集里全是训练集的近重复图。
    """
    s = _strip_rotation_prefix(stem)
    s = ROT_PATTERN.sub("", s)
    if s.startswith("l_light_"):
        s = s[len("l_"):]
    s = _strip_take(s)
    return s or stem


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------
@dataclass
class Record:
    image: Path
    stem: str
    width: int
    height: int
    # (cls_idx, cx, cy, w, h) 归一化
    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)
    note: str = ""
    fixed_split: str = ""


# --------------------------------------------------------------------------
# 图片查找
# --------------------------------------------------------------------------
def find_images(root: Path) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = defaultdict(list)
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in IMG_EXTS:
            out[p.stem].append(p)
    return dict(out)


def pick_image(cands: list[Path] | None, hint_folder: str = "") -> Path | None:
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    if hint_folder:
        for c in cands:
            if c.parent.name == hint_folder or hint_folder in c.parts:
                return c
    return sorted(cands)[0]


def read_size(img: Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(img) as im:
            return int(im.width), int(im.height)
    except Exception:
        return 0, 0


# --------------------------------------------------------------------------
# 各格式读取
# --------------------------------------------------------------------------
def detect_format(root: Path) -> str:
    n_xml = sum(1 for _ in root.rglob("*.xml"))
    n_json = sum(1 for p in root.rglob("*.json") if p.stat().st_size > 2048)
    n_txt = sum(1 for p in root.rglob("*.txt") if p.name not in ("data.yaml", "classes.txt"))
    if n_xml:
        return "voc"
    if n_json:
        return "coco"
    if n_txt:
        if (root / "images" / "train").is_dir():
            return "yolo-split"
        return "yolo"
    return "unknown"


def _f(el, tag: str) -> float | None:
    node = el.find(tag)
    if node is None or node.text is None:
        return None
    try:
        return float(node.text.strip())
    except ValueError:
        return None


def read_voc(root: Path, images: dict[str, list[Path]], limit: int = 0) -> list[Record]:
    xmls = sorted(root.rglob("*.xml"))
    if limit:
        xmls = xmls[:limit]
    out: list[Record] = []
    for xml_path in xmls:
        notes: list[str] = []
        hint = xml_path.parent.name
        try:
            r = ET.parse(xml_path).getroot()
        except ET.ParseError as e:
            print(f"[跳过] {xml_path.name}: XML 解析失败 {e}")
            continue

        size = r.find("size")
        W = int(_f(size, "width") or 0) if size is not None else 0
        H = int(_f(size, "height") or 0) if size is not None else 0

        fname = (r.findtext("filename") or "").strip()
        img = pick_image(images.get(Path(fname).stem) if fname else None, hint) \
            or pick_image(images.get(xml_path.stem), hint)
        if img is None:
            notes.append("找不到对应原图")
            continue
        if W <= 0 or H <= 0:
            W, H = read_size(img)
            if W <= 0 or H <= 0:
                notes.append("读不到图像尺寸")
                continue

        boxes: list[tuple[int, float, float, float, float]] = []
        for obj in r.findall("object"):
            raw_name = (obj.findtext("name") or "").strip()
            bb = obj.find("bndbox")
            if bb is None:
                notes.append("object 缺 bndbox")
                continue
            x1, y1, x2, y2 = (_f(bb, "xmin"), _f(bb, "ymin"), _f(bb, "xmax"), _f(bb, "ymax"))
            if None in (x1, y1, x2, y2):
                notes.append(f"bndbox 字段不全 ({raw_name})")
                continue
            cls_name = resolve_class(raw_name)
            if cls_name is None:
                notes.append(f"未知类别名 {raw_name!r}")
                continue
            # VOC 的 xmin/ymin/xmax/ymax 都是"包含"的像素坐标
            x1, x2 = max(0.0, min(x1, x2)), min(float(W), max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(float(H), max(y1, y2))
            bw, bh = x2 - x1 + 1.0, y2 - y1 + 1.0
            if bw < 1 or bh < 1:
                notes.append(f"退化框 {raw_name}")
                continue
            boxes.append((CLASS_INDEX[cls_name],
                          (x1 + bw / 2) / W, (y1 + bh / 2) / H, bw / W, bh / H))

        out.append(Record(img, img.stem, W, H, boxes,
                          "; ".join(dict.fromkeys(notes))))

    # 同 stem 不同类别文件夹的情况：重名时加前缀区分
    seen: Counter = Counter()
    for rec in out:
        seen[rec.stem] += 1
    for rec in out:
        if seen[rec.stem] > 1:
            rec.stem = f"{rec.image.parent.name}_{rec.stem}"
    return out


def read_coco(root: Path, images: dict[str, list[Path]]) -> list[Record]:
    out: list[Record] = []
    for js in sorted(p for p in root.rglob("*.json") if p.stat().st_size > 2048):
        try:
            data = json.loads(js.read_text(encoding="utf-8", errors="replace"))
        except (json.JSONDecodeError, OSError) as e:
            print(f"[跳过] {js.name}: {e}")
            continue
        if "images" not in data or "annotations" not in data:
            continue
        cats = {c["id"]: c.get("name", str(c["id"])) for c in data.get("categories", [])}
        by_img: dict[int, list[dict]] = defaultdict(list)
        for a in data["annotations"]:
            by_img[a.get("image_id")].append(a)

        for im in data["images"]:
            fname = im.get("file_name", "")
            stem = Path(fname).stem or str(im.get("id"))
            img = pick_image(images.get(stem))
            if img is None:
                print(f"[跳过] COCO 里 {fname} 找不到原图")
                continue
            W = int(im.get("width") or 0)
            H = int(im.get("height") or 0)
            if W <= 0 or H <= 0:
                W, H = read_size(img)
            notes: list[str] = []
            boxes: list[tuple[int, float, float, float, float]] = []
            for a in by_img.get(im.get("id"), []):
                bbox = a.get("bbox") or []
                if len(bbox) < 4:
                    continue
                x, y, bw, bh = (float(v) for v in bbox[:4])
                cname = resolve_class(str(cats.get(a.get("category_id"), "")))
                if cname is None:
                    notes.append(f"未知类别 {cats.get(a.get('category_id'))!r}")
                    continue
                if W <= 0 or H <= 0 or bw < 1 or bh < 1:
                    continue
                boxes.append((CLASS_INDEX[cname],
                              (x + bw / 2) / W, (y + bh / 2) / H, bw / W, bh / H))
            out.append(Record(img, stem, W, H, boxes, "; ".join(dict.fromkeys(notes))))
    return out


def read_yolo(root: Path, images: dict[str, list[Path]]) -> list[Record]:
    out: list[Record] = []
    for txt in sorted(root.rglob("*.txt")):
        if txt.name in ("data.yaml", "classes.txt"):
            continue
        img = pick_image(images.get(txt.stem), txt.parent.name)
        if img is None:
            print(f"[跳过] {txt.name} 找不到原图")
            continue
        W, H = read_size(img)
        boxes: list[tuple[int, float, float, float, float]] = []
        for line in txt.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                c = int(float(parts[0]))
                cx, cy, w, h = (float(v) for v in parts[1:5])
            except ValueError:
                continue
            if 0 <= c < len(CLASSES) and w > 0 and h > 0:
                boxes.append((c, cx, cy, w, h))
        split = "train" if (root / "images" / "train").is_dir() and \
            (root / "images" / "train") in txt.parents else ""
        out.append(Record(img, txt.stem, W, H, boxes, "", split))
    return out


# --------------------------------------------------------------------------
# 划分：按同源分组，并保证每类在 val 里都有
# --------------------------------------------------------------------------
def assign_splits(records: list[Record], val_ratio: float, seed: int) -> dict[str, str]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        groups[base_id(rec.stem)].append(i)

    gids = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(gids)

    n_val = int(round(len(gids) * val_ratio))
    if len(gids) >= 2:
        n_val = max(1, min(len(gids) - 1, n_val))
    val_gids = gids[:n_val]

    def classes_of(gi: str) -> set[int]:
        s: set[int] = set()
        for idx in groups[gi]:
            s.update(b[0] for b in records[idx].boxes)
        return s

    all_cls = sorted({b[0] for rec in records for b in rec.boxes})
    for c in all_cls:
        if any(c in classes_of(g) for g in val_gids):
            continue
        for g in gids[n_val:]:
            if c in classes_of(g):
                val_gids.append(g)
                break

    val_set = set(val_gids)
    split_of: dict[str, str] = {}
    for gi in gids:
        s = "val" if gi in val_set else "train"
        for idx in groups[gi]:
            split_of[records[idx].stem] = s
    return split_of


# --------------------------------------------------------------------------
# 写出
# --------------------------------------------------------------------------
def place(src: Path, dst: Path, mode: str) -> str:
    if mode == "hardlink":
        try:
            if dst.exists():
                dst.unlink()
            dst.hardlink_to(src)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def write_data_yaml(dst: Path, src: Path, n_train: int, n_val: int) -> None:
    lines = [
        "# 由 tools/voc2yolo.py 自动生成",
        "# 数据集: PKU-Market-PCB (HRIPCB), 北京大学深圳研究生院 HRI Lab",
        f"# 原始目录: {src.as_posix()}",
        f"# 图像数量: train {n_train} / val {n_val} / 合计 {n_train + n_val}",
        f"path: {dst.as_posix()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(CLASSES)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(CLASSES)]
    (dst / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_report(records: list[Record], split_of: dict[str, str], args, n_leak: int) -> str:
    per_cls = Counter()
    per_cls_split: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    reso = Counter()
    for rec in records:
        reso[(rec.width, rec.height)] += 1
        for b in rec.boxes:
            per_cls[b[0]] += 1
            per_cls_split[split_of[rec.stem]][b[0]] += 1

    n_tr = sum(1 for s in split_of.values() if s == "train")
    n_va = sum(1 for s in split_of.values() if s == "val")
    total = sum(per_cls.values())

    L: list[str] = []
    A = L.append
    A("# 数据集转换报告（VOC/COCO/YOLO → YOLO）\n")
    A("> 由 `tools/voc2yolo.py` 自动生成\n")
    A("## 参数\n")
    A("| 参数 | 值 |")
    A("| --- | --- |")
    A(f"| 输入目录 | `{args.src}` |")
    A(f"| 输出目录 | `{args.dst}` |")
    A(f"| 输入格式 | {args.fmt_used} |")
    A(f"| 验证集比例 | {args.val_ratio:.0%} |")
    A(f"| 随机种子 | {args.seed} |")
    A(f"| 图片搬运方式 | {args.copy_mode} |")
    A("")
    A("## 总体\n")
    A("| 指标 | 数值 |")
    A("| --- | --- |")
    A(f"| 参与转换的图 | {len(records)} |")
    A(f"| 训练集 | {n_tr} |")
    A(f"| 验证集 | {n_va} |")
    A(f"| 标注框总数 | {total} |")
    A(f"| 类别数 | {len(CLASSES)} |")
    A(f"| 同源跨集组数 | {n_leak}（应为 0） |")
    A("")
    A("## 每类分布\n")
    A("| 类别 | ID | 框数 | 占比 | train | val |")
    A("| --- | --- | --- | --- | --- | --- |")
    for i, name in enumerate(CLASSES):
        c = per_cls.get(i, 0)
        A(f"| {name} | {i} | {c} | {(c / total if total else 0):.1%} | "
          f"{per_cls_split['train'].get(i, 0)} | {per_cls_split['val'].get(i, 0)} |")
    A("")
    A("## 分辨率分布（前 8）\n")
    A("| 宽 x 高 | 图数 |")
    A("| --- | --- |")
    for (w, h), n in reso.most_common(8):
        A(f"| {w} x {h} | {n} |")
    A("")
    warns = [r for r in records if r.note]
    if warns:
        A("## 警告\n")
        for rec in warns[:40]:
            A(f"- `{rec.stem}`：{rec.note}")
        if len(warns) > 40:
            A(f"- …… 另有 {len(warns) - 40} 条")
        A("")
    return "\n".join(L)


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main() -> int:
    enable_utf8_console()
    ap = argparse.ArgumentParser(description="原始标注 -> YOLO 格式（同源分组划分）")
    ap.add_argument("--src", required=True, help="原始数据根目录")
    ap.add_argument("--dst", required=True, help="输出目录")
    ap.add_argument("--format", default="auto",
                    choices=["auto", "voc", "coco", "yolo", "yolo-split"])
    ap.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例，默认 0.15")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    ap.add_argument("--copy-mode", choices=["copy", "hardlink"], default="hardlink",
                    help="图片搬运方式，默认硬链接（同盘瞬间完成，不占额外空间）")
    ap.add_argument("--drop-rotations", action="store_true",
                    help="丢弃旋转副本，只保留原图（划分时已保证同源不跨集，一般不需要）")
    ap.add_argument("--force", action="store_true", help="输出目录非空时强制覆盖")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个标注，用于快速试跑")
    args = ap.parse_args()

    src = Path(args.src).expanduser().resolve()
    dst = Path(args.dst).expanduser().resolve()
    if not src.is_dir():
        print(f"[FATAL] 输入目录不存在：{src}")
        return 2

    fmt = args.format if args.format != "auto" else detect_format(src)
    args.fmt_used = fmt
    print(f"输入格式探测：{fmt}")
    if fmt == "unknown":
        print("[FATAL] 没找到 xml / json / txt 标注，请确认 --src 指向数据集根目录")
        return 2

    images = find_images(src)
    print(f"扫描到图片 {sum(len(v) for v in images.values())} 个文件")

    if fmt == "voc":
        records = read_voc(src, images, args.limit)
    elif fmt == "coco":
        records = read_coco(src, images)
    else:
        records = read_yolo(src, images)

    if args.drop_rotations:
        before = len(records)
        records = [r for r in records if not is_rotation_copy(r.stem)]
        print(f"丢弃旋转副本 {before - len(records)} 张，剩 {len(records)} 张")

    records = [r for r in records if r.boxes]
    if not records:
        print("[FATAL] 过滤后没有任何带框的图")
        return 2

    # 划分
    pre_split = {r.stem: r.fixed_split for r in records if r.fixed_split}
    if pre_split and fmt == "yolo-split":
        split_of = pre_split
        print(f"沿用数据集中已有的 train/val 划分（{len(pre_split)} 张）")
    else:
        split_of = assign_splits(records, args.val_ratio, args.seed)

    # 同源自检
    leak: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        leak[base_id(rec.stem)].add(split_of[rec.stem])
    leaked = {k: v for k, v in leak.items() if len(v) > 1}
    if leaked:
        print(f"[警告] {len(leaked)} 组同源图跨了 train/val，例如 {list(leaked)[:3]}")
    else:
        print("同源分组检查：通过（没有原图/旋转副本跨集）")

    n_tr = sum(1 for s in split_of.values() if s == "train")
    n_va = sum(1 for s in split_of.values() if s == "val")
    box_counter: Counter = Counter()
    for rec in records:
        for b in rec.boxes:
            box_counter[b[0]] += 1
    total = sum(box_counter.values())

    print("-" * 62)
    print(f"图 {len(records)} 张｜train {n_tr}｜val {n_va}｜框 {total} 个")
    print("各类别标注框数量:")
    for i, name in enumerate(CLASSES):
        c = box_counter.get(i, 0)
        print(f"  {i} {name:<16} {c:>6} 个框  {(c / total if total else 0) * 100:5.1f}%")
    warns = [r for r in records if r.note]
    if warns:
        print(f"[注意] {len(warns)} 张图有标注问题，前 5 条：")
        for rec in warns[:5]:
            print(f"  {rec.stem}: {rec.note}")

    if args.dry_run:
        print("[dry-run] 不写文件")
        return 0

    if dst.exists() and any(dst.iterdir()):
        if not args.force:
            print(f"[FATAL] 输出目录非空：{dst}\n        加 --force 覆盖，或换一个 --dst")
            return 2
        shutil.rmtree(dst)
    for split in ("train", "val"):
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    for rec in records:
        split = split_of[rec.stem]
        dst_img = dst / "images" / split / (rec.stem + rec.image.suffix)
        mode_used = place(rec.image, dst_img, args.copy_mode)
        lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in rec.boxes]
        (dst / "labels" / split / (rec.stem + ".txt")).write_text(
            "\n".join(lines) + "\n", encoding="utf-8")
        manifest.append({
            "split": split, "stem": rec.stem, "source": rec.image.name,
            "source_dir": rec.image.parent.name,
            "width": rec.width, "height": rec.height, "n_boxes": len(rec.boxes),
            "base_id": base_id(rec.stem), "is_rotation": int(is_rotation_copy(rec.stem)),
            "link": mode_used, "note": rec.note,
        })

    write_data_yaml(dst, src, n_tr, n_va)
    with (dst / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    rep = dst.parent / "reports" / "转换报告.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(build_report(records, split_of, args, len(leaked)), encoding="utf-8")

    print("-" * 62)
    print(f"已写出：{dst}")
    print(f"报告  ：{rep}")
    print("下一步：")
    print(f'  python tools\\check_dataset.py "{dst}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
