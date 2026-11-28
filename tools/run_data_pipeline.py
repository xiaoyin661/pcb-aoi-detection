#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_data_pipeline.py —— 数据工程流水线（一条命令从原始标注跑到可训练数据集）

为什么需要它：
  A 组有四个独立脚本（转换 / 体检 / 切块 / 再体检）。数据一到手，
  如果一条条手动跑，容易漏步骤、参数不一致、报告散落各处。
  这个脚本把它们串起来，顺序固定、参数集中在命令行、最后自动生成**数据集版本卡**。

流水线：
    原始标注 ──voc2yolo──> 标准 YOLO 数据集 ──体检──> 原始体检报告
                                   │
                                   └──tile_dataset──> 切块数据集 ──体检──> 切片体检报告
                                                            │
                                                            └──> 数据集版本卡（三级数字）

用法：
    # 正式跑
    python tools/run_data_pipeline.py --src 02_data/raw/PKU-Market-PCB

    # 先空跑，只检查输入结构对不对
    python tools/run_data_pipeline.py --src 02_data/raw/PKU-Market-PCB --dry-run

产物：
    02_data/processed/pku_yolo/          原始分辨率的 YOLO 数据集
    02_data/processed/pku_yolo_tiled/    切块后的训练数据集
    02_data/reports/01_原始体检.md
    02_data/reports/02_切片体检.md
    02_data/reports/03_数据集版本卡.md   ← 写论文与答辩直接引用
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
DATA = ROOT / "02_data"
PROCESSED = DATA / "processed"
REPORTS = DATA / "reports"


def enable_utf8_console() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def run(cmd: list[str], label: str) -> bool:
    print()
    print("=" * 74)
    print(f"▶ {label}")
    print("=" * 74)
    print("$ " + " ".join(cmd))
    print("-" * 74)
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        print(f"\n✗ {label} 失败，退出码 {proc.returncode}")
        return False
    return True


def count_manifest(manifest: Path) -> dict:
    """从 manifest.csv 统计：总行数、各 split 数、框数、有框的行数。"""
    out = {"rows": 0, "train": 0, "val": 0, "boxes": 0, "with_boxes": 0}
    if not manifest.is_file():
        return out
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out["rows"] += 1
            split = (row.get("split") or "").strip()
            if split in ("train", "val"):
                out[split] += 1
            try:
                n = int(float(row.get("n_boxes") or 0))
            except ValueError:
                n = 0
            out["boxes"] += n
            if n > 0:
                out["with_boxes"] += 1
    return out


def detect_format(root: Path) -> str:
    n_xml = sum(1 for _ in root.rglob("*.xml"))
    n_json = sum(1 for p in root.rglob("*.json") if p.stat().st_size > 2048)
    n_txt = sum(1 for p in root.rglob("*.txt") if p.name not in ("data.yaml", "classes.txt"))
    if n_xml:
        return f"VOC XML（{n_xml} 个）"
    if n_json:
        return f"COCO JSON（{n_json} 个）"
    if n_txt:
        return f"YOLO TXT（{n_txt} 个）"
    return "未识别"


def write_version_card(path: Path, args, raw: Path, yolo: dict, tiled: dict,
                       fmt: str, ok: bool) -> None:
    L: list[str] = []
    A = L.append
    A("# 数据集版本卡\n")
    A(f"> 由 `tools/run_data_pipeline.py` 于 {datetime.now():%Y-%m-%d %H:%M} 自动生成\n")
    A("## 一、来源\n")
    A("| 项 | 内容 |")
    A("| --- | --- |")
    A("| 数据集 | PKU-Market-PCB (HRIPCB) |")
    A("| 发布方 | 北京大学深圳研究生院 智能机器人开放实验室（HRI Lab） |")
    A("| 文献 | Huang W, Wei P. *HRIPCB: a challenging dataset for PCB defects detection "
      "and classification*. The Journal of Engineering, 2020, 2020(13): 303-309 |")
    A("| 原始目录 | `" + raw.as_posix() + "` |")
    A(f"| 原始标注格式 | {fmt} |")
    A("| 类别 | missing_hole / mouse_bite / open_circuit / short / spur / spurious_copper |")
    A("")

    A("## 二、三级样本量（答辩口径，三个数字不能混）\n")
    A("| 层级 | 数量 | 说明 |")
    A("| --- | --- | --- |")
    A(f"| 原始图像 | {yolo['rows']} 张 | 高清原图直接转 YOLO 格式 |")
    A(f"| 切片后样本 | **{tiled['rows']} 张** | {args.tile}×{args.tile}、重叠 {args.overlap:.0%} |")
    A(f"| 其中有缺陷的切片 | {tiled['with_boxes']} 张 | 其余为负样本（背景块） |")
    A(f"| 标注框总数 | {tiled['boxes']} 个 | 切片坐标系下的框 |")
    A("")
    A("> **关于「增强后 1 万+」怎么说**：YOLO11 的 Mosaic、随机翻转、色彩扰动都是**训练时在线增强**，")
    A("> 不会把图片复制成多份存到磁盘。所以对外表述应该是"
      "「训练样本 " + f"{tiled['rows']}" + " 张，训练过程中在线做 Mosaic / 翻转 / 色彩增强」，")
    A("> 而不是「我有一万张增强后的图」。前者可查证，后者一问就穿。\n")

    A("## 三、旋转副本的处理（口径一致性关键）\n")
    if args.keep_rotations:
        A("| 项 | 取值 |")
        A("| --- | --- |")
        A("| 是否保留旋转副本 | **保留** |")
        A("")
        A("PKU-Market-PCB 除 693 张原图外，还发布 693 张旋转副本（合计 1386 张）。"
          "本次切片**保留了副本**，因此切片数包含副本贡献的块。")
    else:
        A("| 项 | 取值 |")
        A("| --- | --- |")
        A("| 是否保留旋转副本 | **跳过**（默认） |")
        A("")
        A("PKU-Market-PCB 除 693 张原图外，还发布 693 张旋转副本（合计 1386 张）。"
          "切片阶段默认**只切原图**：重叠切片本身已经提供了位置与尺度多样性，"
          "再叠旋转副本会产生大量近重复块，既抬高样本数虚高，也容易让验证集混入训练集近邻。")
        A("")
        A("> **对外表述要一致**：「数据集共 1386 张图像（含 693 张旋转副本），"
          "本课题在切片阶段只使用 693 张原图，切出 "
          f"{tiled['rows']} 张训练样本」。不要一边说 1386 一边说切片数，两个数会被追问。")
    A("")

    A("## 四、划分\n")
    A("| 子集 | 数量 | 占比 |")
    A("| --- | --- | --- |")
    tr, va = tiled["train"], tiled["val"]
    tot = max(1, tr + va)
    A(f"| 训练集 | {tr} | {tr / tot:.1%} |")
    A(f"| 验证集 | {va} | {va / tot:.1%} |")
    A("")
    A("> 划分以**同源图像**为单位：同一张原图切出的切片、以及它的旋转副本，全部落在同一个子集。")
    A("> 若按切片随机划分，验证集会混入训练集的近邻切片，指标被系统性高估。\n")

    A("## 五、处理参数\n")
    A("| 参数 | 取值 |")
    A("| --- | --- |")
    A(f"| 切片尺寸 | {args.tile} × {args.tile} |")
    A(f"| 重叠率 | {args.overlap:.0%}（步长 {int(round(args.tile * (1 - args.overlap)))}） |")
    A(f"| 最小框短边 | {args.min_box_px} px |")
    A(f"| 负样本保留率 | {args.neg_ratio:.0%} |")
    A(f"| 随机种子 | {args.seed} |")
    A("")

    A("## 六、产物路径\n")
    A("| 内容 | 路径 |")
    A("| --- | --- |")
    A(f"| 原始分辨率数据集 | `{(PROCESSED / 'pku_yolo').as_posix()}` |")
    A(f"| 切块数据集（训练用） | `{(PROCESSED / 'pku_yolo_tiled').as_posix()}` |")
    A(f"| 原始体检报告 | `{(REPORTS / '01_原始体检.md').as_posix()}` |")
    A(f"| 切片体检报告 | `{(REPORTS / '02_切片体检.md').as_posix()}` |")
    A("")

    if ok:
        A("## 七、结论\n")
        if tiled["rows"] >= 10000:
            A(f"✅ 切片样本量 {tiled['rows']} ≥ 10000，达到答辩口径要求。")
        else:
            A(f"⚠️ 切片样本量 {tiled['rows']} < 10000。可调大 `--overlap`（如 0.35）"
              "或调小 `--min-box-px` 重跑，**不要用复制粘贴凑数**。")
        A("")
        A("下一步：把 `pku_yolo_tiled` 打包上传云端，按 `03_training/云端训练指南.md` 跑基线。")
    else:
        A("## 七、状态\n")
        A("⚠️ 流水线未完整跑通，请查看上面的失败阶段。")
    A("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def find_partial_downloads(root: Path) -> list[Path]:
    """找百度网盘/浏览器留下的未完成下载痕迹。"""
    out: list[Path] = []
    for pat in ("*.downloading", "*.baiduyun.*", "*.crdownload", "*.part", "*.tmp"):
        out.extend(root.glob(pat))
    return sorted(set(out))


def prepare_source(raw: Path, want_extract: bool) -> Path | None:
    """把 --src 指向的东西变成一个装图片的目录。

    三种情形，都要给出**能照着做**的下一步，而不是一句"目录不存在"：
      1. 目录已存在且里面有东西        → 直接用
      2. 目录不存在但有 *.downloading  → 下载未完成，报大小并提示等它下完
      3. 目录不存在但有 *.zip          → 有 --extract 就校验完整性后解压，否则提示加参数
    """
    if raw.is_dir():
        partial = find_partial_downloads(raw)
        if partial:
            print("\n[WARN] 目录里有未完成的下载文件：")
            for p in partial:
                print(f"       {p.name}  ({p.stat().st_size / 1024 / 1024:,.0f} MB)")
            print("       这些文件不是有效数据，会被忽略；下载完成后再跑一次。")
        return raw

    # 目录不存在：看它的父目录里有没有压缩包或半截文件
    # 只看父目录，不要乱翻别处——否则 --src 写错时会报出无关文件的错误信息
    search_dirs = [raw.parent]
    for d in search_dirs:
        if not d.is_dir():
            continue
        # 情形 2：下载未完成
        partial = find_partial_downloads(d)
        if partial:
            print("\n[FATAL] 数据还没下载完。")
            for p in partial:
                print(f"        {p.name}  当前 {p.stat().st_size / 1024 / 1024:,.0f} MB")
            print("        百度网盘里显示 100% 且文件名去掉了 .baiduyun.p.downloading 才算完成。")
            print("        下完后重跑本命令（或加 --extract 自动解压）。")
            return None
        # 情形 3：有 zip
        zips = sorted(d.glob("*.zip"))
        if not zips:
            continue
        # 优先挑与 --src 同名的压缩包；只有一个就直接用；多个且都对不上则列出来让用户指定
        match = [z for z in zips if z.stem == raw.name]
        if match:
            zips = match
        elif len(zips) > 1:
            print(f"\n[FATAL] {d} 里有多个压缩包，无法判断用哪个：")
            for z in zips:
                print(f"        {z.name}  ({z.stat().st_size / 1048576:,.0f} MB)")
            print("        用 --src 指定要解压的那个（不带 .zip），例如：")
            print(f"          --src {d / zips[0].stem} --extract")
            return None
        tgt = d / zips[0].stem
        if not want_extract:
            print(f"\n[FATAL] 找不到目录 {raw.name}，但发现压缩包 {zips[0].name}。")
            print(f"        加 --extract 让流水线自动解压到 {tgt}，")
            print(f"        或自己解压后把 --src 指向解压出来的目录。")
            return None
        print(f"\n[解压] {zips[0].name} → {tgt}")
        try:
            with zipfile.ZipFile(zips[0]) as z:
                bad = z.testzip()
                if bad is not None:
                    print(f"[FATAL] 压缩包损坏，第一个坏文件：{bad}")
                    print("        通常是下载没下完，请重新下载。")
                    return None
                n = len(z.namelist())
                print(f"       校验通过，{n} 个条目，开始解压…")
                z.extractall(tgt)
        except zipfile.BadZipFile:
            size = zips[0].stat().st_size
            human = f"{size / 1048576:,.1f} MB" if size >= 1048576 else f"{size / 1024:,.0f} KB"
            print(f"\n[FATAL] {zips[0].name} 不是完整的 ZIP（{human}）。")
            print("        说明文件还没下完或下载中断，请在网盘里续传完成后再试。")
            return None
        except OSError as e:
            print(f"\n[FATAL] 解压失败：{e}")
            print("        常见原因：磁盘空间不足、压缩包被其他程序占用。")
            return None
        print(f"[解压] 完成，共解出 {sum(1 for _ in tgt.rglob('*'))} 个文件/目录")
        return tgt

    print("\n[FATAL] 原始目录不存在，也没找到可解压的压缩包。")
    print(f"        期望路径：{raw}")
    print("        本课题用的是 PKU-Market-PCB（HRIPCB），下载地址与提取码见 02_data/README.md。")
    print("        下完把压缩包放到 02_data/raw/ 下，然后二选一：")
    print("          A. 自己解压，再跑：python tools/run_data_pipeline.py --src 02_data/raw/PKU-Market-PCB")
    print("          B. 不解压，加参数：python tools/run_data_pipeline.py --src 02_data/raw/VOC_PCB --extract")
    return None


def main() -> int:
    enable_utf8_console()
    ap = argparse.ArgumentParser(description="数据工程流水线：转换 → 体检 → 切块 → 再体检 → 版本卡")
    ap.add_argument("--src", default=str(DATA / "raw" / "PKU-Market-PCB"),
                    help="原始数据集根目录")
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--no-tile", action="store_true",
                    help="跳过切块：图像本身已是缺陷居中裁剪图时使用（当前 PKU 数据集属于这种）")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--min-box-px", type=float, default=8.0)
    ap.add_argument("--neg-ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="覆盖已存在的 processed 目录")
    ap.add_argument("--dry-run", action="store_true", help="只检查输入结构，不真正执行")
    ap.add_argument("--skip-check", action="store_true", help="跳过两次体检（更快）")
    ap.add_argument("--keep-rotations", action="store_true",
                    help="切片时保留旋转副本（默认跳过，避免近重复块）")
    ap.add_argument("--out-root", default=str(DATA),
                    help="产物根目录，默认 02_data（其下建 processed/ 与 reports/）")
    ap.add_argument("--extract", action="store_true",
                    help="若 --src 不存在但同目录有 *.zip，校验完整后自动解压")
    args = ap.parse_args()

    global PROCESSED, REPORTS
    out_root = Path(args.out_root).expanduser().resolve()
    PROCESSED = out_root / "processed"
    REPORTS = out_root / "reports"

    raw = Path(args.src).expanduser().resolve()
    print("=" * 74)
    print("数据工程流水线")
    print("=" * 74)
    print(f"原始目录 : {raw}")

    raw = prepare_source(raw, args.extract)
    if raw is None:
        return 2

    fmt = detect_format(raw)
    n_img = sum(1 for p in raw.rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
    print(f"标注格式 : {fmt}")
    print(f"图片数量 : {n_img}")
    print(f"切片参数 : {args.tile}px / 重叠 {args.overlap:.0%} / 最小框 {args.min_box_px}px "
          f"/ 负样本 {args.neg_ratio:.0%}")

    if fmt == "未识别":
        print("\n[FATAL] 目录里没找到 xml / json / txt 标注文件。")
        print("        可能解压层级不对（多套了一层文件夹），请检查目录结构。")
        return 2
    if n_img == 0:
        print("\n[FATAL] 目录里没有图片。")
        return 2

    if args.dry_run:
        print("\n[dry-run] 输入结构检查通过，未执行任何转换。")
        print("          去掉 --dry-run 即开始正式处理。")
        return 0

    yolo_dir = PROCESSED / "pku_yolo"
    tiled_dir = PROCESSED / "pku_yolo_tiled"
    REPORTS.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    # ---- 1. 转换 ----
    cmd = [py, str(TOOLS / "voc2yolo.py"), "--src", str(raw), "--dst", str(yolo_dir)]
    if args.force:
        cmd.append("--force")
    if not run(cmd, "第 1 步 / 4　标注格式统一（voc2yolo.py）"):
        write_version_card(REPORTS / "03_数据集版本卡.md", args, raw, count_manifest(yolo_dir / "manifest.csv"),
                           {"rows": 0, "train": 0, "val": 0, "boxes": 0, "with_boxes": 0},
                           fmt, ok=False)
        return 1

    # ---- 2. 体检 ----
    if not args.skip_check:
        run([py, str(TOOLS / "check_dataset.py"), str(yolo_dir),
             "--report", str(REPORTS / "01_原始体检.md")],
            "第 2 步 / 4　原始数据集体检（check_dataset.py）")

    # ---- 3+4. 切块与再体检（--no-tile 时整段跳过）----
    if args.no_tile:
        tiled_dir = yolo_dir
        print("\n[--no-tile] 跳过切块：图像本身已是缺陷居中裁剪图，"
              "600→640 几乎无损，直接以转换结果作为训练集。")
        print("            需要切块（例如整板大图数据）时去掉该参数。")
    else:
        cmd = [py, str(TOOLS / "tile_dataset.py"), "--src", str(yolo_dir), "--dst", str(tiled_dir),
               "--tile", str(args.tile), "--overlap", str(args.overlap),
               "--min-box-px", str(args.min_box_px), "--neg-ratio", str(args.neg_ratio),
               "--seed", str(args.seed)]
        if args.keep_rotations:
            cmd.append("--keep-rotations")
        if not run(cmd, "第 3 步 / 4　高清图切块（tile_dataset.py）"):
            write_version_card(REPORTS / "03_数据集版本卡.md", args, raw, count_manifest(yolo_dir / "manifest.csv"),
                               {"rows": 0, "train": 0, "val": 0, "boxes": 0, "with_boxes": 0},
                               fmt, ok=False)
            return 1

        if not args.skip_check:
            run([py, str(TOOLS / "check_dataset.py"), str(tiled_dir),
                 "--report", str(REPORTS / "02_切片体检.md")],
                "第 4 步 / 4　切片数据集体检（check_dataset.py）")

    # ---- 汇总 ----
    yolo = count_manifest(yolo_dir / "manifest.csv")
    tiled = count_manifest(tiled_dir / "manifest.csv")
    card = REPORTS / "03_数据集版本卡.md"
    write_version_card(card, args, raw, yolo, tiled, fmt, ok=True)

    print()
    print("=" * 74)
    print("流水线完成")
    print("=" * 74)
    print(f"原始图像      : {yolo['rows']} 张（train {yolo['train']} / val {yolo['val']}）")
    print(f"切片后样本    : {tiled['rows']} 张（train {tiled['train']} / val {tiled['val']}）")
    print(f"其中有缺陷    : {tiled['with_boxes']} 张")
    print(f"标注框总数    : {tiled['boxes']} 个")
    print(f"旋转副本      : {'保留' if args.keep_rotations else '跳过（默认，切片已提供多样性）'}")
    print(f"数据集版本卡  : {card}")
    print("-" * 74)
    if tiled["rows"] >= 10000:
        print(f"✅ 样本量 {tiled['rows']} ≥ 10000，够答辩口径了")
    else:
        print(f"⚠️  样本量 {tiled['rows']} < 10000，建议 --overlap 0.35 或 --min-box-px 6 重跑")
    print("下一步：python tools\\aggregate_experiments.py  （训练完成后用）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
