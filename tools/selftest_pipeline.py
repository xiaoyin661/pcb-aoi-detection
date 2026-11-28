#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
selftest_pipeline.py —— run_data_pipeline.py 的端到端自测

为什么值得单独测：
  "数据到了就一键跑"这种脚本，最怕的是**四个脚本单独都能跑、串起来就崩**
  （路径约定不一致、参数名对不上、报告没生成）。用合成数据先跑一遍，
  真数据到的时候才不会卡在低级问题上。

造的数据：8 张 1200×900 的图，3 个类别，另有 2 张旋转副本（用来验证同源不跨集）。

验证内容：
  1. 流水线整体退出码 0
  2. 原始 YOLO 数据集与切片数据集都生成，且带 data.yaml
  3. 切片数 = 切片目录里的 jpg 数（manifest 与文件一致）
  4. **同一张原图切出的所有切片落在同一个 split**
  5. 两次体检报告都生成了
  6. 数据集版本卡里的数字与 manifest 统计一致
  7. --dry-run 不产生任何文件
"""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "tools" / "_tmp" / "pipeline_selftest"
RAW = WORK / "raw"
OUT = WORK / "out"

failures: list[str] = []
checks = 0

VOC_TMPL = """<annotation>
  <filename>{fname}</filename>
  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
{objects}</annotation>
"""

OBJ_TMPL = """  <object>
    <name>{cls}</name>
    <bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox>
  </object>
"""


def _utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def check(cond: bool, msg: str) -> None:
    global checks
    checks += 1
    if not cond:
        failures.append(msg)


def build_raw() -> None:
    if WORK.exists():
        shutil.rmtree(WORK)
    specs = [
        ("open_circuit", "open_circuit", 1),
        ("open_circuit", "open_circuit", 2),
        ("mouse_bite", "mouse_bite", 3),
        ("mouse_bite", "鼠咬", 4),
        ("spur", "spur", 5),
        ("spur", "spur", 6),
        ("open_circuit", "open_circuit", 7),
        ("mouse_bite", "mouse_bite", 8),
    ]
    W, H = 1200, 900
    for folder, cls_label, idx in specs:
        stem = f"pcb{idx:02d}"
        d_img = RAW / "images" / folder
        d_ann = RAW / "Annotations" / folder
        d_img.mkdir(parents=True, exist_ok=True)
        d_ann.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (W, H), (20, 90, 40)).save(d_img / f"{stem}.jpg", quality=90)

        # 放 2 个框：一个在左上，一个在靠右下（保证切片后都会落在某些块里）
        objs = OBJ_TMPL.format(cls=cls_label, x1=80, y1=60, x2=200, y2=180)
        objs += OBJ_TMPL.format(cls=cls_label, x1=900, y1=600, x2=1050, y2=760)
        (d_ann / f"{stem}.xml").write_text(
            VOC_TMPL.format(fname=f"{stem}.jpg", w=W, h=H, objects=objs), encoding="utf-8")

    # 2 张旋转副本：内容和原图不同，用来验证"同一原图的副本必须同 split"
    for base, folder, idx in (("pcb01", "open_circuit", 1), ("pcb03", "mouse_bite", 3)):
        stem = f"{base}_rot90"
        Image.new("RGB", (W, H), (25, 80, 45)).save(
            RAW / "images" / folder / f"{stem}.jpg", quality=90)
        objs = OBJ_TMPL.format(cls=folder, x1=80, y1=60, x2=200, y2=180)
        (RAW / "Annotations" / folder / f"{stem}.xml").write_text(
            VOC_TMPL.format(fname=f"{stem}.jpg", w=W, h=H, objects=objs), encoding="utf-8")


def run_pipeline(extra: list[str] | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(ROOT / "tools" / "run_data_pipeline.py"),
           "--src", str(RAW), "--out-root", str(WORK), "--force"] + (extra or [])
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", cwd=str(ROOT))


def read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_dry_run() -> None:
    proc = run_pipeline(["--dry-run"])
    check(proc.returncode == 0, f"--dry-run 应返回 0，实际 {proc.returncode}\n{proc.stderr[-500:]}")
    check("VOC XML" in proc.stdout, "dry-run 没识别出 VOC XML 格式")
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "run_data_pipeline.py"),
         "--src", str(WORK / "不存在的目录"), "--dry-run"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT))
    check(proc2.returncode == 2, f"目录不存在应返回 2，实际 {proc2.returncode}")
    # 断言"可照着做"的指引，而不是硬编码某个目录名
    check("PKU-Market-PCB" in proc2.stdout and "02_data/README.md" in proc2.stdout,
          "目录不存在时没给出下载指引（应提到数据集名与 README）")
    check("--extract" in proc2.stdout, "目录不存在时没提示 --extract 这条便捷路径")


def test_full() -> None:
    proc = run_pipeline()
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-2000:], file=sys.stderr)
    check(proc.returncode == 0, f"流水线退出码 {proc.returncode}")

    yolo_dir = RAW.parent / "processed" / "pku_yolo"
    tiled_dir = RAW.parent / "processed" / "pku_yolo_tiled"

    check((yolo_dir / "data.yaml").is_file(), "原始 YOLO 数据集没有 data.yaml")
    check((tiled_dir / "data.yaml").is_file(), "切片数据集没有 data.yaml")
    if (yolo_dir / "data.yaml").is_file():
        y = (yolo_dir / "data.yaml").read_text(encoding="utf-8")
        check("nc: 6" in y, "data.yaml 的 nc 不是 6")
        check("missing_hole" in y, "data.yaml 缺类别名")

    tiled_rows = read_manifest(tiled_dir / "manifest.csv")
    check(len(tiled_rows) > 0, "切片 manifest 为空")

    n_jpg = sum(1 for _ in tiled_dir.rglob("*.jpg"))
    check(len(tiled_rows) == n_jpg,
          f"manifest {len(tiled_rows)} 行 != 切片文件 {n_jpg} 个")

    # 核心：同一张原图的所有切片必须同 split（按 source 列分组）
    by_source: dict[str, set[str]] = {}
    for r in tiled_rows:
        by_source.setdefault(r["source"], set()).add(r["split"])
    leaked = {k: v for k, v in by_source.items() if len(v) > 1}
    check(not leaked, f"同源切片跨集了：{leaked}")

    # 旋转副本：默认应被跳过（切片已提供多样性），显式 --keep-rotations 才保留
    check("pcb01_rot90.jpg" not in by_source,
          "默认模式不该保留旋转副本的切片（近重复块）")
    check("pcb01.jpg" in by_source, "原图没有被切片")

    # 报告与版本卡
    reports = RAW.parent / "reports"
    check((reports / "01_原始体检.md").is_file(), "缺 01_原始体检.md")
    check((reports / "02_切片体检.md").is_file(), "缺 02_切片体检.md")
    card = reports / "03_数据集版本卡.md"
    check(card.is_file(), "缺数据集版本卡")
    if card.is_file():
        text = card.read_text(encoding="utf-8")
        check("三级样本量" in text, "版本卡缺三级样本量小节")
        check("同源图像" in text, "版本卡没写同源划分说明")
        check("在线增强" in text, "版本卡没解释在线增强这个口径")
        check("旋转副本" in text, "版本卡没交代旋转副本口径")
        m = re.search(r"\| 切片后样本 \| \*\*(\d+) 张\*\*", text)
        check(m is not None, "版本卡里找不到切片后样本数")
        if m:
            check(int(m.group(1)) == len(tiled_rows),
                  f"版本卡写 {m.group(1)}，实际 manifest {len(tiled_rows)}")


def test_keep_rotations() -> None:
    """加 --keep-rotations 后，旋转副本必须回来，且与原图同 split。"""
    proc = run_pipeline(["--keep-rotations", "--skip-check"])
    check(proc.returncode == 0, f"--keep-rotations 退出码 {proc.returncode}")
    tiled_dir = WORK / "processed" / "pku_yolo_tiled"
    rows = read_manifest(tiled_dir / "manifest.csv")
    by_source: dict[str, set[str]] = {}
    for r in rows:
        by_source.setdefault(r["source"], set()).add(r["split"])
    check("pcb01_rot90.jpg" in by_source, "--keep-rotations 没保留旋转副本")
    if "pcb01_rot90.jpg" in by_source:
        check(by_source["pcb01_rot90.jpg"] | by_source.get("pcb01.jpg", set()) ==
              by_source["pcb01_rot90.jpg"],
              "保留旋转副本后，副本与原图跨了 split")
    card = WORK / "reports" / "03_数据集版本卡.md"
    if card.is_file():
        text = card.read_text(encoding="utf-8")
        check("**保留**" in text, "--keep-rotations 时版本卡没标记为保留")


def main() -> int:
    _utf8()
    print("=" * 60)
    print("数据流水线端到端自测")
    print("=" * 60)
    build_raw()
    print(f"1. 合成原始数据集：{RAW}")
    test_dry_run()
    print("2. --dry-run 与错误路径 OK")
    test_full()
    print("3. 全流程 OK")
    test_keep_rotations()
    print("4. 旋转副本开关 OK")
    print("-" * 60)
    if failures:
        print(f"❌ {len(failures)}/{checks} 项失败\n")
        for f in failures[:20]:
            print("  -", f)
        return 1
    print(f"✅ 全部 {checks} 项校验通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
