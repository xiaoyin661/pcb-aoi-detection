#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
selftest_voc2yolo.py —— voc2yolo.py 的自测

造一个假的 VOC 数据集，故意带上旋转副本，用来验证四件事：
  1. VOC 像素框 -> YOLO 归一化框的换算正确（含 xmax 的"包含"语义）
  2. 类名归一化正确（'Open Circuit' / '鼠咬' 都能识别）
  3. 原图与它的旋转副本一定落在同一个 split（同源不跨集）
  4. data.yaml 的 nc / names 写对

期望值手算（imgA 800x600，bndbox xmin=100 ymin=50 xmax=199 ymax=149）：
  宽 = 199-100+1 = 100  -> w = 100/800 = 0.125
  高 = 149-50 +1 = 100  -> h = 100/600 = 0.1666667
  cx = (100 + 50)/800 = 0.1875
  cy = (50  + 50)/600 = 0.1666667
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "tools" / "_tmp" / "voc2yolo_selftest"
SRC = WORK / "src"
DST = WORK / "dst"

failures: list[str] = []
checks = 0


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


VOC_TMPL = """<annotation>
  <filename>{fname}</filename>
  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
  <object>
    <name>{cls}</name>
    <bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox>
  </object>
</annotation>
"""


def build() -> None:
    if WORK.exists():
        shutil.rmtree(WORK)
    # PKU-Market-PCB 的原始布局：Annotations/<类别>/ 与 images/<类别>/
    (SRC / "Annotations" / "open_circuit").mkdir(parents=True)
    (SRC / "Annotations" / "mouse_bite").mkdir(parents=True)
    (SRC / "images" / "open_circuit").mkdir(parents=True)
    (SRC / "images" / "mouse_bite").mkdir(parents=True)

    # imgA 800x600，类别写成人话 "Open Circuit"，应归一化到 open_circuit(2)
    Image.new("RGB", (800, 600), (0, 90, 0)).save(SRC / "images" / "open_circuit" / "imgA.jpg")
    (SRC / "Annotations" / "open_circuit" / "imgA.xml").write_text(
        VOC_TMPL.format(fname="imgA.jpg", w=800, h=600, cls="Open Circuit",
                        x1=100, y1=50, x2=199, y2=149), encoding="utf-8")

    # imgA 的旋转副本，标注故意给个不一样的框，验证它被分组跟着原图走
    Image.new("RGB", (800, 600), (0, 90, 0)).save(SRC / "images" / "open_circuit" / "imgA_rot90.jpg")
    (SRC / "Annotations" / "open_circuit" / "imgA_rot90.xml").write_text(
        VOC_TMPL.format(fname="imgA_rot90.jpg", w=800, h=600, cls="open_circuit",
                        x1=0, y1=0, x2=99, y2=99), encoding="utf-8")

    # imgB 640x480，类别写中文 "鼠咬"，应归一化到 mouse_bite(1)
    Image.new("RGB", (640, 480), (0, 60, 0)).save(SRC / "images" / "mouse_bite" / "imgB.jpg")
    (SRC / "Annotations" / "mouse_bite" / "imgB.xml").write_text(
        VOC_TMPL.format(fname="imgB.jpg", w=640, h=480, cls="鼠咬",
                        x1=100, y1=100, x2=163, y2=147), encoding="utf-8")

    # 再加 6 张独立图，保证 train/val 都非空
    (SRC / "images" / "spur").mkdir(parents=True, exist_ok=True)
    (SRC / "Annotations" / "spur").mkdir(parents=True, exist_ok=True)
    for i in range(6):
        name = f"pad{i}"
        Image.new("RGB", (640, 480), (10, 10, 10)).save(SRC / "images" / "spur" / f"{name}.jpg")
        (SRC / "Annotations" / "spur" / f"{name}.xml").write_text(
            VOC_TMPL.format(fname=f"{name}.jpg", w=640, h=480, cls="spur",
                            x1=10, y1=10, x2=59, y2=59), encoding="utf-8")


def run() -> str:
    cmd = [sys.executable, str(ROOT / "tools" / "voc2yolo.py"),
           "--src", str(SRC), "--dst", str(DST),
           "--val-ratio", "0.3", "--seed", "42", "--copy-mode", "copy"]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(f"voc2yolo 退出码 {proc.returncode}")
    return proc.stdout


def split_of_stem(stem: str) -> str | None:
    for split in ("train", "val"):
        if (DST / "labels" / split / (stem + ".txt")).exists():
            return split
    return None


def label_of(stem: str) -> list[list[float]]:
    for split in ("train", "val"):
        p = DST / "labels" / split / (stem + ".txt")
        if p.exists():
            return [[float(v) for v in line.split()] for line in
                    p.read_text(encoding="utf-8").strip().splitlines() if line.strip()]
    return []


def verify() -> None:
    # 1. 坐标换算
    boxes = label_of("imgA")
    check(len(boxes) == 1, f"imgA 应有 1 个框，实际 {boxes}")
    if boxes:
        cls, cx, cy, w, h = boxes[0]
        check(int(cls) == 2, f"imgA 类别应为 2(open_circuit)，实际 {int(cls)}")
        for name, got, exp in (("cx", cx, 0.1875), ("cy", cy, 1 / 6),
                               ("w", w, 0.125), ("h", h, 1 / 6)):
            check(abs(got - exp) < 1e-5, f"imgA {name}={got:.7f}，期望 {exp:.7f}")

    # 2. 中文类名归一化
    boxes_b = label_of("imgB")
    check(len(boxes_b) == 1, f"imgB 应有 1 个框，实际 {boxes_b}")
    if boxes_b:
        check(int(boxes_b[0][0]) == 1, f"imgB 类别应为 1(mouse_bite)，实际 {int(boxes_b[0][0])}")
        # xmin=100 xmax=163 -> 宽 64；640 宽
        check(abs(boxes_b[0][3] - 64 / 640) < 1e-5,
              f"imgB w={boxes_b[0][3]:.6f}，期望 {64 / 640:.6f}")

    # 3. 同源不跨集
    a, a_rot = split_of_stem("imgA"), split_of_stem("imgA_rot90")
    check(a is not None and a_rot is not None, f"imgA/imgA_rot90 未同时产出（{a}, {a_rot}）")
    check(a == a_rot, f"原图与旋转副本跨集了：imgA={a}, imgA_rot90={a_rot}")

    # 4. data.yaml
    y = (DST / "data.yaml").read_text(encoding="utf-8")
    check("nc: 6" in y, "data.yaml 的 nc 不是 6")
    for name in ("missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"):
        check(name in y, f"data.yaml 缺少类别 {name}")

    # 5. 两张 split 都非空
    n_tr = len(list((DST / "images" / "train").glob("*.jpg")))
    n_va = len(list((DST / "images" / "val").glob("*.jpg")))
    check(n_tr > 0 and n_va > 0, f"train={n_tr} val={n_va}，应都非空")
    check(n_tr + n_va == 9, f"总图数 {n_tr + n_va}，期望 9（2 原图 + 1 旋转副本 + 6 padding）")

    # 6. manifest 与图片数一致
    mf = (DST / "manifest.csv").read_text(encoding="utf-8-sig").strip().splitlines()
    check(len(mf) - 1 == n_tr + n_va, f"manifest {len(mf) - 1} 行 != 图数 {n_tr + n_va}")


def main() -> int:
    _utf8()
    print("=" * 60)
    print("voc2yolo.py 自测")
    print("=" * 60)
    build()
    print("1. 假 VOC 数据集:", SRC)
    run()
    print("2. 转换完成:", DST)
    verify()
    print("-" * 60)
    if failures:
        print(f"❌ {len(failures)}/{checks} 项失败\n")
        for f in failures:
            print("  -", f)
        return 1
    print(f"✅ 全部 {checks} 项校验通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
