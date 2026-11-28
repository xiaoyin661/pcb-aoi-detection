#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
selftest_tile.py  —  tile_dataset.py 的自测

不依赖真实数据集：现场造一张 1000x800 的合成图 + 精确已知的 YOLO 标注，
跑完切块后逐块核对坐标换算是否正确。

造的数据：
    图 case1.jpg  1000 x 800
      box A  像素 (500,300)-(600,400)   类别0   完整落在块内，不被裁
      box B  像素 (600,300)-(660,400)   类别1   跨块边界，在 x0=0 的块里被裁到 640
      box C  像素 (198,158)-(202,162)   类别2   只有 4x4 像素，应被 --min-box-px 丢掉
    图 case2_rot90.jpg  同尺寸副本      应被当作旋转副本跳过

切块参数：--tile 640 --overlap 0.2 → 步长 512
    1000-640=360 → xs = [0, 360]
     800-640=160 → ys = [0, 160]
    共 4 块，预期每块有 A、B 两个框（合计 8 个），C 被丢弃。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

def _utf8() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass


_utf8()

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "tools" / "_tmp" / "tile_selftest"
SRC = WORK / "src"
DST = WORK / "dst"

W, H = 1000, 800

# 期望值：(x0, y0) -> [(cls, cx, cy, w, h), ...]
EXPECTED = {
    (0, 0): [
        (0, 550 / 640, 350 / 640, 100 / 640, 100 / 640),
        (1, 620 / 640, 350 / 640, 40 / 640, 100 / 640),   # 被裁：x 到 640 为止
    ],
    (360, 0): [
        (0, 190 / 640, 350 / 640, 100 / 640, 100 / 640),
        (1, 270 / 640, 350 / 640, 60 / 640, 100 / 640),   # 未被裁
    ],
    (0, 160): [
        (0, 550 / 640, 190 / 640, 100 / 640, 100 / 640),
        (1, 620 / 640, 190 / 640, 40 / 640, 100 / 640),
    ],
    (360, 160): [
        (0, 190 / 640, 190 / 640, 100 / 640, 100 / 640),
        (1, 270 / 640, 190 / 640, 60 / 640, 100 / 640),
    ],
}

TOL = 2e-6
failures: list[str] = []
checks = 0


def check(cond: bool, msg: str) -> None:
    global checks
    checks += 1
    if not cond:
        failures.append(msg)


def build_dataset() -> None:
    if WORK.exists():
        shutil.rmtree(WORK)
    (SRC / "images" / "train").mkdir(parents=True)
    (SRC / "images" / "val").mkdir(parents=True)
    (SRC / "labels" / "train").mkdir(parents=True)
    (SRC / "labels" / "val").mkdir(parents=True)

    img = Image.new("RGB", (W, H), (30, 120, 60))
    for box, color in (
        ((500, 300, 600, 400), (220, 40, 40)),
        ((600, 300, 660, 400), (40, 40, 220)),
        ((198, 158, 202, 162), (240, 220, 40)),
    ):
        for y in range(box[1], box[3]):
            for x in range(box[0], box[2]):
                img.putpixel((x, y), color)
    img.save(SRC / "images" / "train" / "case1.jpg", quality=100)

    # 旋转副本：故意给一个明显的框，用来证明它被整张跳过
    img.copy().save(SRC / "images" / "train" / "case2_rot90.jpg", quality=100)

    (SRC / "labels" / "train" / "case1.txt").write_text(
        "0 0.55 0.4375 0.1 0.125\n"
        "1 0.63 0.4375 0.06 0.125\n"
        "2 0.2 0.2 0.004 0.005\n",
        encoding="utf-8",
    )
    (SRC / "labels" / "train" / "case2_rot90.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )

    # val 放一张干净的背景图，测负样本逻辑
    Image.new("RGB", (500, 400), (10, 10, 10)).save(SRC / "images" / "val" / "bg.jpg", quality=100)
    (SRC / "labels" / "val" / "bg.txt").write_text("", encoding="utf-8")

    (SRC / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnc: 3\n"
        "names:\n  0: open_circuit\n  1: short\n  2: spur\n",
        encoding="utf-8",
    )


def run_tiler(neg_ratio: str = "0.10") -> str:
    cmd = [
        sys.executable, str(ROOT / "tools" / "tile_dataset.py"),
        "--src", str(SRC), "--dst", str(DST),
        "--tile", "640", "--overlap", "0.2",
        "--min-box-px", "8", "--neg-ratio", neg_ratio, "--seed", "42",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(f"切块脚本退出码 {proc.returncode}")
    return proc.stdout


def parse_label(p: Path) -> list[tuple[int, float, float, float, float]]:
    out = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            out.append((int(parts[0]), *(float(x) for x in parts[1:5])))
    return out


def verify_tiles() -> None:
    lbl_dir = DST / "labels" / "train"
    produced = {p.stem for p in lbl_dir.glob("*.txt")}

    for (x0, y0), expected in EXPECTED.items():
        stem = f"case1__x{x0}_y{y0}"
        check(stem in produced, f"缺少块 {stem}（实际产出 {sorted(produced)}）")
        if stem not in produced:
            continue
        got = sorted(parse_label(lbl_dir / (stem + ".txt")))
        check(len(got) == len(expected),
              f"{stem}: 框数 {len(got)} != 期望 {len(expected)} -> {got}")
        for got_box, exp_box in zip(got, sorted(expected)):
            check(got_box[0] == exp_box[0],
                  f"{stem}: 类别 {got_box[0]} != {exp_box[0]}")
            for name, gv, ev in zip(("cx", "cy", "w", "h"), got_box[1:], exp_box[1:]):
                check(abs(gv - ev) < TOL,
                      f"{stem}: {name} {gv:.7f} != 期望 {ev:.7f}")

    # 旋转副本必须整张跳过
    check(not any(s.startswith("case2_rot90") for s in produced),
          f"旋转副本 case2_rot90 未被跳过：{[s for s in produced if 'rot' in s]}")

    # 小框必须被丢弃
    for p in lbl_dir.glob("case1__*.txt"):
        check(all(b[0] != 2 for b in parse_label(p)),
              f"{p.name}: 4x4 的小框没有被丢弃")

    # 每块尺寸应为 640x640
    for p in (DST / "images" / "train").glob("case1__*.jpg"):
        with Image.open(p) as im:
            check(im.size == (640, 640), f"{p.name}: 尺寸 {im.size} != (640, 640)")

    # data.yaml 必须写出正确 nc
    y = (DST / "data.yaml").read_text(encoding="utf-8")
    check("nc: 3" in y, f"data.yaml 的 nc 不对：{y}")
    check("open_circuit" in y, "data.yaml 缺少类别名")

    # manifest 行数应等于块数
    mf = (DST / "manifest.csv").read_text(encoding="utf-8-sig").strip().splitlines()
    n_tiles = len(list((DST / "images" / "train").glob("*.jpg"))) + len(list((DST / "images" / "val").glob("*.jpg")))
    check(len(mf) - 1 == n_tiles, f"manifest 行数 {len(mf) - 1} != 块数 {n_tiles}")


def verify_neg_ratio() -> None:
    """--neg-ratio 0 时，纯背景图不应产出块。"""
    if DST.exists():
        shutil.rmtree(DST)
    run_tiler(neg_ratio="0")
    val_imgs = list((DST / "images" / "val").glob("*.jpg")) if (DST / "images" / "val").exists() else []
    check(len(val_imgs) == 0, f"--neg-ratio 0 时仍写出了 {len(val_imgs)} 个背景块")
    # 训练集不受影响
    check(len(list((DST / "images" / "train").glob("case1__*.jpg"))) == 4,
          "负样本率设为 0 时，缺陷块数量不该变化")


def main() -> int:
    print("=" * 60)
    print("tile_dataset.py 自测")
    print("=" * 60)
    build_dataset()
    print("1. 合成数据集已生成:", SRC)
    run_tiler()
    print("2. 切块完成:", DST)
    verify_tiles()
    print("3. 坐标换算 / 裁剪 / 旋转去重 / 小框丢弃 校验完毕")
    verify_neg_ratio()
    print("4. 负样本采样校验完毕")

    print("-" * 60)
    if failures:
        print(f"❌ {len(failures)}/{checks} 项失败\n")
        for f in failures[:30]:
            print("  -", f)
        return 1
    print(f"✅ 全部 {checks} 项校验通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
