#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_app_icon.py —— 生成桌面端软件图标

输出 `04_system/assets/app.ico`（16/24/32/48/64/128/256 多尺寸）与同目录 `app.png`（512，用于文档）。

设计：深蓝底（与界面 NAVY #1F3864 一致）+ 浅蓝走线 + 焊盘过孔 + 一个红色检测框，
远看是"电路板 + 框选"，小到 16px 也能分辨。避免用汉字——16px 下必然糊成一团。

用法：
    python tools\\make_app_icon.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "04_system" / "assets"

NAVY = (31, 56, 100)
NAVY_DARK = (24, 43, 78)
TRACE = (127, 168, 216)
TRACE_DIM = (86, 122, 168)
PAD = (198, 219, 240)
RED = (229, 57, 53)
S = 1024  # 画布边长，最后再降采样


def draw_icon() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # 圆角底板
    d.rounded_rectangle((32, 32, S - 32, S - 32), radius=180, fill=NAVY)

    # 走线：45° 折线，模拟 PCB 布线
    w = 34
    traces = [
        [(150, 250), (400, 250), (520, 370), (520, 560)],
        [(150, 470), (300, 470), (380, 390), (700, 390)],
        [(700, 250), (700, 330), (820, 450), (820, 700)],
        [(260, 700), (420, 700), (520, 600), (700, 600)],
        [(150, 620), (250, 620), (330, 700), (330, 860)],
    ]
    for pts in traces:
        d.line(pts, fill=TRACE_DIM, width=w, joint="curve")

    # 焊盘：外环 + 内孔
    pads = [(150, 250), (520, 560), (700, 390), (330, 860), (820, 700), (260, 700)]
    for cx, cy in pads:
        r = 46
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=PAD)
        r2 = 20
        d.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), fill=NAVY)

    # 芯片方块（左上区域）
    d.rounded_rectangle((560, 700, 800, 860), radius=24, fill=NAVY_DARK,
                        outline=TRACE, width=14)
    for i in range(4):  # 引脚
        y = 730 + i * 34
        d.line([(520, y), (560, y)], fill=TRACE, width=14)
        d.line([(800, y), (840, y)], fill=TRACE, width=14)

    # 检测框：AOI 的语义所在
    box = (556, 196, 900, 540)
    d.rounded_rectangle(box, radius=26, outline=RED, width=30)
    # 四角加粗，做出"框住目标"的视觉
    arm, t = 90, 34
    x0, y0, x1, y1 = box
    for (ax, ay, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(ax, ay), (ax + dx * arm, ay)], fill=RED, width=t)
        d.line([(ax, ay), (ax, ay + dy * arm)], fill=RED, width=t)

    return img


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = draw_icon()
    sizes = [16, 24, 32, 48, 64, 128, 256]
    frames = [base.resize((s, s), Image.LANCZOS) for s in sizes]

    ico = OUT_DIR / "app.ico"
    frames[-1].save(ico, format="ICO", sizes=[(s, s) for s in sizes])
    base.resize((512, 512), Image.LANCZOS).save(OUT_DIR / "app.png")
    print(f"[OK] {ico}  ({ico.stat().st_size} 字节, 尺寸 {sizes})")
    print(f"[OK] {OUT_DIR / 'app.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())