#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
selftest_tiled.py —— 切片推理的几何与去重自测（不需要模型）

为什么要单独测这块：
  切片推理最容易错的地方不是"调模型"，而是**坐标映射**和**重叠区去重**。
  这两件事错了，框会整体偏移或被拆成两个，而程序照样"跑通"，很难发现。

验证内容：
  1. tile_origins 覆盖完整、最后一块贴边、无缝隙
  2. IoU 计算正确
  3. 贪心 NMS 行为正确
  4. merge_tile_detections：同一目标跨块重复 → 合并成 1 个（坐标回到原图）
     不同类别同位置 → 各自保留
     相邻但不同目标 → 各自保留
  5. 真实模型端到端（可选，用现有 yolo11n.pt 跑一张大图，只验证不报错、框在图内）
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "04_system" / "src"
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core.detector import (  # noqa: E402
    _iou_xyxy,
    merge_tile_detections,
    nms_indices,
    tile_origins,
)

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


def almost(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) < tol


# --------------------------------------------------------------------------
def test_tile_origins() -> None:
    check(tile_origins(640, 640, 512) == [0], "图恰好等于块大小时应只有 [0]")
    check(tile_origins(500, 640, 512) == [0], "图小于块大小时应只有 [0]")
    check(tile_origins(1000, 640, 512) == [0, 360], f"1000/640/512 应为 [0,360]，实际 {tile_origins(1000, 640, 512)}")

    # 起点是均匀分布的，具体数值不是重点；重点是没有缝、没有近乎重复的块
    for length in (1000, 1280, 2282, 3034, 3056):
        xs = tile_origins(length, 640, 512)
        span = length - 640
        check(xs[0] == 0, f"{length}: 起点必须从 0 开始，实际 {xs}")
        check(xs[-1] == span, f"{length}: 最后一块必须贴边（{span}），实际 {xs[-1]}")
        check(all(b > a for a, b in zip(xs, xs[1:])), f"{length}: 起点必须严格递增，实际 {xs}")

        gaps = [b - a for a, b in zip(xs, xs[1:])]
        check(all(g <= 512 for g in gaps), f"{length}: 有缝隙，间距 {gaps} 超过步长 512")

        # 均匀分布的关键好处：不能出现"几乎重合"的两块（间距应接近 step，而不是接近 0）
        if len(gaps) >= 1:
            check(min(gaps) >= 512 * 0.6,
                  f"{length}: 出现了近乎重复的切片，最小间距 {min(gaps)} 太小")

        covered = [False] * length
        for x0 in xs:
            for i in range(x0, min(x0 + 640, length)):
                covered[i] = True
        check(all(covered), f"{length}: 有 {covered.count(False)} 个像素没被任何块覆盖")


def test_iou() -> None:
    a = (0.0, 0.0, 100.0, 100.0)
    check(almost(_iou_xyxy(a, a), 1.0), "同一个框的 IoU 应为 1")
    check(almost(_iou_xyxy(a, (200.0, 200.0, 300.0, 300.0)), 0.0), "不相交时 IoU 应为 0")
    # 右移 50：交集 50x100=5000，并集 10000+10000-5000=15000 → 1/3
    check(almost(_iou_xyxy(a, (50.0, 0.0, 150.0, 100.0)), 1 / 3),
          f"半重叠 IoU 应为 1/3，实际 {_iou_xyxy(a, (50.0, 0.0, 150.0, 100.0))}")


def test_nms() -> None:
    boxes = [(0, 0, 100, 100), (5, 5, 105, 105), (500, 500, 600, 600)]
    scores = [0.9, 0.8, 0.7]
    keep = nms_indices(boxes, scores, 0.5)
    check(sorted(keep) == [0, 2], f"应保留 1、3 号框（下标 0、2），实际 {keep}")
    check(len(nms_indices([], [], 0.5)) == 0, "空输入应返回空")


def test_merge() -> None:
    # 目标在原图 (600,100)-(700,200)
    # 切片 A 起点 (0,0) 看到 (600,100,700,200)
    # 切片 B 起点 (512,0) 看到 (88,100,188,200)
    per_tile = [
        (0, 0, [(0, 600.0, 100.0, 700.0, 200.0, 0.90)]),
        (512, 0, [(0, 88.0, 100.0, 188.0, 200.0, 0.85)]),
    ]
    merged = merge_tile_detections(per_tile, iou_thres=0.5)
    check(len(merged) == 1, f"同一目标跨块应合并成 1 个，实际 {len(merged)}")
    if merged:
        cls, x1, y1, x2, y2, conf = merged[0]
        check(cls == 0, f"类别应为 0，实际 {cls}")
        check(almost(x1, 600.0) and almost(y1, 100.0) and almost(x2, 700.0) and almost(y2, 200.0),
              f"坐标映射回原图不对：({x1},{y1},{x2},{y2})，应为 (600,100,700,200)")
        check(almost(conf, 0.90), f"应保留高置信度的那个，实际 {conf}")

    # 不同类别、同一位置 → 各自保留
    per_tile2 = [
        (0, 0, [(0, 600.0, 100.0, 700.0, 200.0, 0.90)]),
        (512, 0, [(3, 88.0, 100.0, 188.0, 200.0, 0.80)]),
    ]
    merged2 = merge_tile_detections(per_tile2, iou_thres=0.5)
    check(len(merged2) == 2, f"不同类别同位置应各自保留，实际 {len(merged2)}")

    # 相邻但不同目标 → 都保留
    per_tile3 = [
        (0, 0, [(0, 100.0, 100.0, 200.0, 200.0, 0.9)]),
        (512, 0, [(0, 388.0, 300.0, 488.0, 400.0, 0.8)]),
    ]
    merged3 = merge_tile_detections(per_tile3, iou_thres=0.5)
    check(len(merged3) == 2, f"相邻不同目标应保留 2 个，实际 {len(merged3)}")
    check(any(almost(m[1], 900.0) for m in merged3), "第二个目标应映射到原图 x=900")

    # 空输入
    check(merge_tile_detections([]) == [], "空输入应返回空列表")
    check(merge_tile_detections([(0, 0, [])]) == [], "只有空切片时应返回空列表")


def test_should_tile() -> None:
    from core.detector import Detector

    d = Detector(weights=ROOT / "03_training" / "weights" / "yolo11n.pt", imgsz=640)
    check(d.should_tile(2282, 2248) is True, "2282x2248 的大图应切片")
    check(d.should_tile(640, 480) is False, "640x480 的小图不应切片")

    d2 = Detector(weights=ROOT / "03_training" / "weights" / "yolo11n.pt",
                  imgsz=640, enable_tiling=False)
    check(d2.should_tile(2282, 2248) is False, "关掉切片后大图也不切片")


def test_real_model() -> str:
    """可选：用现有权重跑一次真实切片推理，只验证不报错、框在图内。"""
    from core.detector import Detector
    from utils.imageio import imread

    img_path = ROOT / "assets" / "medion_main_printed_circuit_board.jpg"
    if not img_path.is_file():
        return "跳过（找不到测试图片）"
    weights = ROOT / "03_training" / "weights" / "yolo11n.pt"
    if not weights.is_file():
        return "跳过（找不到权重）"

    img = imread(img_path)
    if img is None:
        return "跳过（图片读取失败）"
    h, w = img.shape[:2]

    det = Detector(weights=weights, device="cpu", conf=0.2, imgsz=640, enable_tiling=True)
    r = det.detect(img, source=str(img_path), tiled=True)
    check(r.ok, f"切片推理失败：{r.error}")
    if not r.ok:
        return "失败"
    check(r.tiled is True, "结果应标记为切片推理")
    check(r.n_tiles > 1, f"切片数应大于 1，实际 {r.n_tiles}")
    for d in r.detections:
        x1, y1, x2, y2 = d.xyxy
        check(0 <= x1 <= x2 <= w and 0 <= y1 <= y2 <= h,
              f"框越界：{d.xyxy}，图像 {w}x{h}")
    check(r.elapsed_ms > 0, "耗时应有值")
    return f"真实切片推理：{r.n_tiles} 块，{r.count} 个框，{r.elapsed_ms:.0f} ms"


def main() -> int:
    _utf8()
    print("=" * 60)
    print("切片推理自测（几何 + 去重 + 真实模型）")
    print("=" * 60)
    test_tile_origins()
    print("1. tile_origins 覆盖性 OK")
    test_iou()
    print("2. IoU 计算 OK")
    test_nms()
    print("3. NMS OK")
    test_merge()
    print("4. 跨块合并与坐标映射 OK")
    test_should_tile()
    print("5. 自动切片判定 OK")
    note = test_real_model()
    print(f"6. {note}")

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
