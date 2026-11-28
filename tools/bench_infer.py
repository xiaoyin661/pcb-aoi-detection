#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""bench_infer.py —— 推理性能实测（论文第 5 章性能表用）

只测**推理管线**耗时，不涉及训练。当前用 COCO 权重 yolo11n.pt 跑，
换真模型后须复测。输出可直接抄进论文表 5-2 / 5-3。

用法：
    python tools/bench_infer.py
    python tools/bench_infer.py --repeat 5 --weights 03_training/weights/baseline.pt
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "03_training" / ".ultralytics"))
sys.path.insert(0, str(ROOT / "04_system" / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.detector import Detector  # noqa: E402
from utils.imageio import imread  # noqa: E402


def median_ms(detector: Detector, img: np.ndarray, imgsz: int, repeat: int,
              tiled: bool | None = None) -> tuple[float, int, int]:
    detector.imgsz = imgsz
    # 预热一次（首次调用含算子初始化，不能计入）
    detector.detect(img, tiled=tiled)
    times, n, ntiles = [], 0, 0
    for _ in range(repeat):
        t0 = time.perf_counter()
        r = detector.detect(img, tiled=tiled)
        times.append((time.perf_counter() - t0) * 1000)
        n, ntiles = r.count, r.n_tiles
    return statistics.median(times), n, ntiles


def bench_image(name: str, img: np.ndarray, repeat: int) -> None:
    h, w = img.shape[:2]
    print(f"\n[{name}]  {w}x{h}  ({w * h / 1e6:.1f} Mpx)")
    print(f"  {'imgsz':>6}  {'整图 ms':>9}  {'切片 ms':>9}  {'切片块数':>8}")
    for imgsz in (320, 640, 1024):
        t_single, _, _ = median_ms(det, img, imgsz, repeat, tiled=False)
        t_tiled, _, ntiles = median_ms(det, img, imgsz, repeat, tiled=True)
        print(f"  {imgsz:>6}  {t_single:>9.0f}  {t_tiled:>9.0f}  {ntiles:>8}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()

    weights = Path(args.weights) if args.weights else (
        ROOT / "03_training" / "weights" / "yolo11n.pt")
    det = Detector(weights, device="cpu", conf=0.25)
    det.load()
    print(f"权重: {weights}  设备: {det.device}  类别数: {len(det.class_names)}")

    samples = [
        ("数据集图像 600x600", ROOT / "02_data" / "raw" / "VOC_PCB" / "JPEGImages"
         / "light_01_missing_hole_01_1_600.jpg"),
        ("整板 1280x981", ROOT / "assets" / "medion_main_printed_circuit_board.jpg"),
    ]
    for name, path in samples:
        img = imread(path)
        if img is None:
            print(f"[SKIP] 读不到 {path}")
            continue
        bench_image(name, img, args.repeat)

    # 模拟真实产线输入：把整板图放大到 2282x2248（数据集原图典型尺寸）
    big_path = ROOT / "assets" / "medion_main_printed_circuit_board.jpg"
    base = imread(big_path)
    if base is not None:
        big = cv2.resize(base, (2282, 2248), interpolation=cv2.INTER_CUBIC)
        bench_image("模拟整板 2282x2248", big, args.repeat)

    # 批量吞吐：取 5 张数据集图像走完整 detect_path（含读图与绘制）
    files = sorted((ROOT / "02_data" / "raw" / "VOC_PCB" / "JPEGImages").glob("*.jpg"))[:5]
    if files:
        det.imgsz = 640
        t0 = time.perf_counter()
        total = 0
        for f in files:
            total += det.detect_path(f).count
        dt = time.perf_counter() - t0
        print(f"\n[批量] {len(files)} 张（含读图）总 {dt:.2f} s，"
              f"平均 {dt / len(files) * 1000:.0f} ms/张，共 {total} 处缺陷")
