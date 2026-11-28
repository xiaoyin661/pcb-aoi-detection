#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
selftest_aggregate.py —— aggregate_experiments.py 的自测

造假日志：3 个 run，各 5 个 epoch，mAP 单调上升且平台期不同。
重点验证：
  1. ultralytics 的 results.csv 表头带前导空格，能否正确 strip 后读到指标
  2. "最佳 epoch"按 mAP50-95 取，而不是取最后一个 epoch
  3. 相对基线的差值符号正确
  4. 汇总 md / csv / 两张 png 都真的生成了
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "tools" / "_tmp" / "aggregate_selftest"
LOGS = WORK / "logs"
OUT = WORK / "figures"

failures: list[str] = []
checks = 0

HEADER = [
    "                  epoch",
    "      train/box_loss",
    "      train/cls_loss",
    "    metrics/precision(B)",
    "       metrics/recall(B)",
    "         metrics/mAP50(B)",
    "      metrics/mAP50-95(B)",
    "                  time",
]


def _utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            continue


def check(cond: bool, msg: str) -> None:
    global checks
    checks += 1
    if not cond:
        failures.append(msg)


def make_run(name: str, curve: list[tuple[float, float, float]]) -> None:
    """curve: [(mAP50, mAP50-95, precision)] 每个 epoch 一项。峰值故意不在最后一轮。"""
    d = LOGS / name
    d.mkdir(parents=True, exist_ok=True)
    with (d / "results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for i, (m50, m95, prec) in enumerate(curve, start=1):
            w.writerow([i, 1.5 / i, 2.0 / i, prec, prec - 0.02, m50, m95, 60.0 * i])


def main() -> int:
    _utf8()
    print("=" * 60)
    print("aggregate_experiments.py 自测")
    print("=" * 60)

    if WORK.exists():
        shutil.rmtree(WORK)
    LOGS.mkdir(parents=True, exist_ok=True)

    # baseline：第 4 轮达到峰值（mAP50 0.80 / mAP50-95 0.52），第 5 轮回落
    make_run("baseline", [
        (0.30, 0.12, 0.40), (0.55, 0.28, 0.62), (0.70, 0.42, 0.75),
        (0.80, 0.52, 0.84), (0.78, 0.50, 0.83),
    ])
    # 不切块：明显更差
    make_run("b4_notile", [
        (0.18, 0.06, 0.30), (0.32, 0.13, 0.45), (0.45, 0.20, 0.55),
        (0.60, 0.30, 0.66), (0.58, 0.29, 0.65),
    ])
    # 1024：略好
    make_run("b5_imgsz1024", [
        (0.35, 0.15, 0.45), (0.60, 0.33, 0.66), (0.78, 0.48, 0.80),
        (0.84, 0.57, 0.87), (0.83, 0.56, 0.86),
    ])

    cmd = [sys.executable, str(ROOT / "tools" / "aggregate_experiments.py"),
           "--logs", str(LOGS), "--out", str(OUT)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(proc.stdout.strip()[-1200:] if proc.stdout else "")
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        print(f"❌ 聚合脚本退出码 {proc.returncode}")
        return 1

    md = (LOGS / "实验汇总.md").read_text(encoding="utf-8")
    check("baseline" in md, "汇总表里没有 baseline")
    check("相对基线" in md, "缺少相对基线对比小节")
    check("0.8000" in md, "baseline 的 mAP50 不是 0.8000（可能取错了 epoch）")
    check("0.6000" in md, "b4_notile 的 mAP50 不是 0.6000")
    check("0.8400" in md, "b5_imgsz1024 的 mAP50 不是 0.8400")
    # 峰值在第 4 轮，epochs 是 5，若取最后一轮会得到 0.78/0.58/0.83
    check("0.7800" not in md.split("## 相对基线")[0],
          "把最后一轮当成最佳了（0.78 出现在总表里）")
    check("+0.0400" in md, "1024 相对基线 +0.0400 的差值没算对")
    check("-0.2000" in md, "不切块相对基线 -0.2000 的差值没算对")

    csv_path = LOGS / "实验汇总.csv"
    check(csv_path.is_file(), "汇总 CSV 没生成")
    if csv_path.is_file():
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
        check(len(rows) == 3, f"CSV 应有 3 行，实际 {len(rows)}")
        base = next((r for r in rows if r["run"] == "baseline"), None)
        check(base is not None and base["best_epoch"] == "4",
              f"baseline 的 best_epoch 应为 4，实际 {base['best_epoch'] if base else None}")
        check(base is not None and base["train_hours"] == "0.08",
              f"训练时长换算不对：{base['train_hours'] if base else None}")

    check((OUT / "map_curves.png").is_file(), "曲线图没生成")
    check((OUT / "final_metrics.png").is_file(), "柱状图没生成")
    for p in (OUT / "map_curves.png", OUT / "final_metrics.png"):
        if p.is_file():
            check(p.stat().st_size > 8000, f"{p.name} 太小（{p.stat().st_size}B），可能是空白图")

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
