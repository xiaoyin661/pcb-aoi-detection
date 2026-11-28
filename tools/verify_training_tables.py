#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify_training_tables.py —— 从四组 results.csv 重算论文表 4.8 的每一个数

输出 06_handover/_verify_<日期>/training_tables_<日期>.json
口径：best 轮 = fitness 最大（fitness = 0.1*mAP50 + 0.9*mAP50-95，Ultralytics 的默认定义）
"""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "06_handover" / f"_verify_{date.today():%Y%m%d}"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = ["baseline", "b5_imgsz1024", "b4_nomosaic", "b6_yolo11s"]


def f(row: dict, key: str) -> float:
    return float(row[key])


def analyse(csv_path: Path) -> dict:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    for r in rows:
        r["_fit"] = 0.1 * f(r, "metrics/mAP50(B)") + 0.9 * f(r, "metrics/mAP50-95(B)")
    best_fit = max(rows, key=lambda r: r["_fit"])
    best_map50 = max(rows, key=lambda r: f(r, "metrics/mAP50(B)"))
    last = rows[-1]
    return {
        "csv": str(csv_path.relative_to(ROOT)),
        "epochs_run": int(last["epoch"]),
        "total_time_h": round(f(last, "time") / 3600, 2),
        "best_by_fitness": {
            "epoch": int(best_fit["epoch"]),
            "fitness": round(best_fit["_fit"], 4),
            "P": round(f(best_fit, "metrics/precision(B)"), 4),
            "R": round(f(best_fit, "metrics/recall(B)"), 4),
            "mAP50": round(f(best_fit, "metrics/mAP50(B)"), 4),
            "mAP50-95": round(f(best_fit, "metrics/mAP50-95(B)"), 4),
        },
        "best_by_map50_only": {
            "epoch": int(best_map50["epoch"]),
            "mAP50": round(f(best_map50, "metrics/mAP50(B)"), 4),
            "mAP50-95": round(f(best_map50, "metrics/mAP50-95(B)"), 4),
        },
        "last_epoch": {
            "epoch": int(last["epoch"]),
            "mAP50": round(f(last, "metrics/mAP50(B)"), 4),
            "mAP50-95": round(f(last, "metrics/mAP50-95(B)"), 4),
        },
    }


def main() -> None:
    out = {}
    for name in RUNS:
        p = ROOT / "03_training" / "logs" / name / "results.csv"
        out[name] = analyse(p) if p.is_file() else None
    dst = OUT / f"training_tables_{date.today():%Y%m%d}.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] {dst}")
    for k, v in out.items():
        if v:
            b = v["best_by_fitness"]
            print(f"{k:14s} 轮 {v['epochs_run']:>2} 最佳 {b['epoch']:>2} "
                  f"P {b['P']:.4f} R {b['R']:.4f} mAP50 {b['mAP50']:.4f} "
                  f"mAP50-95 {b['mAP50-95']:.4f} 耗时 {v['total_time_h']:.2f} h")


if __name__ == "__main__":
    main()