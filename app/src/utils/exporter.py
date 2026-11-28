#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
exporter.py —— 检测结果导出

两种格式各有用途：
  CSV  —— 给 Excel 看、给论文附表用；用 utf-8-sig，双击打开不乱码。
  JSON —— 给程序再处理用；带 meta 段（导出时间、模型、阈值、总数），
          比 CSV 更适合当"可复现的原始记录"。
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

CSV_FIELDS = [
    ("run_id", "检测批次"),
    ("created_at", "检测时间"),
    ("image_name", "图片名"),
    ("image_path", "图片路径"),
    ("width", "宽"),
    ("height", "高"),
    ("cls_name", "缺陷类别"),
    ("confidence", "置信度"),
    ("x1", "x1"),
    ("y1", "y1"),
    ("x2", "x2"),
    ("y2", "y2"),
    ("model_name", "模型"),
    ("device", "设备"),
    ("imgsz", "输入尺寸"),
    ("conf_thres", "置信度阈值"),
    ("elapsed_ms", "耗时(ms)"),
]


def to_csv(rows: list[dict], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([title for _, title in CSV_FIELDS])
        for row in rows:
            out = []
            for key, _ in CSV_FIELDS:
                v = row.get(key, "")
                if key == "confidence":
                    out.append(f"{float(v):.4f}" if v != "" else "")
                elif key in ("elapsed_ms", "conf_thres"):
                    out.append(f"{float(v):.2f}" if v != "" else "")
                else:
                    out.append(v)
            writer.writerow(out)
    return p


def to_json(rows: list[dict], path: str | Path, meta: dict | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "n_detections": len(rows),
            "format_version": "1.0",
            "generator": "PCB AOI Inspection System (YOLO11)",
            **(meta or {}),
        },
        "detections": rows,
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def summary_text(rows: list[dict], class_cn: dict[str, str] | None = None,
                 n_images: int | None = None) -> str:
    """生成一段可直接贴进论文/汇报的统计文字。

    n_images：库里登记过的图片总数。不给则退回"有过缺陷的图片数"，
    两者不同——有图可能一张缺陷都没检出。
    """
    cn = class_cn or {}
    if not rows:
        return "暂无检测记录。"
    n_with_defect = len({r.get("image_path") for r in rows})
    shown = n_images if n_images is not None else n_with_defect
    by_class: dict[str, list[float]] = {}
    for r in rows:
        by_class.setdefault(str(r.get("cls_name")), []).append(float(r.get("confidence", 0)))
    lines = [
        f"累计检测 {shown} 张图片，其中 {n_with_defect} 张检出缺陷，共 {len(rows)} 处。",
        "",
        "按类别统计：",
    ]
    for name, confs in sorted(by_class.items(), key=lambda kv: len(kv[1]), reverse=True):
        label = cn.get(name, name)
        head = label if label == name else f"{label}（{name}）"
        lines.append(
            f"  {head}: {len(confs)} 处，平均置信度 {sum(confs) / len(confs):.3f}"
        )
    return "\n".join(lines)
