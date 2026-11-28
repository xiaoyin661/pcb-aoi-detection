#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
config.py —— 全局配置

所有路径都从本项目根目录推出来，不写死绝对路径，
这样项目文件夹改名或者搬到云服务器上都不用改代码。
"""

from __future__ import annotations

from pathlib import Path

# 04_system/src/config.py -> 项目根
ROOT = Path(__file__).resolve().parents[2]

# ---- 目录 ----
DATA_DIR = ROOT / "02_data"
TRAIN_DIR = ROOT / "03_training"
SYSTEM_DIR = ROOT / "04_system"
RESULTS_DIR = SYSTEM_DIR / "results"
DB_PATH = SYSTEM_DIR / "results" / "records.db"


def candidates_weights() -> list[Path]:
    """按优先级列出可能存在的权重文件。"""
    return [
        TRAIN_DIR / "weights" / "baseline.pt",
        TRAIN_DIR / "weights" / "best.pt",
        TRAIN_DIR / "weights" / "yolo11n.pt",
        ROOT / "yolo11n.pt",
    ]


def default_weights() -> Path | None:
    for p in candidates_weights():
        if p.is_file() and p.stat().st_size > 512 * 1024:
            return p
    return None


# ---- 推理默认参数（界面上可改）----
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMGSZ = 640
DEFAULT_DEVICE = "auto"        # auto -> 有 CUDA 用 cuda，否则 cpu
DEFAULT_MAX_DET = 300

# ---- 切片推理（训练时切块，推理也必须切块，口径才一致）----
ENABLE_TILING = True
TILE_OVERLAP = 0.2             # 相邻切片重叠比例
TILE_NMS_IOU = 0.5             # 重叠区同一目标被检出两次时的合并阈值
TILE_TRIGGER_RATIO = 1.5       # 短边 > imgsz*该比例 才切片，小图整幅更快

# ---- 类别（与 data.yaml 保持一致，仅用于模型没提供 names 时兜底）----
FALLBACK_CLASSES = [
    "missing_hole",   # 缺孔
    "mouse_bite",     # 鼠咬
    "open_circuit",   # 开路
    "short",          # 短路
    "spur",           # 毛刺
    "spurious_copper",  # 杂铜
]

CLASS_CN = {
    "missing_hole": "缺孔",
    "mouse_bite": "鼠咬",
    "open_circuit": "开路",
    "short": "短路",
    "spur": "毛刺",
    "spurious_copper": "杂铜",
}

# ---- 界面配色（与开题 PPT 一致，答辩截图不至于风格跳tone）----
NAVY = "#1F3864"
LIGHT = "#EEF3FA"
GRID = "#D6DEEA"
