#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
imageio.py —— 中文路径安全的图片读写

为什么不用 cv2.imread 就完事：
  cv2.imread 在 Windows 上用的是本地编码，路径里一旦有中文就直接返回 None，
  不报错、不提示，排查起来很浪费时间。用户选图片时文件名带中文是常态。

做法：先用 Python 的 open() 把字节读进来（支持任意 unicode 路径），
再交给 cv2.imdecode 解码。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    p = Path(path)
    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if buf.size == 0:
        return None
    img = cv2.imdecode(buf, flags)
    return img


def imwrite(path: str | Path, img: np.ndarray, quality: int = 95) -> bool:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower() or ".jpg"
    params: list[int] = []
    if suffix in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif suffix == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    ok, buf = cv2.imencode(suffix, img, params)
    if not ok:
        return False
    try:
        buf.tofile(str(p))
    except OSError:
        return False
    return True


def list_images(folder: str | Path) -> list[Path]:
    """递归列出文件夹下所有图片，按路径排序，保证批量检测顺序稳定。"""
    d = Path(folder)
    if not d.is_dir():
        return []
    return sorted(
        (p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: str(p).lower(),
    )


def to_qimage(img_bgr: np.ndarray):
    """OpenCV 的 BGR ndarray -> Qt 的 QImage（做一次深拷贝，避免悬空指针）。"""
    from PyQt5.QtGui import QImage

    if img_bgr.ndim == 2:
        h, w = img_bgr.shape
        return QImage(img_bgr.data, w, h, w, QImage.Format_Grayscale8).copy()
    h, w, ch = img_bgr.shape
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
