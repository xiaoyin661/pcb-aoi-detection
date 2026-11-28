#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
detector.py —— 推理封装（单图整幅 + 大图切片两种模式）

把 ultralytics 的调用藏在这一层后面，界面层不直接碰 YOLO。
这样做的好处：
  1. 以后换模型（比如换成 onnxruntime 或 TensorRT）只改这一个文件；
  2. 计时、类别名映射、结果结构体都在这里统一，界面只管显示；
  3. 批量检测时可以复用已加载的模型，不必每张图重新加载权重。

关于切片推理（关键）：
  训练时是把 2282x2248 的大图切成 640x640 的块。如果推理时把整图缩到 640，
  缺陷又被缩回去了 —— 训练和推理的口径不一致，小目标照样检不出。
  所以这里实现了切片推理：切块 -> 逐块检测 -> 坐标映射回原图 -> 跨块 NMS 去重。
  默认策略：短边超过 imgsz*1.5 的大图自动切片，小图仍走单次推理（更快）。

结果结构是 dataclass，方便直接喂给表格控件，也方便存数据库。
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# 与 train_yolo11.py 保持一致：配置目录放到项目内，避免往用户 AppData 写文件被拒
ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "03_training" / ".ultralytics"))

from utils.imageio import imread  # noqa: E402  （需要在 src 目录在 sys.path 上时可用）


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    xyxy: tuple[float, float, float, float]

    @property
    def xywh(self) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = self.xyxy
        return x1, y1, x2 - x1, y2 - y1

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.xyxy
        return int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))


@dataclass
class DetectResult:
    image_path: str
    width: int
    height: int
    detections: list[Detection] = field(default_factory=list)
    elapsed_ms: float = 0.0
    model_name: str = ""
    device: str = ""
    imgsz: int = 640
    conf_thres: float = 0.25
    error: str = ""
    tiled: bool = False
    n_tiles: int = 0

    @property
    def ok(self) -> bool:
        return not self.error

    @property
    def count(self) -> int:
        return len(self.detections)

    def class_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for d in self.detections:
            out[d.cls_name] = out.get(d.cls_name, 0) + 1
        return out


# --------------------------------------------------------------------------
# 切片几何（纯函数，方便单独测试）
# --------------------------------------------------------------------------
def tile_origins(length: int, tile: int, stride: int) -> list[int]:
    """一维切片起点。

    做法：先按 stride 估出需要的块数，再把起点**均匀分布**在 [0, length-tile] 上。
    为什么不直接 range(0, ..., stride) 再补一块贴边：
      那样会在右边缘附近产生两块几乎重合的切片（例如 1280 宽会得到 0/512/640，
      后两块只差 128 像素），白跑一次推理。均匀分布既能保证全覆盖，又不会出现近乎重复的块。
    """
    if length <= tile:
        return [0]
    span = length - tile
    n = int(math.ceil(span / float(stride))) + 1
    if n < 2:
        return [0]
    step = span / float(n - 1)
    raw = [int(round(i * step)) for i in range(n)]
    out: list[int] = []
    for v in raw:
        if not out or v > out[-1]:
            out.append(v)
    out[0] = 0
    if out[-1] != span:
        out.append(span)
    return out


def _iou_xyxy(a: tuple[float, float, float, float],
              b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_indices(boxes: list[tuple[float, float, float, float]],
                scores: list[float], iou_thres: float) -> list[int]:
    """贪心 NMS，返回保留的下标。按分数从高到低处理。"""
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if _iou_xyxy(boxes[i], boxes[j]) <= iou_thres]
    return keep


def merge_tile_detections(
    per_tile: list[tuple[int, int, list[tuple[int, float, float, float, float, float]]]],
    iou_thres: float = 0.5,
) -> list[tuple[int, float, float, float, float, float]]:
    """
    把各切片的检测结果合并回原图坐标系，并做类别感知的 NMS 去重。

    参数
        per_tile: [(x0, y0, [(cls, x1, y1, x2, y2, conf), ...]), ...]
                  其中框坐标是**相对切片左上角**的
        iou_thres: 同一目标在重叠区被两个切片各检出一次时的 IoU 阈值

    返回
        [(cls, x1, y1, x2, y2, conf), ...]  原图坐标系，已去重，按 conf 降序
    """
    merged: list[tuple[int, float, float, float, float, float]] = []
    for x0, y0, dets in per_tile:
        for cls, x1, y1, x2, y2, conf in dets:
            merged.append((int(cls), x1 + x0, y1 + y0, x2 + x0, y2 + y0, float(conf)))
    if not merged:
        return []

    kept: list[tuple[int, float, float, float, float, float]] = []
    for cls in sorted({m[0] for m in merged}):
        idxs = [i for i, m in enumerate(merged) if m[0] == cls]
        boxes = [(merged[i][1], merged[i][2], merged[i][3], merged[i][4]) for i in idxs]
        scores = [merged[i][5] for i in idxs]
        for k in nms_indices(boxes, scores, iou_thres):
            kept.append(merged[idxs[k]])
    kept.sort(key=lambda m: m[5], reverse=True)
    return kept


# --------------------------------------------------------------------------
# 检测器
# --------------------------------------------------------------------------
class Detector:
    """封装 YOLO11 推理。构造后调用 load()，之后可反复 detect()。"""

    def __init__(
        self,
        weights: str | Path,
        device: str = "auto",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        max_det: int = 300,
        enable_tiling: bool = True,
        tile_overlap: float = 0.2,
        tile_nms_iou: float = 0.5,
        tile_trigger_ratio: float = 1.5,
    ) -> None:
        self.weights = Path(weights)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.max_det = int(max_det)
        self.device = self._resolve_device(device)
        # 切片推理参数
        self.enable_tiling = bool(enable_tiling)
        self.tile_overlap = float(tile_overlap)
        self.tile_nms_iou = float(tile_nms_iou)
        self.tile_trigger_ratio = float(tile_trigger_ratio)
        self._model = None
        self.class_names: list[str] = []

    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_device(device: str) -> str:
        if device and device != "auto":
            return device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """加载权重。失败会抛异常，由界面层提示用户。"""
        if self._model is not None:
            return
        if not self.weights.is_file():
            raise FileNotFoundError(f"找不到权重文件：{self.weights}")
        from ultralytics import YOLO

        model = YOLO(str(self.weights))
        try:
            model.to(self.device)
        except Exception:
            pass
        names = getattr(model, "names", None) or {}
        if isinstance(names, dict):
            self.class_names = [names[k] for k in sorted(names)]
        else:
            self.class_names = list(names)
        self._model = model

    # ------------------------------------------------------------------
    def _name_of(self, cls_id: int) -> str:
        if 0 <= cls_id < len(self.class_names):
            return str(self.class_names[cls_id])
        return f"class_{cls_id}"

    def should_tile(self, width: int, height: int) -> bool:
        """大图才切片：短边超过 imgsz*trigger 时启用，小图整幅推理更快。"""
        if not self.enable_tiling:
            return False
        return min(width, height) > self.imgsz * self.tile_trigger_ratio

    def _predict_raw(self, source, imgsz: int):
        return self._model.predict(
            source=source,
            conf=self.conf,
            iou=self.iou,
            imgsz=imgsz,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )

    @staticmethod
    def _parse_boxes(pred) -> list[tuple[int, float, float, float, float]]:
        """从 ultralytics 结果里抠出 (cls, x1, y1, x2, y2, conf)。"""
        out: list[tuple[int, float, float, float, float, float]] = []
        boxes = getattr(pred, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            out.append((int(k), float(x1), float(y1), float(x2), float(y2), float(c)))
        return out

    def detect(self, image: np.ndarray, source: str = "<array>",
               tiled: bool | None = None) -> DetectResult:
        """对一张 BGR 图做推理。tiled=None 时按图像尺寸自动决定是否切片。"""
        h, w = image.shape[:2]
        if not self.loaded:
            try:
                self.load()
            except Exception as exc:  # noqa: BLE001
                return DetectResult(source, w, h, error=f"模型加载失败：{exc}",
                                    device=self.device, imgsz=self.imgsz,
                                    conf_thres=self.conf)

        use_tiles = self.should_tile(w, h) if tiled is None else bool(tiled)
        if not use_tiles:
            raw = self._detect_single(image, source, w, h)
        else:
            raw = self._detect_tiled(image, source, w, h)

        # 统一转成 nump 无关的 Detection 列表
        raw.detections = sorted(raw.detections, key=lambda d: d.conf, reverse=True)
        return raw

    def _detect_single(self, image, source, w, h) -> DetectResult:
        t0 = time.perf_counter()
        try:
            preds = self._predict_raw(image, self.imgsz)
        except Exception as exc:  # noqa: BLE001
            return DetectResult(source, w, h, error=f"推理失败：{exc}",
                                device=self.device, imgsz=self.imgsz, conf_thres=self.conf)
        elapsed = (time.perf_counter() - t0) * 1000.0

        dets = [
            Detection(cls_id=k, cls_name=self._name_of(k), conf=c, xyxy=(x1, y1, x2, y2))
            for k, x1, y1, x2, y2, c in self._parse_boxes(preds[0])
        ] if preds else []
        return DetectResult(
            image_path=source, width=w, height=h, detections=dets,
            elapsed_ms=elapsed, model_name=self.weights.name, device=self.device,
            imgsz=self.imgsz, conf_thres=self.conf, tiled=False, n_tiles=0,
        )

    def _detect_tiled(self, image, source, w, h) -> DetectResult:
        tile = self.imgsz
        stride = max(1, int(round(tile * (1.0 - self.tile_overlap))))
        xs = tile_origins(w, tile, stride)
        ys = tile_origins(h, tile, stride)

        crops = []
        origins: list[tuple[int, int]] = []
        for y0 in ys:
            for x0 in xs:
                crops.append(image[y0:y0 + tile, x0:x0 + tile])
                origins.append((x0, y0))

        t0 = time.perf_counter()
        try:
            preds = self._predict_raw(crops, self.imgsz)
        except Exception as exc:  # noqa: BLE001
            return DetectResult(source, w, h, error=f"切片推理失败：{exc}",
                                device=self.device, imgsz=self.imgsz, conf_thres=self.conf)
        elapsed = (time.perf_counter() - t0) * 1000.0

        per_tile = []
        for (x0, y0), pred in zip(origins, preds):
            per_tile.append((x0, y0, self._parse_boxes(pred)))

        merged = merge_tile_detections(per_tile, self.tile_nms_iou)
        dets = [
            Detection(cls_id=k, cls_name=self._name_of(k), conf=c, xyxy=(x1, y1, x2, y2))
            for k, x1, y1, x2, y2, c in merged[: self.max_det]
        ]
        return DetectResult(
            image_path=source, width=w, height=h, detections=dets,
            elapsed_ms=elapsed, model_name=self.weights.name, device=self.device,
            imgsz=self.imgsz, conf_thres=self.conf, tiled=True, n_tiles=len(crops),
        )

    def detect_path(self, path: str | Path, tiled: bool | None = None) -> DetectResult:
        p = Path(path)
        img = imread(p)
        if img is None:
            return DetectResult(str(p), 0, 0, error=f"图片读取失败：{p.name}")
        return self.detect(img, source=str(p), tiled=tiled)


def draw(image: np.ndarray, result: DetectResult) -> np.ndarray:
    """在图上画检测框。界面和离线导出共用同一套样式。"""
    import cv2

    out = image.copy()
    for d in result.detections:
        x1, y1, x2, y2 = (int(round(v)) for v in d.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 235), 2)
        label = f"{d.cls_name} {d.conf:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - base - 4)), (x1 + tw + 6, y1), (0, 0, 235), -1)
        cv2.putText(out, label, (x1 + 3, max(th, y1 - base - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out
