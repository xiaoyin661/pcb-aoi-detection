#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
main_window.py —— 主界面

布局按开题 PPT 里的原型草图落地：
  顶部标题条
  左侧「检测图像」  右侧「检测结果」（表格 + 汇总）
  底部操作按钮条
  最底部状态栏（模型 / 设备 / 输入尺寸）

这一版只做骨架 + 单图检测，批量、数据库、导出留到 C5-C7。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
from PyQt5.QtCore import QSize, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.detector import DetectResult, Detector, draw
from data.db import Store
from utils import exporter
from utils.imageio import imread, to_qimage

# 让 `python src/main.py` 和 `python -m src.main` 都能 import 到同目录模块
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import config  # noqa: E402

FONT_FAMILY = "Microsoft YaHei"


def _font(size: int, bold: bool = False) -> QFont:
    f = QFont(FONT_FAMILY, size)
    f.setBold(bold)
    return f


class ImageCanvas(QLabel):
    """等比缩放显示图片，居中，窗口拉大拉小都跟着变。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(420, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(
            f"background:#FFFFFF; border:1px solid {config.GRID}; color:#8A97AB;"
        )
        self.setText("尚未选择图片\n\n点击下方「选择图片」，或把图片拖进来")
        self._pixmap: QPixmap | None = None
        self.setAcceptDrops(True)
        # 拖入图片后的回调（由主窗口注入）：收到的是本次拖进来的所有图片路径
        self.drop_callback: Callable[[list[Path]], None] | None = None
        self.drop_rejected: Callable[[str], None] | None = None

    def set_image(self, img_bgr: np.ndarray) -> None:
        qimg = to_qimage(img_bgr)
        self._pixmap = QPixmap.fromImage(qimg)
        self._rescale()

    def clear_image(self) -> None:
        self._pixmap = None
        self.setPixmap(QPixmap())
        self.setText("尚未选择图片\n\n点击下方「选择图片」，或把图片拖进来")

    def sizeHint(self) -> QSize:  # noqa: N802
        """固定 sizeHint：默认实现会跟着 pixmap 涨大，控件随之超出面板、右侧被裁掉。"""
        return QSize(640, 480)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(420, 320)

    def _rescale(self) -> None:
        if self._pixmap is None:
            return
        # 留 8px 余量：贴边缩放时右侧/底部会贴到面板边框上
        w = max(1, self.width() - 8)
        h = max(1, self.height() - 8)
        self.setPixmap(self._pixmap.scaled(
            w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._rescale()

    # ---------------------------------------------------------------- 拖拽入图
    # setAcceptDrops(True) 只表示「允许拖进来」，真正接住文件的是下面这几个事件处理器。
    # 早先只设了 setAcceptDrops，界面上写着「把图片拖进来」却毫无反应。
    SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

    def _dropped_images(self, mime) -> list[Path]:
        """从拖拽数据里挑出本地图片文件；文件夹与非图片一律忽略。"""
        if mime is None or not mime.hasUrls():
            return []
        out: list[Path] = []
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in self.SUFFIXES:
                out.append(p)
        return out

    def _highlight(self, on: bool) -> None:
        color = config.NAVY if on else config.GRID
        width = 2 if on else 1
        self.setStyleSheet(
            f"background:#FFFFFF; border:{width}px solid {color}; color:#8A97AB;")

    def dragEnterEvent(self, event):  # noqa: N802
        if self._dropped_images(event.mimeData()):
            event.acceptProposedAction()
            self._highlight(True)
        else:
            event.ignore()

    def dragMoveEvent(self, event):  # noqa: N802
        if self._dropped_images(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):  # noqa: N802
        self._highlight(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):  # noqa: N802
        self._highlight(False)
        paths = self._dropped_images(event.mimeData())
        if not paths:
            if self.drop_rejected is not None:
                self.drop_rejected(
                    "只接受图片文件：" + " ".join("*" + s for s in self.SUFFIXES))
            event.ignore()
            return
        event.acceptProposedAction()
        if self.drop_callback is not None:
            self.drop_callback(paths)


class DetectWorker(QThread):
    """后台跑推理，避免大图卡住界面。"""

    finished_one = pyqtSignal(object)   # DetectResult
    progress = pyqtSignal(int, int, str)  # done, total, current name
    failed = pyqtSignal(str)

    def __init__(self, detector: Detector, paths: list[Path], parent=None) -> None:
        super().__init__(parent)
        self.detector = detector
        self.paths = paths

    def run(self) -> None:  # noqa: D401
        total = len(self.paths)
        for i, p in enumerate(self.paths, start=1):
            self.progress.emit(i, total, p.name)
            try:
                result = self.detector.detect_path(p)
            except Exception as exc:  # noqa: BLE001
                self.failed.emit(f"{p.name}: {exc}")
                continue
            self.finished_one.emit(result)
        self.progress.emit(total, total, "")


def _panel(title: str) -> tuple[QFrame, QVBoxLayout]:
    """带标题条的白色面板。"""
    frame = QFrame()
    frame.setStyleSheet(
        f"QFrame{{background:#FFFFFF; border:1px solid {config.GRID}; border-radius:6px;}}"
    )
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(12, 10, 12, 12)
    lay.setSpacing(8)
    lab = QLabel(title)
    lab.setFont(_font(11, True))
    lab.setStyleSheet(f"color:{config.NAVY}; border:none;")
    lay.addWidget(lab)
    return frame, lay


class MainWindow(QMainWindow):
    COLUMNS = ["序号", "缺陷类别", "置信度", "位置 (x, y)"]

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("印制电路板AOI检测系统 —— 基于 YOLO11")
        self.resize(1280, 780)
        self.setMinimumSize(1000, 640)

        self.detector: Detector | None = None
        self.worker: DetectWorker | None = None
        self.current_result: DetectResult | None = None
        self.current_image: np.ndarray | None = None
        self.pending_paths: list[Path] = []
        self.session_results: list[DetectResult] = []
        try:
            self.store = Store(config.DB_PATH)
        except Exception as exc:  # noqa: BLE001
            self.store = None
            print(f"[警告] 数据库初始化失败：{exc}")

        self._build_ui()
        self._init_detector()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QWidget()
        central.setStyleSheet(f"background:{config.LIGHT};")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_header())

        body = QWidget()
        body_lay = QHBoxLayout(body)
        body_lay.setContentsMargins(16, 14, 16, 10)
        body_lay.setSpacing(14)

        # 左：图像
        left, left_lay = _panel("检测图像")
        self.canvas = ImageCanvas()
        self.canvas.drop_callback = self.on_canvas_drop
        self.canvas.drop_rejected = self.on_drop_rejected
        left_lay.addWidget(self.canvas)
        body_lay.addWidget(left, 7)

        # 右：结果
        right, right_lay = _panel("检测结果")
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setStyleSheet(
            "QTableWidget{border:1px solid %s; background:#FFFFFF;}"
            "QHeaderView::section{background:%s; color:#FFFFFF; padding:6px;"
            " border:none; font-weight:bold;}"
            % (config.GRID, config.NAVY)
        )
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        right_lay.addWidget(self.table, 1)

        right_lay.addWidget(self._build_summary())
        body_lay.addWidget(right, 5)

        outer.addWidget(body, 1)
        outer.addWidget(self._build_footer())
        self._build_statusbar()

    def _build_header(self) -> QWidget:
        bar = QFrame()
        bar.setFixedHeight(58)
        bar.setStyleSheet(f"background:{config.NAVY};")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(20, 0, 20, 0)
        title = QLabel("印制电路板AOI检测系统")
        title.setFont(_font(15, True))
        title.setStyleSheet("color:#FFFFFF;")
        lay.addWidget(title)
        lay.addStretch(1)
        sub = QLabel("基于 YOLO11  ·  毕业设计")
        sub.setFont(_font(9))
        sub.setStyleSheet("color:#C5D3E8;")
        lay.addWidget(sub)
        return bar

    def _build_summary(self) -> QWidget:
        box = QFrame()
        box.setStyleSheet(f"QFrame{{border-top:1px solid {config.GRID};}}")
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(24)
        self.lab_elapsed = self._summary_item(lay, "检测耗时", "—")
        self.lab_count = self._summary_item(lay, "缺陷总数", "—")
        self.lab_conf = self._summary_item(lay, "置信度阈值", f"{config.DEFAULT_CONF:.2f}")
        lay.addStretch(1)
        return box

    def _summary_item(self, lay: QHBoxLayout, key: str, value: str) -> QLabel:
        wrap = QVBoxLayout()
        wrap.setSpacing(2)
        k = QLabel(key)
        k.setFont(_font(8))
        k.setStyleSheet("color:#7A8699; border:none;")
        v = QLabel(value)
        v.setFont(_font(11, True))
        v.setStyleSheet(f"color:{config.NAVY}; border:none;")
        wrap.addWidget(k)
        wrap.addWidget(v)
        lay.addLayout(wrap)
        return v

    def _build_footer(self) -> QWidget:
        bar = QWidget()
        bar.setStyleSheet(f"background:{config.LIGHT};")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 0, 16, 12)
        lay.setSpacing(10)

        self.btn_pick = QPushButton("选择图片")
        self.btn_pick.clicked.connect(self.on_pick_image)
        self.btn_folder = QPushButton("文件夹批量检测")
        self.btn_folder.clicked.connect(self.on_pick_folder)
        self.btn_run = QPushButton("开始检测")
        self.btn_run.setDefault(True)
        self.btn_run.clicked.connect(self.on_run)
        self.btn_clear = QPushButton("清空")
        self.btn_clear.clicked.connect(self.on_clear)

        for b in (self.btn_pick, self.btn_folder, self.btn_clear):
            b.setFont(_font(9))
            b.setMinimumHeight(34)
            b.setStyleSheet(
                "QPushButton{background:#FFFFFF; color:#22314A; border:1px solid #C3CEDE;"
                " border-radius:4px; padding:0 14px;}"
                "QPushButton:hover{background:#F3F7FD;}"
            )
            lay.addWidget(b)

        self.btn_run.setFont(_font(9, True))
        self.btn_run.setMinimumHeight(34)
        self.btn_run.setStyleSheet(
            f"QPushButton{{background:{config.NAVY}; color:#FFFFFF; border:none;"
            " border-radius:4px; padding:0 22px;}"
            "QPushButton:hover{background:#2A4A80;}"
            "QPushButton:disabled{background:#9AA8BC;}"
        )
        lay.addWidget(self.btn_run)

        self.progress = QProgressBar()
        self.progress.setFixedWidth(180)
        self.progress.setFixedHeight(18)
        self.progress.setTextVisible(True)
        self.progress.setVisible(False)
        self.progress.setStyleSheet(
            "QProgressBar{border:1px solid #C3CEDE; border-radius:4px;"
            " background:#FFFFFF; text-align:center; color:#22314A; font-size:11px;}"
            f"QProgressBar::chunk{{background:{config.NAVY}; border-radius:3px;}}"
        )
        lay.addWidget(self.progress)
        lay.addStretch(1)

        self.chk_tiling = QCheckBox("大图切片")
        self.chk_tiling.setFont(_font(9))
        self.chk_tiling.setChecked(config.ENABLE_TILING)
        self.chk_tiling.setToolTip(
            "原图远大于输入尺寸时，先切成小块分别检测再合并。\n"
            "训练用的就是切块数据，推理时开启才与训练口径一致；\n"
            "关掉会快 5-20 倍，但小缺陷容易漏检。"
        )
        self.chk_tiling.stateChanged.connect(self.on_toggle_tiling)
        lay.addWidget(self.chk_tiling)

        self.btn_stats = QPushButton("结果统计")
        self.btn_stats.setFont(_font(9))
        self.btn_stats.setMinimumHeight(34)
        self.btn_stats.setStyleSheet(
            "QPushButton{background:#FFFFFF; color:#22314A; border:1px solid #C3CEDE;"
            " border-radius:4px; padding:0 14px;}"
            "QPushButton:hover{background:#F3F7FD;}"
        )
        self.btn_stats.clicked.connect(self.on_stats)
        lay.addWidget(self.btn_stats)

        self.btn_export = QPushButton("导出结果")
        self.btn_export.setFont(_font(9))
        self.btn_export.setMinimumHeight(34)
        self.btn_export.setEnabled(False)
        self.btn_export.setStyleSheet(
            "QPushButton{background:#FFFFFF; color:#22314A; border:1px solid #C3CEDE;"
            " border-radius:4px; padding:0 14px;}"
            "QPushButton:disabled{color:#AEB8C6; border-color:#DDE3EC;}"
        )
        self.btn_export.clicked.connect(self.on_export)
        lay.addWidget(self.btn_export)
        return bar

    def _build_statusbar(self) -> None:
        sb = self.statusBar()
        sb.setStyleSheet(
            f"QStatusBar{{background:#FFFFFF; border-top:1px solid {config.GRID};"
            " color:#5A6779;}"
        )
        self.status_msg = QLabel("就绪")
        self.status_msg.setFont(_font(8))
        sb.addWidget(self.status_msg, 1)
        self.status_info = QLabel("")
        self.status_info.setFont(_font(8))
        sb.addPermanentWidget(self.status_info)

    # -------------------------------------------------------- detector init
    def _init_detector(self) -> None:
        weights = config.default_weights()
        if weights is None:
            self.status_msg.setText("未找到模型权重，检测功能不可用（请先训练或放入 best.pt）")
            self.btn_run.setEnabled(False)
            self.status_info.setText("模型: 无")
            return
        self.detector = Detector(
            weights=weights,
            device=config.DEFAULT_DEVICE,
            conf=config.DEFAULT_CONF,
            iou=config.DEFAULT_IOU,
            imgsz=config.DEFAULT_IMGSZ,
            max_det=config.DEFAULT_MAX_DET,
            enable_tiling=config.ENABLE_TILING,
            tile_overlap=config.TILE_OVERLAP,
            tile_nms_iou=config.TILE_NMS_IOU,
            tile_trigger_ratio=config.TILE_TRIGGER_RATIO,
        )
        dev = self.detector.device
        self.status_info.setText(
            f"模型: {weights.name}    ·    推理设备: {dev.upper()}    ·    "
            f"输入尺寸: {config.DEFAULT_IMGSZ}×{config.DEFAULT_IMGSZ}    ·    "
            f"大图切片: {'开' if config.ENABLE_TILING else '关'}"
        )

        # 必须在主线程里把 torch/ultralytics 加载进来：
        # 放到 QThread 里首次 import 会在 Windows 上抛
        # [WinError 1114] c10.dll 初始化例程失败。
        self.status_msg.setText("正在加载模型…")
        QApplication.processEvents()
        try:
            self.detector.load()
        except Exception as exc:  # noqa: BLE001
            self.detector = None
            self.btn_run.setEnabled(False)
            self.status_msg.setText("模型加载失败，检测不可用")
            print(f"[错误] 模型加载失败：{exc}")
            return
        self.status_msg.setText("就绪")

    # -------------------------------------------------------------- actions
    def on_pick_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", str(config.DATA_DIR),
            "图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)")
        if not path:
            return
        self.pending_paths = [Path(path)]
        self.load_image(Path(path))

    def on_canvas_drop(self, paths: list[Path]) -> None:
        """把图片拖进左侧画布：一张直接载入，多张则当成一批。"""
        if not paths:
            return
        self.pending_paths = paths
        self.load_image(paths[0])
        if len(paths) > 1:
            self.status_msg.setText(
                f"已选择 {len(paths)} 张图片，点击「开始检测」批量处理")

    def on_drop_rejected(self, msg: str) -> None:
        self.status_msg.setText(msg)

    def on_pick_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择文件夹", str(config.DATA_DIR))
        if not folder:
            return
        from utils.imageio import list_images

        paths = list_images(folder)
        if not paths:
            QMessageBox.information(self, "提示", "这个文件夹里没有找到图片。")
            return
        self.pending_paths = paths
        self.load_image(paths[0])
        self.status_msg.setText(f"已选择 {len(paths)} 张图片，点击「开始检测」批量处理")

    def load_image(self, path: Path) -> None:
        img = imread(path)
        if img is None:
            QMessageBox.warning(self, "读取失败", f"无法读取图片：\n{path}")
            return
        self.current_image = img
        self.canvas.set_image(img)
        self.current_result = None
        self.table.setRowCount(0)
        self._reset_summary()
        h, w = img.shape[:2]
        self.status_msg.setText(f"已载入 {path.name}（{w}×{h}）")

    def on_run(self) -> None:
        if self.detector is None:
            QMessageBox.warning(self, "无法检测", "没有可用的模型权重。")
            return
        if not self.pending_paths:
            QMessageBox.information(self, "提示", "请先选择图片或文件夹。")
            return
        if self.worker is not None and self.worker.isRunning():
            return

        self.table.setRowCount(0)
        self.session_results = []
        self.btn_run.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.worker = DetectWorker(self.detector, list(self.pending_paths), self)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished_one.connect(self.on_detected)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.on_worker_done)
        self.worker.start()

    def on_failed(self, message: str) -> None:
        self.status_msg.setText(f"检测出错：{message}")

    def on_toggle_tiling(self, state: int) -> None:
        if self.detector is not None:
            self.detector.enable_tiling = bool(state)
        self.status_msg.setText(
            "已开启大图切片推理（与训练口径一致，较慢）" if state
            else "已关闭大图切片（速度快，小缺陷可能漏检）"
        )

    def on_progress(self, done: int, total: int, name: str) -> None:
        self.progress.setVisible(True)
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(done)
        if total > 1:
            self.progress.setFormat(f"{done}/{total}")
            self.status_msg.setText(f"检测中… {done}/{total}  {name}")

    def on_detected(self, result: DetectResult) -> None:
        if not result.ok:
            self.status_msg.setText(result.error)
            return
        self.current_result = result
        self.session_results.append(result)
        if self.store is not None:
            try:
                self.store.save_result(result)
            except Exception as exc:  # noqa: BLE001
                print(f"[警告] 写入数据库失败：{exc}")
        self._fill_table(result, append=len(self.pending_paths) > 1)
        if result.image_path:
            img = imread(result.image_path)
            if img is not None:
                self.current_image = img
                self.canvas.set_image(draw(img, result))

    def on_worker_done(self) -> None:
        self.btn_run.setEnabled(True)
        self.progress.setVisible(False)
        n = len(self.session_results)
        if n == 0:
            self.status_msg.setText("就绪")
            return
        self.btn_export.setEnabled(True)
        total = sum(r.count for r in self.session_results)
        tiled_note = ""
        last = self.session_results[-1]
        if last.tiled:
            tiled_note = f"，切片 {last.n_tiles} 块"
        if n > 1:
            total_ms = sum(r.elapsed_ms for r in self.session_results)
            self.status_msg.setText(
                f"批量完成：{n} 张图片，共 {total} 处缺陷，"
                f"累计耗时 {total_ms / 1000:.1f} s{tiled_note}"
            )
        else:
            self.status_msg.setText(
                f"检测完成：{total} 处缺陷，"
                f"耗时 {self.session_results[0].elapsed_ms:.0f} ms{tiled_note}"
            )

    def on_export(self) -> None:
        rows = self.store.all_detections() if self.store is not None else []
        if not rows:
            QMessageBox.information(self, "没有数据", "数据库里还没有检测记录。")
            return
        default = config.RESULTS_DIR / f"detections_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        path, flt = QFileDialog.getSaveFileName(
            self, "导出检测结果", str(default),
            "CSV 表格 (*.csv);;JSON 数据 (*.json)")
        if not path:
            return
        try:
            p = Path(path)
            if p.suffix.lower() == ".json" or "json" in flt.lower():
                if p.suffix.lower() != ".json":
                    p = p.with_suffix(".json")
                exporter.to_json(rows, p, meta={"n_images": len({r.get("image_path") for r in rows})})
            else:
                if p.suffix.lower() != ".csv":
                    p = p.with_suffix(".csv")
                exporter.to_csv(rows, p)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        self.status_msg.setText(f"已导出 {len(rows)} 条记录：{p.name}")
        QMessageBox.information(self, "导出完成", f"已导出 {len(rows)} 条记录到：\n{p}")

    def build_stats_dialog(self) -> QDialog | None:
        """构造结果统计弹窗但不显示，方便截图和测试复用。"""
        if self.store is None:
            return None
        cnt = self.store.counts()
        rows = self.store.all_detections()
        text = exporter.summary_text(rows, config.CLASS_CN, n_images=cnt["images"])
        dlg = QDialog(self)
        dlg.setWindowTitle("结果统计")
        dlg.resize(560, 460)
        lay = QVBoxLayout(dlg)
        head = QLabel(f"图片 {cnt['images']} 张    ·    检测批次 {cnt['runs']} 次"
                      f"    ·    缺陷 {cnt['detections']} 处")
        head.setFont(_font(10, True))
        head.setStyleSheet(f"color:{config.NAVY};")
        lay.addWidget(head)
        box = QTextEdit()
        box.setReadOnly(True)
        box.setFont(QFont("Consolas", 10))
        box.setPlainText(text)
        lay.addWidget(box, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        close_btn = bb.button(QDialogButtonBox.Close)
        if close_btn is not None:
            close_btn.setText("关闭")
        bb.rejected.connect(dlg.reject)
        bb.accepted.connect(dlg.accept)
        lay.addWidget(bb)
        return dlg

    def on_stats(self) -> None:
        if self.store is None:
            QMessageBox.warning(self, "无数据", "数据库不可用。")
            return
        dlg = self.build_stats_dialog()
        if dlg is not None:
            dlg.exec_()

    def on_clear(self) -> None:
        self.current_image = None
        self.current_result = None
        self.pending_paths = []
        self.session_results = []
        self.canvas.clear_image()
        self.table.setRowCount(0)
        self._reset_summary()
        self.btn_export.setEnabled(False)
        self.progress.setVisible(False)
        self.status_msg.setText("已清空（数据库中的历史记录保留）")

    # -------------------------------------------------------------- helpers
    def _reset_summary(self) -> None:
        self.lab_elapsed.setText("—")
        self.lab_count.setText("—")

    def _fill_table(self, result: DetectResult, append: bool = False) -> None:
        start = self.table.rowCount() if append else 0
        if not append:
            self.table.setRowCount(0)
        if not result.detections and append:
            self.lab_elapsed.setText(f"{result.elapsed_ms:.0f} ms")
            self.lab_count.setText(str(len(self.session_results)))
            return
        self.table.setRowCount(start + len(result.detections))
        for i, d in enumerate(result.detections):
            items = [
                str(start + i + 1),
                config.CLASS_CN.get(d.cls_name, d.cls_name),
                f"{d.conf:.2f}",
                f"({d.center[0]}, {d.center[1]})",
            ]
            for col, text in enumerate(items):
                it = QTableWidgetItem(text)
                if col in (0, 2, 3):
                    it.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(start + i, col, it)
        self.lab_elapsed.setText(f"{result.elapsed_ms:.0f} ms")
        total = sum(r.count for r in self.session_results) if self.session_results else result.count
        self.lab_count.setText(str(total))


def run_self_test(out_png: Path) -> int:
    """离屏自检：建窗、灌一张示例图 + 假结果、截图存盘。用于无显示器环境验证版面。"""
    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow()
    win.resize(1280, 780)

    sample = None
    for name in ("medion_main_printed_circuit_board.jpg", "circuit_board_sample.png"):
        p = config.ROOT / "assets" / name
        if p.is_file():
            sample = imread(p)
            break
    if sample is None:
        sample = np.full((600, 800, 3), 210, dtype=np.uint8)

    win.current_image = sample
    win.canvas.set_image(sample)

    from core.detector import Detection

    demo = DetectResult(
        image_path="<demo>", width=sample.shape[1], height=sample.shape[0],
        detections=[
            Detection(2, "open_circuit", 0.92, (120, 80, 300, 260)),
            Detection(3, "short", 0.87, (420, 150, 560, 300)),
            Detection(4, "spur", 0.81, (250, 380, 420, 520)),
        ],
        elapsed_ms=186.0, model_name="baseline.pt", device=win.detector.device if win.detector else "cpu",
        imgsz=640, conf_thres=0.25,
    )
    win._fill_table(demo)
    win.lab_elapsed.setText("186 ms")
    win.lab_count.setText("3")
    win.canvas.set_image(draw(sample, demo))
    win.status_msg.setText("自检模式：表格与画布已填充示例数据")

    win.show()
    app.processEvents()
    time.sleep(0.3)
    app.processEvents()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    ok = win.grab().save(str(out_png))
    win.close()
    print(f"截图{'已保存' if ok else '保存失败'}: {out_png}")
    return 0 if ok else 1


def run_stats_shot(out_png: Path) -> int:
    """单独把「结果统计」弹窗截下来（论文/答辩材料要用）。"""
    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow()
    win.show()
    app.processEvents()
    dlg = win.build_stats_dialog()
    if dlg is None:
        print("[FATAL] 数据库不可用，无法生成统计弹窗")
        return 2
    dlg.show()
    app.processEvents()
    time.sleep(0.3)
    app.processEvents()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    ok = dlg.grab().save(str(out_png))
    dlg.close()
    win.close()
    print(f"统计弹窗截图{'已保存' if ok else '保存失败'}: {out_png}")
    return 0 if ok else 1
