#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
main.py —— 程序入口

用法：
  python 04_system/src/main.py              正常启动界面
  python 04_system/src/main.py --dry-run    只做启动自检，不开界面（服务器/无显示器上验证用）
  python 04_system/src/main.py --self-test  建窗 + 填充示例数据 + 截图，用于检查版面
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "04_system" / "src"
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# 必须在 import ultralytics 之前：否则它会往 C:\Users\<me>\AppData\Roaming 写 settings.json
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "03_training" / ".ultralytics"))

import config  # noqa: E402


def enable_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def preflight() -> int:
    """启动自检：依赖、权重、图片读写是否正常。"""
    print("=" * 62)
    print("印制电路板AOI检测系统 —— 启动自检")
    print("=" * 62)
    failed = False

    print(f"Python      : {sys.version.split()[0]}")
    try:
        import cv2

        print(f"OpenCV      : {cv2.__version__}")
    except ImportError:
        print("OpenCV      : 未安装")
        failed = True
    try:
        import torch

        print(f"PyTorch     : {torch.__version__}")
        print(f"CUDA        : {'可用 ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else '不可用（用 CPU 推理）'}")
    except ImportError:
        print("PyTorch     : 未安装")
        failed = True
    try:
        import ultralytics

        print(f"Ultralytics : {ultralytics.__version__}")
    except ImportError:
        print("Ultralytics : 未安装")
        failed = True
    try:
        from PyQt5.QtCore import QT_VERSION_STR

        print(f"PyQt5       : Qt {QT_VERSION_STR}")
    except ImportError:
        print("PyQt5       : 未安装")
        failed = True

    import config

    weights = config.default_weights()
    if weights is None:
        print("模型权重    : 没有找到（界面能起来，但检测按钮不可用）")
        print("              期望位置：03_training/weights/baseline.pt")
    else:
        print(f"模型权重    : {weights}  ({weights.stat().st_size / 1024 / 1024:.1f} MB)")

    print(f"数据库      : {config.DB_PATH}")
    print(f"结果目录    : {config.RESULTS_DIR}")
    print("-" * 62)
    print("自检不通过，请先解决上面标红的问题" if failed else "环境自检通过")
    return 1 if failed else 0


def cli_detect(paths: list[str], out_dir: Path, weights: str, conf: float,
               imgsz: int, save: bool, tiling: str = "auto") -> int:
    """不开界面，直接对文件/文件夹批量检测。方便服务器上跑、也方便自动化测试。"""
    from core.detector import Detector, draw
    from utils.imageio import imread, imwrite, list_images

    w = Path(weights) if weights else config.default_weights()
    if w is None or not Path(w).is_file():
        print("[FATAL] 找不到权重文件，用 --weights 指定")
        return 2

    # 展开输入
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(list_images(p))
        elif p.is_file():
            files.append(p)
        else:
            print(f"[跳过] 路径不存在：{p}")
    if not files:
        print("[FATAL] 没有可检测的图片")
        return 2

    enable = tiling != "off"
    det = Detector(weights=w, device="auto", conf=conf, iou=0.45, imgsz=imgsz,
                   enable_tiling=enable)
    det.load()
    forced = {"auto": None, "on": True, "off": False}[tiling]
    print(f"模型      : {Path(w).name}")
    print(f"设备      : {det.device}")
    print(f"输入尺寸  : {imgsz}")
    print(f"置信度阈值: {conf}")
    print(f"大图切片  : {tiling}" + ("（短边>%.0fpx 自动切片）" % (imgsz * det.tile_trigger_ratio)
                                    if tiling == "auto" else ""))
    print(f"待检测    : {len(files)} 张")
    print("-" * 70)

    out_dir.mkdir(parents=True, exist_ok=True)
    total_box = 0
    total_ms = 0.0
    for p in files:
        r = det.detect_path(p, tiled=forced)
        if not r.ok:
            print(f"{p.name:<40} {r.error}")
            continue
        total_box += r.count
        total_ms += r.elapsed_ms
        detail = ", ".join(f"{d.cls_name}:{d.conf:.2f}" for d in r.detections[:4])
        tile_note = f" [{r.n_tiles}片]" if r.tiled else ""
        print(f"{p.name:<40} {r.count:>3} 处  {r.elapsed_ms:>7.0f} ms{ tile_note:<9}  {detail}")
        if save:
            img = imread(p)
            if img is not None:
                imwrite(out_dir / f"{p.stem}_det{p.suffix or '.jpg'}", draw(img, r))

    print("-" * 70)
    print(f"合计 {total_box} 处缺陷，平均 {total_ms / len(files):.0f} ms/张")
    if save:
        print(f"标注图已输出到：{out_dir}")
    return 0


def _preload_torch() -> None:
    """
    在导入 PyQt5 之前先把 torch / ultralytics 拉进来。

    原因：Windows 上如果先建了 QApplication 再 import torch，torch 的
    c10.dll 会初始化失败，报
        [WinError 1114] 动态链接库(DLL)初始化例程失败。
        Error loading "...\\torch\\lib\\c10.dll" or one of its dependencies.
    这是 PyQt5 与 torch 的 DLL 搜索路径冲突，调整两者的导入顺序即可绕开。
    """
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] 预加载 torch 失败：{exc}")
        return
    try:
        import ultralytics  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] 预加载 ultralytics 失败：{exc}")


def install_excepthook() -> None:
    """把未捕获异常写进日志并弹窗，避免界面"闪一下就没了"。"""
    import time
    import traceback

    log = ROOT / "04_system" / "results" / "crash.log"

    def hook(exc_type, exc, tb):  # noqa: ANN001
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        print(text, file=sys.stderr)
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a", encoding="utf-8") as fh:
                fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n{text}")
        except Exception:
            pass
        from PyQt5.QtWidgets import QApplication, QMessageBox

        if QApplication.instance() is not None:
            QMessageBox.critical(
                None, "程序出错",
                f"{exc_type.__name__}: {exc}\n\n详细信息已写入：\n{log}")

    sys.excepthook = hook


def gui_batch_test(folder: str, out_png: str) -> int:
    """端到端自测：真开界面、真跑后台线程批量检测、真写数据库，最后截图并汇报。"""
    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from utils.imageio import list_images

    paths = list_images(Path(folder))
    if not paths:
        print(f"[FATAL] 文件夹里没有图片：{folder}")
        return 2
    print(f"待检测 {len(paths)} 张：{[p.name for p in paths]}")

    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow()
    if win.detector is None:
        print("[FATAL] 没有可用权重")
        return 2
    win.show()
    app.processEvents()

    win.pending_paths = list(paths)
    win.load_image(paths[0])
    app.processEvents()
    win.on_run()

    failures: list[str] = []
    if win.worker is not None:
        win.worker.failed.connect(failures.append)

    state = {"seen_running": False}

    def poll() -> None:
        w = win.worker
        if w is None:
            return
        if w.isRunning():
            state["seen_running"] = True
            return
        if state["seen_running"]:
            timer.stop()
            win.grab().save(str(out_png))
            app.quit()

    timer = QTimer()
    timer.timeout.connect(poll)
    timer.start(200)
    QTimer.singleShot(600_000, app.quit)
    app.exec_()
    timer.stop()
    if win.worker is not None:
        win.worker.wait(5000)

    print("-" * 62)
    print(f"本批检测结果数：{len(win.session_results)}")
    for r in win.session_results:
        print(f"  {Path(r.image_path).name:<42} {r.count:>3} 处  {r.elapsed_ms:>7.0f} ms")
    if failures:
        print(f"失败 {len(failures)} 张：")
        for f in failures:
            print("  -", f)
    print(f"状态栏：{win.status_msg.text()}")
    if win.store is not None:
        c = win.store.counts()
        print(f"数据库累计：图片 {c['images']} 张 / 批次 {c['runs']} 次 / 缺陷 {c['detections']} 处")
    print(f"表格行数：{win.table.rowCount()}")
    print(f"截图：{out_png}")
    ok = len(win.session_results) == len(paths) and win.table.rowCount() >= 0
    print("✅ 端到端自测通过" if ok else "❌ 端到端自测失败：有图片没出结果")
    return 0 if ok else 1


def main() -> int:
    enable_utf8_console()
    ap = argparse.ArgumentParser(description="印制电路板AOI检测系统")
    ap.add_argument("--dry-run", action="store_true", help="只做启动自检，不开界面")
    ap.add_argument("--self-test", action="store_true", help="建窗截图，检查版面")
    ap.add_argument("--stats-shot", action="store_true", help="把「结果统计」弹窗截图下来")
    ap.add_argument("--out", default="", help="--self-test 的截图输出路径")
    ap.add_argument("--detect", nargs="*", default=None, metavar="PATH",
                    help="不开界面，直接检测指定文件或文件夹")
    ap.add_argument("--weights", default="", help="指定权重文件")
    ap.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    ap.add_argument("--imgsz", type=int, default=640, help="推理输入尺寸")
    ap.add_argument("--no-save", action="store_true", help="不保存标注图")
    ap.add_argument("--tiling", default="auto", choices=["auto", "on", "off"],
                    help="大图切片推理：auto=按尺寸自动，on=强制，off=关闭")
    ap.add_argument("--gui-batch", default="", metavar="FOLDER",
                    help="端到端自测：开界面批量检测一个文件夹，截图并打印结果")
    ap.add_argument("--reset-db", action="store_true",
                    help="清空检测记录库（换真模型后先清一次，避免演示时翻出旧类别）")
    args = ap.parse_args()

    if args.reset_db:
        import config
        from data.db import Store

        store = Store(config.DB_PATH)
        before = store.counts()
        store.clear_all()
        print(f"已清空检测库：{config.DB_PATH}")
        print(f"  清理前 图片 {before.get('images', 0)} / 批次 {before.get('runs', 0)} "
              f"/ 缺陷 {before.get('detections', 0)}")
        left = store.counts()
        print(f"  清理后 图片 {left.get('images', 0)} / 批次 {left.get('runs', 0)} "
              f"/ 缺陷 {left.get('detections', 0)}")
        return 0

    # 必须早于任何 PyQt5 导入，否则 torch 的 c10.dll 在 Windows 上会初始化失败
    _preload_torch()

    if args.detect is not None:
        import config

        return cli_detect(args.detect, config.RESULTS_DIR, args.weights,
                          args.conf, args.imgsz, not args.no_save, args.tiling)

    if args.gui_batch:
        install_excepthook()
        out = Path(args.out) if args.out else (ROOT / "04_system" / "results" / "ui_batch.png")
        return gui_batch_test(args.gui_batch, out)

    code = preflight()
    if args.dry_run:
        return code
    if code != 0 and args.self_test:
        return code

    from PyQt5.QtWidgets import QApplication

    install_excepthook()
    app = QApplication(sys.argv)
    app.setApplicationName("PCB AOI Inspection")

    icon_path = ROOT / "04_system" / "assets" / "app.ico"
    if icon_path.is_file():
        from PyQt5.QtGui import QIcon

        app.setWindowIcon(QIcon(str(icon_path)))

    if args.self_test:
        from ui.main_window import run_self_test

        out = Path(args.out) if args.out else (ROOT / "04_system" / "results" / "ui_selftest.png")
        return run_self_test(out)

    if args.stats_shot:
        from ui.main_window import run_stats_shot

        out = Path(args.out) if args.out else (ROOT / "04_system" / "results" / "ui_stats.png")
        return run_stats_shot(out)

    from ui.main_window import MainWindow

    win = MainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
