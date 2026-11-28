#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
selftest_dragdrop.py —— 界面拖拽入图自测

为什么单独有这个脚本
--------------------
界面上一直写着「或把图片拖进来」，但 `ImageCanvas` 只调了 `setAcceptDrops(True)`，
从没实现 `dragEnterEvent` / `dropEvent`：Qt 里"允许拖入"不等于"会处理拖入"，
所以用户把图片拖进左侧画布时毫无反应，只能点「选择图片」。

这个自测把四个事件处理器和主窗口的回调接线一起验证一遍，避免以后又退回"写着能拖、其实不能"。

注意：不要用 `QT_QPA_PLATFORM=offscreen`。本机 PyQt5 的 offscreen 插件建主窗口会直接
崩掉（0xC0000005 访问违例）；用真实窗口平台，但只建窗不 exec，不会停留。

用法
----
    python tools\\selftest_dragdrop.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "04_system" / "src"
for p in (str(SRC), str(SRC / "ui")):
    if p not in sys.path:
        sys.path.insert(0, p)

# 与 main.py 同序：先 torch 再 PyQt5，否则 c10.dll 会初始化失败
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "03_training" / ".ultralytics"))

WORK = ROOT / "tools" / "_tmp" / "dragdrop_selftest"
IMG_DIR = ROOT / "02_data" / "raw" / "VOC_PCB" / "JPEGImages"

failures: list[str] = []
checks = 0


def _utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def check(cond: bool, msg: str) -> None:
    global checks
    checks += 1
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        failures.append(msg)


def main() -> int:
    _utf8()
    print("=" * 60)
    print("界面自测：拖拽入图")
    print("=" * 60)

    import torch  # noqa: F401  先 torch 再 PyQt5
    from PyQt5.QtCore import QMimeData, QPoint, Qt, QUrl
    from PyQt5.QtGui import QDragEnterEvent, QDropEvent
    from PyQt5.QtWidgets import QApplication

    import main_window as mw

    WORK.mkdir(parents=True, exist_ok=True)
    not_image = WORK / "note.txt"
    not_image.write_text("拖拽自测：这不是图片", encoding="utf-8")

    images = sorted(p for p in IMG_DIR.glob("*")
                    if p.suffix.lower() in mw.ImageCanvas.SUFFIXES)
    if not images:
        print(f"[FAIL] 找不到测试图片：{IMG_DIR}")
        return 1
    images = images[:3]

    app = QApplication(sys.argv)  # noqa: F841
    win = mw.MainWindow()

    # QDropEvent 只持有 QMimeData 的裸指针：Python 侧一旦回收 mime，mimeData() 就指向
    # 已释放内存（实测 0xC0000005）。真实拖拽时 mime 由 Qt 持有，这里手动保活。
    keep: list[object] = []

    def mime_for(paths: list[Path]) -> QMimeData:
        m = QMimeData()
        m.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
        return m

    def drop(paths: list[Path]) -> None:
        m = mime_for(paths)
        ev = QDropEvent(QPoint(20, 20), Qt.CopyAction, m,
                        Qt.LeftButton, Qt.NoModifier)
        ev._mime_keepalive = m  # type: ignore[attr-defined]
        keep.append(ev)
        win.canvas.dropEvent(ev)

    def drag_enter(paths: list[Path]) -> QDragEnterEvent:
        m = mime_for(paths)
        ev = QDragEnterEvent(QPoint(20, 20), Qt.CopyAction, m,
                             Qt.LeftButton, Qt.NoModifier)
        ev._mime_keepalive = m  # type: ignore[attr-defined]
        keep.append(ev)
        win.canvas.dragEnterEvent(ev)
        return ev

    # 1) 画布是否真的接上了主窗口回调（没接就等于没实现）
    check(win.canvas.drop_callback is not None, "画布已接上 drop_callback")

    # 2~4) 单张拖入
    one = images[0]
    win.canvas.clear_image()
    win.pending_paths = []
    drop([one])
    check(win.canvas._pixmap is not None, "单张拖入后画布显示该图")
    check(win.pending_paths == [one], "单张拖入后 pending_paths 正确")
    check("已载入" in win.status_msg.text(), "单张拖入后状态栏提示已载入")

    # 5~6) 多张拖入当一批
    win.pending_paths = []
    drop(images)
    check(len(win.pending_paths) == len(images), f"多张拖入后收下 {len(images)} 张")
    check("批量处理" in win.status_msg.text(), "多张拖入后提示可批量检测")

    # 7) 非图片：dragEnter 不接受
    check(not drag_enter([not_image]).isAccepted(), "非图片 dragEnter 被拒绝")

    # 8) 非图片：drop 给出提示
    drop([not_image])
    check("只接受图片文件" in win.status_msg.text(), "非图片 drop 给出拒绝提示")

    # 9) 图片：dragEnter 接受
    check(drag_enter([one]).isAccepted(), "图片 dragEnter 被接受")

    # 10) 混合拖入只取图片
    win.pending_paths = []
    drop([images[0], not_image, images[1]])
    check(win.pending_paths == [images[0], images[1]], "混合拖入只收图片")

    print()
    if failures:
        print(f"[FAILED] {checks - len(failures)}/{checks} 通过，失败 {len(failures)} 项")
        return 1
    print(f"[OK] 拖拽入图 {checks}/{checks} 通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())