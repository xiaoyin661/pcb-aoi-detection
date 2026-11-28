# -*- coding: utf-8 -*-
"""环境自检 + 第一次推理演示。

用途：验证"Python → PyTorch → Ultralytics → YOLO 模型 → 推理"这条链路能否跑通。
注意：这次用的是 COCO 预训练模型（yolo11n.pt），它认识的是"人、车、猫"这些日常物体，
      不认识电路板缺陷。所以看到电路板照片上检测不出东西是正常的。
      这一步只证明"工具装好了、模型能跑"，不证明"能检缺陷"。
      真正的缺陷检测模型要等你自己训练出来。

运行：
    .venv\\Scripts\\python.exe tools\\test_env.py
"""

import os
import sys
import time
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "assets" / "medion_main_printed_circuit_board.jpg"
OUT_DIR = ROOT / "04_system" / "results"
FALLBACK_OUT = ROOT / "tools" / "_tmp" / "results"


def setup_ultralytics_home():
    """把 ultralytics 的配置目录搬到项目里。

    默认它要写 C:\\Users\\<你>\\AppData\\Roaming\\Ultralytics\\settings.json，
    在受限环境/权限异常时会报 [Errno 13] Permission denied，而且每次运行都报。
    指到项目内既不会再报错，也让配置跟着项目走。
    """
    cfg = ROOT / "03_training" / ".ultralytics"
    try:
        cfg.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(cfg)
    except Exception:
        pass


def enable_utf8_console():
    """Windows 控制台默认 GBK，中文输出会乱码。切成 UTF-8。"""
    if sys.platform != "win32":
        return
    try:
        import subprocess
        subprocess.run("chcp 65001", shell=True, capture_output=True)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def pick_out_dir():
    """挑一个真正能写的输出目录（某些目录可能被系统权限挡住）。"""
    for d in (OUT_DIR, FALLBACK_OUT):
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return d
        except Exception:
            continue
    return Path.cwd()


def line(title=""):
    print("\n" + "=" * 60)
    if title:
        print(title)
        print("=" * 60)


def _resolve_weights():
    """找 yolo11n.pt：优先用本地已下载的，实在没有才让 ultralytics 联网下。

    GitHub 在国内经常几十 kB/s，自动下载会卡很久，所以先找本地副本。
    """
    candidates = [
        ROOT / "03_training" / "weights" / "yolo11n.pt",
        ROOT / "tools" / "_tmp" / "weights" / "yolo11n.pt",
        Path("yolo11n.pt"),
    ]
    for p in candidates:
        try:
            if p.exists() and p.stat().st_size > 4 * 1024 * 1024:
                print("使用本地权重:", p, "(%.1f MB)" % (p.stat().st_size / 1024 / 1024))
                return str(p)
        except OSError:
            continue
    print("本地没有可用权重，尝试联网下载 yolo11n.pt（可能很慢）...")
    return "yolo11n.pt"


def main():
    enable_utf8_console()
    setup_ultralytics_home()
    line("1. 基础环境")
    print("Python :", sys.version.split()[0])
    print("解释器 :", sys.executable)
    print("系统   :", platform.platform())

    try:
        import torch
        print("PyTorch:", torch.__version__)
        print("CUDA可用:", torch.cuda.is_available())
        if not torch.cuda.is_available():
            print("  -> 没有 GPU，推理用 CPU（可以），训练建议上云端")
    except ImportError:
        print("[X] 没装 PyTorch。执行：pip install ultralytics")
        return 1

    try:
        import ultralytics
        print("Ultralytics:", ultralytics.__version__)
    except ImportError:
        print("[X] 没装 Ultralytics。执行：pip install ultralytics")
        return 1

    line("2. 加载预训练模型（首次运行会自动下载 yolo11n.pt，约 5 MB）")
    from ultralytics import YOLO

    model = YOLO(_resolve_weights())
    print("模型加载完成")

    if not SAMPLE.exists():
        print("[X] 找不到示例图片:", SAMPLE)
        print("    随便找一张 .jpg 改名放到这个路径也行。")
        return 1

    line("3. 跑一次推理")
    t0 = time.time()
    results = model(str(SAMPLE), verbose=False)
    cost = time.time() - t0
    r = results[0]
    print("推理耗时: %.2f 秒" % cost)
    print("图片尺寸:", r.orig_shape)
    print("检测到物体数:", len(r.boxes))

    names = r.names
    for b in r.boxes:
        cls_id = int(b.cls[0])
        conf = float(b.conf[0])
        xyxy = [round(float(v), 1) for v in b.xyxy[0]]
        print("  - %-12s 置信度=%.2f  坐标=%s" % (names[cls_id], conf, xyxy))

    line("4. 保存带标注的结果图")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "demo_detect.jpg"
    r.save(filename=str(out_path))
    print("已保存:", out_path)
    print("（打开图片看看，如果有框，说明整条链路是通的）")

    line("结论")
    print("环境自检通过：Python / PyTorch / Ultralytics / 模型推理 全部正常。")
    print()
    print("提醒：上面检测到的是 COCO 类别（人、车之类），不是电路板缺陷。")
    print("      要让模型认识'开路、短路、鼠咬'这些缺陷，必须用电路板数据集重新训练。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
