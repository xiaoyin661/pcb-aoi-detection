#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_yolo11.py —— YOLO11 训练入口（带固定种子、断点续训、结果归档）

为什么还要包一层，不直接 `yolo train`：
  论文里的实验必须可复现、可对比。这一层负责把"这次跑的是什么配置、种子多少、
  最终指标多少"落成文件，避免以后翻日志猜参数。

用法：
  # 本地 CPU 冒烟测试（只证明流程通，指标没有意义，1 分钟级）
  python 03_training/train_yolo11.py --config 03_training/configs/baseline.yaml --smoke

  # 云端 GPU 正式训练
  python 03_training/train_yolo11.py --config 03_training/configs/baseline.yaml --device 0

  # 断点续训（中断后接着跑）
  python 03_training/train_yolo11.py --config 03_training/configs/baseline.yaml --resume

  # 命令行临时覆盖任意配置项
  python 03_training/train_yolo11.py --config ... --set epochs=300 imgsz=1024

产物：
  03_training/logs/<run_name>/           ultralytics 原始输出（results.csv、曲线、混淆矩阵）
  03_training/weights/<run_name>.pt      best.pt 的副本，命名带实验名，便于系统直接加载
  03_training/logs/<run_name>/summary.md 本次实验的参数与最终指标快照
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 必须在 import ultralytics 之前设置，否则会往 C:\Users\<me>\AppData\Roaming
# 写 settings.json，在那台机器上会 Permission denied 并每次刷两条 ERROR
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "03_training" / ".ultralytics"))

# 允许在 yaml / --set 里出现、并原样交给 ultralytics 的可选参数
PASS_THROUGH = (
    # 增强
    "mosaic", "close_mosaic", "mixup", "cutmix", "copy_paste",
    "degrees", "translate", "scale", "shear", "perspective",
    "fliplr", "flipud", "hsv_h", "hsv_s", "hsv_v", "erasing",
    # 优化
    "cos_lr", "lrf", "warmup_epochs", "warmup_momentum", "weight_decay",
    "momentum", "box", "cls", "dfl", "nbs",
    # 数据与训练策略
    "fraction", "single_cls", "rect", "multi_scale", "overlap_mask",
    "mask_ratio", "freeze", "save_period", "val", "plots", "dropout",
)


def enable_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def load_config(path: Path) -> dict:
    """读一个极简 yaml（key: value，支持 # 注释）。不引入 pyyaml 依赖也无所谓。"""
    try:
        import yaml  # type: ignore

        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return {str(k): v for k, v in data.items()}
    except ImportError:
        pass

    cfg: dict = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip().strip("'\"")
        if v.lower() in ("true", "false"):
            cfg[k] = v.lower() == "true"
            continue
        for cast in (int, float):
            try:
                cfg[k] = cast(v)
                break
            except ValueError:
                continue
        else:
            cfg[k] = v
    return cfg
def typed_scalar(v: str):
    """把命令行/YAML 里的字符串还原成真正的类型。

    为什么必须有：ultralytics 对参数类型很严格——`batch="2"` 会直接
    `TypeError: 'batch=2' is of invalid type str`。而 `--set batch=2`
    天然拿到的就是字符串，必须在这里转成 int。
    """
    s = str(v).strip().strip("'\"")
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    if s.lower() in ("none", "null", ""):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p)


def preflight(cfg: dict, device: str) -> None:
    """开跑前的硬检查：数据在不在、权重在不在、有没有 GPU。"""
    import torch
    from ultralytics import YOLO  # noqa: F401  （只为触发一次导入错误，尽早暴露）

    data_yaml = resolve(cfg["data"])
    if not data_yaml.is_file():
        print(f"[FATAL] data.yaml 不存在：{data_yaml}")
        print("        先跑 tools/voc2yolo.py 与 tools/tile_dataset.py")
        raise SystemExit(2)
    print(f"数据集    : {data_yaml}")

    model = str(cfg["model"])
    mp = resolve(model)
    if mp.is_file():
        print(f"预训练权重: {mp}（本地）")
        cfg["model"] = str(mp)
    else:
        print(f"预训练权重: {model}（本地没有，ultralytics 会自动下载）")

    has_cuda = torch.cuda.is_available()
    print(f"CUDA      : {'可用 ' + torch.cuda.get_device_name(0) if has_cuda else '不可用（CPU）'}")
    if device in ("0", "0,1", "cuda", "auto"):
        if not has_cuda:
            print("[警告] 指定了 GPU 但本机没有可用 CUDA。")
            print("       本机是 Intel 核显，训练必须上云端（Kaggle / AutoDL / Colab）。")
            print("       本地只做 --smoke 冒烟测试：--smoke 会自动切到 cpu。")
            raise SystemExit(3)


def pick_best(project: Path, run_name: str) -> Path | None:
    cand = project / run_name / "weights" / "best.pt"
    if cand.is_file():
        return cand
    # 非空目录重跑时 ultralytics 会加后缀 run2 / run3
    hits = sorted(project.glob(f"{run_name}*/weights/best.pt"))
    return hits[-1] if hits else None


def read_final_metrics(results_csv: Path) -> dict[str, str]:
    """从 results.csv 取最后一行关键指标。列名里有空格，做一次清洗。"""
    if not results_csv.is_file():
        return {}
    with results_csv.open(encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    last = rows[-1]
    keep = {
        "epoch", "time",
        "metrics/precision(B)", "metrics/recall(B)",
        "metrics/mAP50(B)", "metrics/mAP50-95(B)",
        "train/box_loss", "train/cls_loss", "train/dfl_loss",
        "val/box_loss", "val/cls_loss", "val/dfl_loss",
    }
    out: dict[str, str] = {}
    for k, v in last.items():
        k2 = (k or "").strip()
        if k2 in keep:
            try:
                out[k2] = f"{float(v):.5f}"
            except (TypeError, ValueError):
                out[k2] = str(v)
    return out


def write_summary(log_dir: Path, cfg: dict, metrics: dict[str, str], best: Path | None) -> None:
    L: list[str] = []
    A = L.append
    A(f"# 实验快照：{cfg.get('run_name', 'run')}\n")
    A("> 由 `03_training/train_yolo11.py` 自动生成\n")
    A("## 配置\n")
    A("| 项 | 值 |")
    A("| --- | --- |")
    for k in sorted(cfg):
        A(f"| {k} | `{cfg[k]}` |")
    A("")
    A("## 最终指标（results.csv 最后一行）\n")
    if metrics:
        A("| 指标 | 值 |")
        A("| --- | --- |")
        for k in ("epoch", "metrics/precision(B)", "metrics/recall(B)",
                  "metrics/mAP50(B)", "metrics/mAP50-95(B)",
                  "train/box_loss", "train/cls_loss", "train/dfl_loss",
                  "val/box_loss", "val/cls_loss", "val/dfl_loss", "time"):
            if k in metrics:
                A(f"| {k} | {metrics[k]} |")
    else:
        A("（没读到 results.csv，可能训练没跑完）")
    A("")
    A("## 权重\n")
    A(f"- best.pt: `{best}`" if best else "- best.pt: **没找到**")
    (log_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    enable_utf8_console()

    ap = argparse.ArgumentParser(description="YOLO11 训练（可复现 + 结果归档）")
    ap.add_argument("--config", required=True, help="配置文件路径，如 03_training/configs/baseline.yaml")
    ap.add_argument("--device", default="", help="覆盖配置里的 device，如 0 / cpu")
    ap.add_argument("--epochs", type=int, default=0, help="覆盖配置里的 epochs")
    ap.add_argument("--resume", action="store_true", help="断点续训")
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟测试：1 epoch、imgsz 320、batch 2、CPU，仅证明流程通")
    ap.add_argument("--set", nargs="*", default=[], metavar="K=V",
                    help="临时覆盖任意配置项，如 --set imgsz=1024 batch=8")
    ap.add_argument("--force-archive", action="store_true",
                    help="允许用本次结果覆盖 03_training/weights/ 下同名权重")
    args = ap.parse_args()

    cfg_path = resolve(args.config)
    if not cfg_path.is_file():
        print(f"[FATAL] 配置文件不存在：{cfg_path}")
        return 2
    cfg = load_config(cfg_path)
    print(f"配置文件  : {cfg_path}")
    print(f"实验名    : {cfg.get('run_name', '(未命名)')}")

    # 覆盖
    for kv in args.set:
        if "=" not in kv:
            print(f"[警告] 忽略无法解析的覆盖项：{kv}")
            continue
        k, v = kv.split("=", 1)
        cfg[k.strip()] = typed_scalar(v)
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.device:
        cfg["device"] = args.device
    if args.smoke:
        cfg.update({"epochs": 1, "imgsz": 320, "batch": 2, "device": "cpu",
                    "workers": 0, "run_name": f"{cfg.get('run_name', 'run')}_smoke"})

    device = str(cfg.get("device", "0"))
    # 没 GPU 又没显式给 cpu 时，先别让 ultralytics 报一长串错
    try:
        import torch

        if not torch.cuda.is_available() and device not in ("cpu",):
            print("[FATAL] 本机 CUDA 不可用，device 必须显式写 cpu（或上云端 GPU）。")
            return 3
    except ImportError:
        print("[FATAL] 没装 torch，先激活虚拟环境：.venv\\Scripts\\Activate.ps1")
        return 2

    preflight(cfg, device)

    from ultralytics import YOLO

    project = resolve(cfg.get("project", "03_training/logs"))
    run_name = str(cfg.get("run_name", "run"))
    project.mkdir(parents=True, exist_ok=True)

    train_args = {
        "data": str(resolve(cfg["data"])),
        "epochs": int(cfg.get("epochs", 100)),
        "imgsz": int(cfg.get("imgsz", 640)),
        "batch": cfg.get("batch", 16),
        "device": device,
        "workers": int(cfg.get("workers", 8)),
        "patience": int(cfg.get("patience", 30)),
        "seed": int(cfg.get("seed", 42)),
        "deterministic": bool(cfg.get("deterministic", True)),
        "amp": bool(cfg.get("amp", True)),
        "cache": cfg.get("cache", False),
        "project": str(project),
        "name": run_name,
        "exist_ok": False,
        "plots": True,
        "val": True,
        "save": True,
        "verbose": True,
    }
    if "optimizer" in cfg and str(cfg["optimizer"]).lower() != "auto":
        train_args["optimizer"] = str(cfg["optimizer"])
    if "lr0" in cfg:
        train_args["lr0"] = float(cfg["lr0"])
    if "pretrained" in cfg:
        train_args["pretrained"] = bool(cfg["pretrained"])

    # 原样透传的可选参数：上面那个 train_args 是"固定白名单"，缺了谁就被静默丢弃。
    # 曾经因此踩过两个坑：b4_nomosaic.yaml 里写的 mosaic: 0.0 根本没生效（对比实验等于白跑），
    # --set fraction=0.2 也被忽略（以为只跑了 20% 数据，实际跑了全量）。
    for k in PASS_THROUGH:
        if k in cfg:
            train_args[k] = cfg[k]

    print("-" * 66)
    print("训练参数：")
    for k, v in train_args.items():
        print(f"  {k:<14} {v}")
    print("-" * 66)

    model = YOLO(str(cfg["model"]))
    results = model.train(resume=args.resume, **train_args)

    # ---- 归档 ----
    # 绝不静默覆盖已有权重：一次 2 epoch 的试跑就能把辛苦训出来的 baseline.pt 顶掉，
    # 而系统默认优先加载 baseline.pt，第二天演示就变成用垃圾模型跑。
    log_dir = Path(results.save_dir) if getattr(results, "save_dir", None) else project / run_name
    best = pick_best(project, run_name)
    if args.smoke:
        print("[跳过归档] --smoke 只验流程，不往 weights 目录写文件。")
        best = None
    if best is not None:
        wdir = ROOT / "03_training" / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        target = wdir / f"{run_name}.pt"
        if target.exists() and not args.force_archive:
            print(f"[跳过归档] {target.name} 已存在，未覆盖。")
            print(f"           本次 best.pt 在 {best}")
            print(f"           确实要替换请加 --force-archive，或换个 run_name。")
        else:
            shutil.copy2(best, target)
            print(f"best.pt 已归档：{target}")
    else:
        print("[警告] 没找到 best.pt")

    metrics = read_final_metrics(log_dir / "results.csv")
    write_summary(log_dir, {**cfg, "device": device}, metrics, best)

    print("-" * 66)
    if metrics:
        print("最终指标：")
        for k in ("metrics/precision(B)", "metrics/recall(B)",
                  "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
            if k in metrics:
                print(f"  {k:<26} {metrics[k]}")
    print(f"日志目录：{log_dir}")
    print(f"实验快照：{log_dir / 'summary.md'}")
    if args.smoke:
        print("\n提示：--smoke 只验证流程，1 epoch 的指标不能写进论文。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
