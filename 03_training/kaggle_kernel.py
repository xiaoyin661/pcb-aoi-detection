# -*- coding: utf-8 -*-
"""Kaggle / AutoDL 云端训练脚本：一次跑完四组对比实验。

为什么要在本地写好这个脚本：
- 云端是**按小时计费**的，在 Notebook 里现场调试等于烧钱；
- 四组实验参数只差一项，手敲四次很容易打错一个参数，整个对比就废了；
- Kaggle 单次会话限 12 小时，跑不完必须能续上（`save_period` + `resume`）。

用法（Kaggle Notebook 里，把本文件内容整段粘进一个 cell 直接运行）：

    # 1) 先只跑基线，确认链路通
    !python kaggle_kernel.py --only baseline --epochs 3

    # 2) 通了再全量跑四组
    !python kaggle_kernel.py --epochs 60 --budget-hours 10.5

AutoDL / 本机也可以直接跑，只是要多给 `--data-root`。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PLACEHOLDER = "__DATASET_ROOT__"
WORK = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))


# ---------------------------------------------------------------- 数据集定位

def _extract_dataset_archive() -> list[Path]:
    """把 /kaggle/input 下的 zip 解压到可写目录，返回其中的 data.yaml。

    为什么需要这一步：Kaggle 数据集只允许整包上传（1.18GB 一个 zip 最省事），
    而 rglob 看不见压缩包内部；不解压的话云端必定报 "没找到 data.yaml"。
    """
    out = WORK / "dataset"
    if (out / "data.yaml").exists():
        return [out / "data.yaml"]
    archives: list[Path] = []
    for base in (Path("/kaggle/input"), Path("/content"), Path("/root/autodl-tmp")):
        if base.is_dir():
            archives.extend(base.rglob("*.zip"))
    if not archives:
        return []
    # 有多个包时优先带 pku/pcb 的，其次挑最大的（我们的包 1.18GB）
    archives.sort(key=lambda p: (("pku" not in str(p).lower()), -p.stat().st_size))
    arc = archives[0]
    print(f"[DATA] 发现压缩包 {arc}（{arc.stat().st_size/2**30:.2f} GB），解压到 {out} …", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(arc) as zf:
        zf.extractall(out)
    n = len(list(out.rglob("*.jpg")))
    print(f"[DATA] 解压完成，共 {n} 张 jpg", flush=True)
    return list(out.rglob("data.yaml"))


def find_dataset_root(explicit: str | None = None) -> Path:
    """找到含 data.yaml 的数据集根目录（返回绝对路径）。"""
    if explicit:
        p = Path(explicit).resolve()
        if not (p / "data.yaml").exists():
            raise SystemExit(f"[FATAL] --data-root 下没有 data.yaml：{p}")
        return p

    cands: list[Path] = []
    for base in (Path("/kaggle/input"), Path("/content"), Path("/root/autodl-tmp"), Path(".")):
        if base.is_dir():
            cands.extend(p for p in base.rglob("data.yaml"))
    if not cands:
        cands = _extract_dataset_archive()
    if not cands:
        raise SystemExit(
            "[FATAL] 没找到 data.yaml。\n"
            "        Kaggle 请先上传数据集（tools/pack_dataset.py 生成的 zip），\n"
            "        或用 --data-root 指定解压后的目录。"
        )
    # 优先选路径里带 pku / pcb 的，避免误选别的数据集
    cands.sort(key=lambda p: (("pku" not in str(p).lower()), len(str(p))))
    return cands[0].parent.resolve()


def materialize_dataset(root: Path) -> Path:
    """把数据集复制到 WORK 本地盘后再训练，返回新的根目录。

    为什么必须这么做：`/kaggle/input` 是只读网络挂载（GCS），ultralytics 在
    `check_det_dataset` 阶段要逐图 stat/校验标签。实测 3 轮冒烟从启动到第 1 轮
    开始花了 **2222 秒（37 分钟）**（results.csv 第 1 行 time=2222.06），而每轮
    训练本身只有 **97 秒**——挂载 IO 比 GPU 计算慢了一个数量级。
    复制 1.28GB 到本地盘约 1~2 分钟，整场会话（2~4 组实验）只付一次。
    """
    if not (root / "images").is_dir():
        return root

    dst = WORK / "dataset_local"
    stamp = dst / ".copied"
    if stamp.exists():
        print(f"[DATA] 复用上次的本地数据集：{dst}", flush=True)
        return dst

    t0 = time.time()
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for sub in ("images", "labels"):
        src = root / sub
        if not src.is_dir():
            continue
        files = [p for p in src.rglob("*") if p.is_file()]
        # 必须并发复制：/kaggle/input 是 FUSE 网络挂载，单文件读延迟约 80ms，
        # 串行复制 2 万多个文件要半小时（基准实测 500 张图用了 82 秒）；
        # 换成 24 线程后同一批文件是"延迟并行"，能压到几分钟。
        with ThreadPoolExecutor(max_workers=24) as pool:
            futures = []
            for p in files:
                out = dst / p.relative_to(root)
                out.parent.mkdir(parents=True, exist_ok=True)
                futures.append(pool.submit(shutil.copy2, p, out))
            for f in futures:
                f.result()
                n += 1
        print(f"[DATA] 已复制 {sub}（累计 {n} 个文件，{time.time() - t0:.0f}s）", flush=True)

    # data.yaml 必须一起复制：调用方随后会用 make_train_yaml(new_root) 读它，
    # 少了这个文件整场实验在第一步就 FileNotFoundError（selftest_cloud 抓到过）。
    for extra in ("data.yaml", "classes.txt"):
        src = root / extra
        if src.is_file():
            shutil.copy2(src, dst / extra)

    stamp.write_text("ok", encoding="utf-8")
    print(f"[DATA] 本地化完成：{n} 个文件，耗时 {time.time() - t0:.0f}s → {dst}", flush=True)
    return dst


def make_train_yaml(root: Path) -> Path:
    """把 data.yaml 的占位符换成本地绝对路径，写到可写目录。"""
    src = root / "data.yaml"
    text = src.read_text(encoding="utf-8")
    if PLACEHOLDER in text:
        text = text.replace(PLACEHOLDER, root.as_posix())
    else:
        # 包里可能是本机绝对路径（D:/...），统一改成云端路径
        lines = []
        for line in text.splitlines():
            if line.startswith("path:"):
                lines.append(f"path: {root.as_posix()}")
            else:
                lines.append(line)
        text = "\n".join(lines) + "\n"

    WORK.mkdir(parents=True, exist_ok=True)
    dst = WORK / "data.yaml"
    dst.write_text(text, encoding="utf-8")
    return dst


# ---------------------------------------------------------------- 实验定义

# 四组实验只差一个自变量，顺序按"重要性 + 耗时"排：
# 基线必须有 → 高分辨率是全章最关键对照 → 关闭 Mosaic → 大模型最慢放最后
EXPERIMENTS = [
    {
        "name": "baseline",
        "model": "yolo11n.pt",
        "imgsz": 640,
        "batch": 16,
        "extra": {},
        "desc": "E1 基线（YOLO11n + 640 + 默认增强）",
    },
    {
        "name": "b5_imgsz1024",
        "model": "yolo11n.pt",
        "imgsz": 1024,
        "batch": 8,
        "extra": {},
        "desc": "E2 高分辨率（imgsz 1024，batch 减半）",
    },
    {
        "name": "b4_nomosaic",
        "model": "yolo11n.pt",
        "imgsz": 640,
        "batch": 16,
        "extra": {"mosaic": 0.0, "close_mosaic": 0},
        "desc": "E3 关闭 Mosaic（对照组，预期相反的假设）",
    },
    {
        "name": "b6_yolo11s",
        "model": "yolo11s.pt",
        "imgsz": 640,
        "batch": 16,
        "extra": {},
        "desc": "E4 大模型（YOLO11s）",
    },
]


def summarize_run(run_dir: Path) -> dict:
    """从 results.csv 取 best.pt 对应轮次的指标。

    必须"取 best 轮"而不是"取最后一轮"：早停触发后最后一轮往往是回落的，
    直接抄最后一轮会低估模型，而且和 best.pt 不是同一个模型。
    """
    csv = run_dir / "results.csv"
    if not csv.exists():
        return {}
    import csv as _csv

    with csv.open(encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return {}

    # ultralytics 的表头带前后空格（如 " metrics/mAP50-95(B)"），必须先 strip
    key_map = {k.strip(): k for k in rows[0]}
    key = key_map.get("metrics/mAP50-95(B)")
    if not key:
        return {}

    best = max(rows, key=lambda r: float(r[key]))
    out = {
        "best_epoch": int(float(best[key_map.get("epoch", "epoch")])),
        "mAP50-95": round(float(best[key]), 4),
    }
    for label, k in (("mAP50", "metrics/mAP50(B)"),
                     ("precision", "metrics/precision(B)"),
                     ("recall", "metrics/recall(B)")):
        col = key_map.get(k)
        if col:
            out[label] = round(float(best[col]), 4)
    return out


def train_one(data_yaml: Path, exp: dict, epochs: int, device: str,
              project: Path, resume_ok: bool = True) -> dict:
    """跑一组实验，返回指标摘要。"""
    from ultralytics import YOLO

    run_dir = project / exp["name"]
    last_pt = run_dir / "weights" / "last.pt"
    resumed = False
    t0 = time.time()

    args = dict(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=exp["imgsz"],
        batch=exp["batch"],
        patience=15,
        seed=42,
        deterministic=True,
        amp=True,
        device=device,
        workers=4,           # Kaggle 给 4 vCPU；本地盘读图 + 4 进程取数才喂得饱 T4
        project=str(project),
        name=exp["name"],
        exist_ok=True,
        save_period=10,      # 12h 被砍也能续
        plots=True,
        val=True,
        **exp["extra"],
    )

    if resume_ok and last_pt.exists():
        print(f"[resume] 发现 {last_pt}，从断点继续")
        model = YOLO(str(last_pt))
        model.train(resume=True)
        resumed = True
    else:
        model = YOLO(exp["model"])
        model.train(**args)

    elapsed = (time.time() - t0) / 3600.0
    best = run_dir / "weights" / "best.pt"

    summary = {
        "name": exp["name"],
        "desc": exp["desc"],
        "imgsz": exp["imgsz"],
        "model": exp["model"],
        "batch": exp["batch"],
        "extra": exp["extra"],
        "epochs": epochs,
        "hours": round(elapsed, 3),
        "resumed": resumed,
        "best_exists": best.exists(),
    }

    # 指标一律从 results.csv 回读：train() 的返回值结构随版本变，CSV 最稳
    summary.update(summarize_run(run_dir))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="云端四组对比实验")
    ap.add_argument("--data-root", default=None, help="解压后的数据集目录")
    ap.add_argument("--only", default=None, help="只跑某一组，如 baseline")
    ap.add_argument("--experiments", default=None,
                    help="按逗号顺序跑多组，如 baseline,b5_imgsz1024（分批跑时用）")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="0")
    ap.add_argument("--budget-hours", type=float, default=10.5,
                    help="会话可用小时数，剩余时间不足就停止启动新实验")
    ap.add_argument("--project", default=str(WORK / "logs"))
    # 在 Kaggle/Jupyter 里整段粘贴本文件时 sys.argv 会带上 ipykernel 的 "-f kernel.json"，
    # 用 parse_known_args 忽略这些无关参数，避免一粘进来就 SystemExit: 2。
    args, _unknown = ap.parse_known_args(argv)

    root = find_dataset_root(args.data_root)
    print("=" * 70)
    print(f"数据集根目录 : {root}")
    root = materialize_dataset(root)
    data_yaml = make_train_yaml(root)
    print(f"训练用 yaml  : {data_yaml}")
    print(data_yaml.read_text(encoding="utf-8"))
    print("=" * 70)

    todos = EXPERIMENTS
    # --only 跑单组；--experiments 按给定顺序跑多组（Kaggle 单会话有时限，四组要拆两次跑）
    picked = args.only or args.experiments
    if picked:
        want = [s.strip() for s in picked.split(",") if s.strip()]
        known = {e["name"]: e for e in EXPERIMENTS}
        missing = [w for w in want if w not in known]
        if missing:
            raise SystemExit(
                f"[FATAL] 没有叫 {', '.join(missing)} 的实验。可选：{', '.join(known)}"
            )
        todos = [known[w] for w in want]

    project = Path(args.project)
    project.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_start = time.time()
    for exp in todos:
        used = (time.time() - t_start) / 3600.0
        left = args.budget_hours - used
        # 每组预留 1.5 小时，不够就不再开新实验（宁可少一组，也别把会话跑死在半路）。
        # 但第一组必须放行：小预算会话（3 轮冒烟只有 1.5~2 小时）一上来按"剩余不足"
        # 跳过，内核会空转结束、experiment_summary.json 只有 {}，等于什么都没跑。
        if results and left < 1.5:
            print(f"\n[SKIP] {exp['name']}：剩余预算 {left:.1f} 小时，不足以完成一组实验")
            continue

        print(f"\n{'=' * 70}\n>>> {exp['name']}　{exp['desc']}\n{'=' * 70}")
        try:
            results.append(train_one(data_yaml, exp, args.epochs, args.device, project))
        except Exception as exc:                      # noqa: BLE001
            print(f"[FAIL] {exp['name']} 训练失败：{type(exc).__name__}: {exc}")
            results.append({"name": exp["name"], "desc": exp["desc"], "error": str(exc)})

    # ---- 汇总 ----
    out = WORK / "experiment_summary.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("汇总")
    print("=" * 70)
    print(f"{'实验':<16}{'imgsz':>6}{'模型':>10}{'mAP50':>9}{'mAP50-95':>10}{'耗时h':>8}")
    for r in results:
        if "error" in r:
            print(f"{r['name']:<16}{'-':>6}{'-':>10}{'FAILED':>9}{'':>10}{'':>8}")
            continue
        print(f"{r['name']:<16}{r['imgsz']:>6}{r['model']:>10}"
              f"{r.get('mAP50', 0):>9.4f}{r.get('mAP50-95', 0):>10.4f}{r['hours']:>8.2f}")
    print(f"\n明细已写入 {out}")

    # 打包 logs 便于下载（Kaggle 的 Output 面板可直接下）
    archive = shutil.make_archive(str(WORK / "logs_export"), "zip", str(project))
    print(f"日志已打包：{archive}")
    print("\n下载后在本地执行：")
    print("  1) 解压到 03_training/logs/")
    print("  2) 把各目录的 best.pt 复制成 03_training/weights/<实验名>.pt")
    print("  3) python tools\\aggregate_experiments.py   # 生成汇总表与曲线图")
    return 0


if __name__ == "__main__":
    sys.exit(main())
