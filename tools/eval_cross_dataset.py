"""跨数据集泛化验证（B8）：用训练好的权重在**另一个**数据集上只测不训。

为什么单独写一个脚本
--------------------
`train_yolo11.py` 里已经能跑 val，但那是"在同源验证集上看指标"。
跨数据集验证要回答的是另一个问题：**换个数据来源，精度掉多少**，
所以必须能独立指定权重、数据、并把结果写成可对比的报告。

用法
----
    python tools/eval_cross_dataset.py --weights 03_training/weights/baseline.pt \
        --data 02_data/processed/deeppcb_yolo/data.yaml --out 02_data/reports/03_跨数据集泛化.md

    # 和本数据集上的指标做对比（baseline 的汇总 csv 里就有 mAP50 / mAP50-95）
    python tools/eval_cross_dataset.py ... --baseline-json 03_training/logs/experiment_summary.json

注意
----
* 只测不训：本脚本不会修改权重，也不会写 logs。
* 不要用 `--conf` 的默认值判指标：ultralytics 的 val 会自己扫描置信度阈值，
  这里把 conf 压到 0.001，保证召回不被门槛截断（论文里报指标都这么做）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "03_training" / ".ultralytics"))

CLASS_CN = {
    "missing_hole": "缺孔",
    "mouse_bite": "鼠咬",
    "open_circuit": "开路",
    "short": "短路",
    "spur": "毛刺",
    "spurious_copper": "杂铜",
    # DeepPCB / 其他数据集的叫法
    "open": "开路",
    "mousebite": "鼠咬",
    "copper": "杂铜",
    "pin-hole": "针孔",
    "pin_hole": "针孔",
}


def cn(name: str) -> str:
    return CLASS_CN.get(str(name), str(name))


def _fix_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if os.name == "nt":
        os.system("chcp 65001 > nul")


def _per_class_arrays(metrics):
    """不同 ultralytics 版本暴露的位置不一样，逐个尝试。

    返回 (p, r, ap50, ap)，都是"每类一个数"的列表；拿不到就返回 None。
    """
    box = getattr(metrics, "box", None)
    if box is None:
        return None
    out = []
    for attr in ("p", "r", "ap50", "ap"):
        val = getattr(box, attr, None)
        if val is None:
            return None
        try:
            out.append([float(x) for x in val])
        except TypeError:
            return None
    return tuple(out)


def eval_one(weights: Path, data: Path, imgsz: int, device: str, split: str):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data),
        split=split,
        imgsz=imgsz,
        conf=0.001,   # 让 val 自己扫阈值，别用 0.25 截断召回
        iou=0.6,
        device=device,
        plots=False,
        verbose=False,
    )
    return model, metrics


def read_dataset_names(data_yaml: Path) -> list[str]:
    """从 data.yaml 读类别名。

    不能用 `metrics.names`：当权重与数据集类别完全不重叠时（比如拿 COCO 权重
    去测 PCB 数据集），ultralytics 会回退成**模型自己的**类别名，
    结果表里就会冒出 airplane / banana 这种跟数据集无关的行。以数据集为准。
    """
    try:
        import yaml

        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        names = cfg.get("names")
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
        if isinstance(names, list):
            return [str(x) for x in names]
    except Exception:  # noqa: BLE001
        pass
    return []


CN_NUM = "一二三四五六七八九十"


def build_report(
    weights: Path,
    data: Path,
    metrics,
    imgsz: int,
    baseline: dict | None,
    data_names: list[str] | None = None,
) -> str:
    arrays = _per_class_arrays(metrics)
    box = getattr(metrics, "box", None)

    map50 = float(getattr(box, "map50", 0.0))
    map5095 = float(getattr(box, "map", 0.0))
    mp = float(getattr(box, "mp", 0.0))
    mr = float(getattr(box, "mr", 0.0))

    # 每节先攒成 (标题, 行列表)，最后统一编号，避免"没有对比数据就跳号"
    sections: list[tuple[str, list[str]]] = []

    body: list[str] = []
    A = body.append
    A("| 项目 | 值 |")
    A("| --- | --- |")
    A(f"| 权重 | `{weights.name}` |")
    A(f"| 测试数据集 | `{data.parent.name}/{data.name}` |")
    A(f"| 输入尺寸 | {imgsz} |")
    A("| 置信度阈值 | 0.001（由 val 自行扫描，避免截断召回） |")
    A("| 训练 | **不做**，权重原样加载 |")
    sections.append(("实验设置", body))

    body = []
    A = body.append
    A("| Precision | Recall | mAP50 | mAP50-95 |")
    A("| --- | --- | --- | --- |")
    A(f"| {mp:.4f} | {mr:.4f} | {map50:.4f} | {map5095:.4f} |")
    sections.append(("总体指标", body))

    if baseline:
        b50 = baseline.get("mAP50")
        b5095 = baseline.get("mAP50-95")
        body = []
        A = body.append
        A("| 数据集 | mAP50 | mAP50-95 | 说明 |")
        A("| --- | --- | --- | --- |")
        if b50 is not None and b5095 is not None:
            A(f"| 同源验证集 | {float(b50):.4f} | {float(b5095):.4f} | 训练时留出的验证集 |")
        else:
            A("| 同源验证集 | ____ | ____ | 训练时留出的验证集 |")
        A(f"| 跨数据集（本表） | {map50:.4f} | {map5095:.4f} | 只测不训 |")
        if b50 is not None and float(b50) > 0:
            drop = float(b50) - map50
            A("")
            A(
                f"mAP50 下降 **{drop:+.4f}**"
                f"（相对降幅 {drop / float(b50) * 100:.1f}%）。"
            )
        sections.append(("与本数据集的对比", body))

    body = []
    A = body.append
    if arrays is None:
        A("> 当前 ultralytics 版本拿不到分类别数组，请手动看 `runs/val/` 下的混淆矩阵。")
    else:
        p, r, ap50, ap = arrays
        names = data_names or [
            str(v) for v in (getattr(metrics, "names", {}) or {}).values()
        ]
        A("| 类别 | 中文 | Precision | Recall | mAP50 | mAP50-95 |")
        A("| --- | --- | --- | --- | --- | --- |")
        for i, raw_name in enumerate(names):
            if i >= len(ap50):
                break
            A(
                f"| {raw_name} | {cn(raw_name)} | {p[i]:.4f} | {r[i]:.4f} | "
                f"{ap50[i]:.4f} | {ap[i]:.4f} |"
            )
        # 数据集有、但权重分不出来的类别，指标一定接近 0，单独点一句
        if len(names) > len(ap50):
            A("")
            A(f"> 注意：数据集有 {len(names)} 类，指标数组只有 {len(ap50)} 个，"
              "说明权重与数据集的类别没有对上（常见于拿 COCO 权重测 PCB 数据）。")
    sections.append(("分类别指标", body))

    body = []
    A = body.append
    A("1. **先说设置**：权重来自哪个实验、测试集是哪个、只测不训。")
    A("2. **报两个数**：同源验证集的 mAP50 与跨数据集的 mAP50，给出降幅。")
    A("3. **解释为什么掉**：常见原因是成像条件不同（光照、分辨率）、标注口径不同")
    A("   （何为一个缺陷、框画多大）、缺陷形态分布不同。")
    A("4. **给结论**：如果降幅大，说明模型对该数据源的采集条件依赖强，")
    A("   落地时需要少量目标域样本做微调；如果降幅小，说明特征学得比较泛化。")
    A("")
    A("> 注意：跨数据集指标**通常明显低于**同源验证集，这是正常现象，")
    A("> 不要为了好看去调阈值或删类别，老师一眼就能看出来。")
    sections.append(("怎么写进论文", body))

    lines: list[str] = []
    lines.append("# 跨数据集泛化验证（只测不训）")
    lines.append("")
    lines.append("> 由 `tools/eval_cross_dataset.py` 自动生成。")
    lines.append("> 目的：考察模型换一个数据来源后精度掉多少，用于论文 4.5 节。")
    lines.append("")
    for idx, (title, rows) in enumerate(sections):
        lines.append(f"## {CN_NUM[idx]}、{title}")
        lines.append("")
        lines.extend(rows)
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    _fix_console()
    ap = argparse.ArgumentParser(description="跨数据集泛化验证（只测不训）")
    ap.add_argument("--weights", required=True, help="训练好的权重 .pt")
    ap.add_argument("--data", required=True, help="目标数据集的 data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default="02_data/reports/03_跨数据集泛化.md")
    ap.add_argument(
        "--baseline-json",
        default=None,
        help="同源实验的汇总 json（kaggle_kernel 产出的 experiment_summary.json），用于算降幅",
    )
    args = ap.parse_args(argv)

    weights = Path(args.weights)
    data = Path(args.data)
    if not weights.is_file():
        print(f"[FATAL] 权重不存在：{weights}")
        print("        先在云端训出 best.pt，拷到 03_training/weights/ 再跑本脚本。")
        return 2
    if not data.is_file():
        print(f"[FATAL] data.yaml 不存在：{data}")
        print("        跨数据集验证需要先把目标数据集转成 YOLO 格式（参考 voc2yolo.py）。")
        return 2

    baseline = None
    if args.baseline_json:
        try:
            payload = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
            first = next(iter(payload.values())) if isinstance(payload, dict) else None
            if isinstance(first, dict):
                baseline = first
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] 读不了 baseline json（{exc}），对比表留空。")

    print("=" * 60)
    print(f"权重      : {weights}")
    print(f"数据集    : {data}")
    print(f"输入尺寸  : {args.imgsz}   设备: {args.device}")
    print("=" * 60)

    _, metrics = eval_one(weights, data, args.imgsz, args.device, args.split)

    report = build_report(
        weights, data, metrics, args.imgsz, baseline, read_dataset_names(data)
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")

    box = getattr(metrics, "box", None)
    print(f"mAP50     : {float(getattr(box, 'map50', 0.0)):.4f}")
    print(f"mAP50-95  : {float(getattr(box, 'map', 0.0)):.4f}")
    print(f"报告      : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
