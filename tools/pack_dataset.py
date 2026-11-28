# -*- coding: utf-8 -*-
"""把处理好的 YOLO 数据集打包成可上传 Kaggle / AutoDL 的压缩包。

为什么要专门写一个脚本：
1. `data.yaml` 里的 `path:` 写的是本机绝对路径（`D:/graduation_design/...`），
   原样上传到云端一定找不到图。这里把它替换成占位符 `__DATASET_ROOT__`，
   由云端脚本填入真实的只读挂载路径。
2. 打包前要清点数量，避免漏了某个 split 就上传，白等半小时才发现。
3. 顺手写一份 `README_kaggle.md` 塞进包里，云端解包的人（包括三个月后的自己）
   能立刻知道怎么用。

用法：
    python tools\\pack_dataset.py                     # 打包到 02_data/dist/
    python tools\\pack_dataset.py --dry-run           # 只清点不打包
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "02_data" / "processed" / "pku_yolo"
DEFAULT_OUT = ROOT / "02_data" / "dist"

PLACEHOLDER = "__DATASET_ROOT__"

README = """# PKU-Market-PCB（YOLO 格式）云端使用说明

本包由 `tools/pack_dataset.py` 生成，可直接作为 Kaggle Dataset 或 AutoDL 数据集上传。

## 内容

```
data.yaml          # 类别与划分；path 字段是占位符 __DATASET_ROOT__
images/train/      # 训练图像
images/val/        # 验证图像
labels/train/      # 与图像同名的 YOLO 标注
labels/val/
classes.txt        # 六类英文名，顺序与 data.yaml 的 names 一致
```

## 关键一步：改 data.yaml 的 path

包内 `data.yaml` 的 `path` 是 `__DATASET_ROOT__` 占位符，**原样用于训练会报
`Dataset ... not found`**。云端平台的数据目录通常是**只读**的，所以要另存一份：

Kaggle：
```python
from pathlib import Path
import re

root = "/kaggle/input/<你的dataset-slug>"      # 改成实际的挂载路径
dst = Path("/kaggle/working/data.yaml")
t = Path(root, "data.yaml").read_text(encoding="utf-8")
dst.write_text(t.replace("__DATASET_ROOT__", root), encoding="utf-8")
print(dst.read_text(encoding="utf-8"))
```

AutoDL / 其他：把 `root` 换成解压目录的绝对路径即可（可以就地修改，非只读）。

## 训练

```python
from ultralytics import YOLO
m = YOLO("yolo11n.pt")
m.train(data="/kaggle/working/data.yaml", epochs=60, imgsz=640, batch=16,
         patience=15, seed=42, deterministic=True, device=0,
         project="/kaggle/working/logs", name="baseline", save_period=10)
```

四组实验见项目里的 `03_training/configs/`，云端可以直接用 `03_training/kaggle_kernel.py` 一次跑完。

## 数量核对

`02_data/reports/02_数据集版本卡.md` 里有完整口径：
10668 张图像、21664 个标注框、691 个独立缺陷场景，train 9036 / val 1632。
"""


def count_dir(p: Path, suffix: str) -> int:
    if not p.is_dir():
        return 0
    return sum(1 for _ in p.rglob(f"*{suffix}"))


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def collect(src: Path) -> dict:
    """清点数据集，返回统计；顺便把不一致的地方挑出来。"""
    yaml_path = src / "data.yaml"
    if not yaml_path.exists():
        raise SystemExit(f"[FATAL] 找不到 {yaml_path}，请先跑 tools/run_data_pipeline.py")

    stat = {
        "yaml": yaml_path,
        "train_img": count_dir(src / "images" / "train", ".jpg"),
        "val_img": count_dir(src / "images" / "val", ".jpg"),
        "train_lbl": count_dir(src / "labels" / "train", ".txt"),
        "val_lbl": count_dir(src / "labels" / "val", ".txt"),
        "all_files": sum(1 for p in src.rglob("*") if p.is_file()),
        "bytes": sum(p.stat().st_size for p in src.rglob("*") if p.is_file()),
    }
    stat["ok"] = (
        stat["train_img"] == stat["train_lbl"]
        and stat["val_img"] == stat["val_lbl"]
        and stat["train_img"] > 0
        and stat["val_img"] > 0
    )
    return stat


def parse_classes(yaml_path: Path) -> list[str]:
    """从 data.yaml 里取六类名字（支持 `0: name` 映射与 `- name` 列表两种写法）。"""
    names: list[str] = []
    in_block = False
    for raw in yaml_path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip().startswith("#"):
            continue
        if line.startswith("names:"):
            rest = line.split("names:", 1)[1].strip()
            if rest.startswith("["):
                names = [x.strip().strip("'\"") for x in rest.strip("[]").split(",") if x.strip()]
                break
            in_block = True
            continue
        if in_block:
            if not line.startswith((" ", "\t")):
                break
            body = line.strip()
            if ":" in body:
                names.append(body.split(":", 1)[1].strip().strip("'\""))
            elif body.startswith("- "):
                names.append(body[2:].strip().strip("'\""))
    return names


def rewrite_yaml(src_yaml: Path, dst: Path) -> str:
    """把 path 换成占位符，其余原样保留；返回改写后的文本。"""
    text = src_yaml.read_text(encoding="utf-8")
    out = []
    replaced = False
    for line in text.splitlines():
        if line.startswith("path:"):
            out.append(f"path: {PLACEHOLDER}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f"path: {PLACEHOLDER}")
    result = "\n".join(out) + "\n"
    dst.write_text(result, encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="打包 YOLO 数据集供云端训练")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--name", default="pku_yolo_kaggle")
    ap.add_argument("--dry-run", action="store_true", help="只清点，不打包")
    args = ap.parse_args(argv)

    src: Path = args.src.resolve()
    if not src.is_dir():
        print(f"[FATAL] 数据集目录不存在：{src}")
        return 2

    print("=" * 66)
    print("数据集打包")
    print("=" * 66)
    print(f"源目录 : {src}")

    stat = collect(src)
    print(f"训练集 : {stat['train_img']} 图 / {stat['train_lbl']} 标注")
    print(f"验证集 : {stat['val_img']} 图 / {stat['val_lbl']} 标注")
    print(f"总文件 : {stat['all_files']} 个，{human(stat['bytes'])}")

    if not stat["ok"]:
        print("\n[FATAL] 图像与标注数量不一致，先修数据再打包。")
        print("        （有图无标注或反之，训练时会被 ultralytics 静默忽略）")
        return 1

    classes = parse_classes(stat["yaml"])
    print(f"类别   : {len(classes)} 类 -> {', '.join(classes) if classes else '(未解析到)'}")
    if not classes:
        print("[WARN] 没能从 data.yaml 解析出 names，classes.txt 将为空。")

    if args.dry_run:
        print("\n[dry-run] 清点通过，未打包。去掉 --dry-run 即生成压缩包。")
        return 0

    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stage = out_dir / "_stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    # 1) 改写 data.yaml 到暂存区（不动源文件，避免本地训练受影响）
    rewrite_yaml(stat["yaml"], stage / "data.yaml")
    (stage / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    (stage / "README_kaggle.md").write_text(README, encoding="utf-8")

    # 2) 复制图像与标注到暂存区
    total_files = 0
    for sub in ("images", "labels"):
        s = src / sub
        if not s.is_dir():
            continue
        d = stage / sub
        print(f"复制 {sub}/ ...", flush=True)
        # 跳过 ultralytics 生成的 *.cache：里面记的是本机绝对路径，
        # 传到云端后哈希对不上，虽然通常会自动重建，但没必要带着跑。
        shutil.copytree(s, d, ignore=shutil.ignore_patterns("*.cache"))
        total_files += sum(1 for p in d.rglob("*") if p.is_file())

    # 3) 打包
    zip_path = out_dir / f"{args.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    print(f"压缩到 {zip_path.name} ...", flush=True)
    t0 = time.time()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(stage).as_posix())
    dt = time.time() - t0

    size = zip_path.stat().st_size
    shutil.rmtree(stage, ignore_errors=True)

    print("-" * 66)
    print(f"完成   : {zip_path}")
    print(f"大小   : {human(size)}（{total_files + 3} 个文件，耗时 {dt:.1f} 秒）")
    print()
    print("下一步：")
    print(f"  1) Kaggle: Datasets -> New Dataset -> 上传 {zip_path.name}")
    print("  2) 记下挂载路径 /kaggle/input/<slug>，改 data.yaml 的 path（见包内 README_kaggle.md）")
    print("  3) 或直接用 03_training/kaggle_kernel.py 一次跑完四组实验")
    return 0


if __name__ == "__main__":
    sys.exit(main())
