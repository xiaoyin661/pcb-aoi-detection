#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总 bench_infer.py 的多次运行，取各组中位数，输出 JSON 供论文引用。

输入：06_handover/_verify_20261127/bench_20261127.txt、bench_run1.txt、bench_run2.txt
输出：06_handover/_verify_20261127/bench_median_20261127.json

只解析 imgsz=640 那一行（论文用的是 640）。
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VDIR = ROOT / "06_handover" / "_verify_20261127"
FILES = ["bench_20261127.txt", "bench_run1.txt", "bench_run2.txt"]

ROW = re.compile(r"^\s*640\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
BATCH = re.compile(r"总\s*([\d.]+)\s*s，平均\s*(\d+)\s*ms/张，共\s*(\d+)\s*处缺陷")
SECTION = re.compile(r"^\[(.+?)\]\s+(\d+)x(\d+)")


def read_text(path: Path) -> str:
    """PowerShell 的 `>` 默认写 UTF-16LE，这里按字节判断编码。"""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw.count(b"\x00") > len(raw) // 4:
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("utf-8", errors="replace")


def parse(path: Path) -> dict:
    data: dict[str, dict] = {}
    cur = None
    text = read_text(path)
    (path.with_suffix(".utf8.txt")).write_text(text, encoding="utf-8")
    for line in text.splitlines():
        m = SECTION.match(line.strip())
        if m:
            cur = f"{m.group(2)}x{m.group(3)}"
            data[cur] = {"name": m.group(1)}
            continue
        m = ROW.match(line)
        if m and cur:
            data[cur].update(single_ms=int(m.group(1)), tiled_ms=int(m.group(2)),
                             tiles=int(m.group(3)))
            continue
        m = BATCH.search(line)
        if m:
            data["batch"] = {"total_s": float(m.group(1)), "per_image_ms": int(m.group(2)),
                             "defects": int(m.group(3))}
            continue
        if "[批量]" in line:
            cur = None
    return data


def main() -> None:
    runs = []
    for f in FILES:
        p = VDIR / f
        if not p.is_file():
            print(f"[SKIP] {p.name}")
            continue
        runs.append(parse(p))
    if not runs:
        raise SystemExit("没有可解析的 bench 输出")

    keys = []
    for r in runs:
        for k in r:
            if k not in keys:
                keys.append(k)

    out = {"runs": [f for f in FILES if (VDIR / f).is_file()], "median": {}}
    for k in keys:
        rows = [r[k] for r in runs if k in r]
        if k == "batch":
            out["median"]["batch"] = {
                "total_s": round(statistics.median([x["total_s"] for x in rows]), 2),
                "per_image_ms": int(statistics.median([x["per_image_ms"] for x in rows])),
                "defects": rows[0]["defects"],
                "raw": rows,
            }
            continue
        out["median"][k] = {
            "name": rows[0]["name"],
            "single_ms": int(statistics.median([x["single_ms"] for x in rows])),
            "tiled_ms": int(statistics.median([x["tiled_ms"] for x in rows])),
            "tiles": rows[0]["tiles"],
            "raw": {f: {"single": x["single_ms"], "tiled": x["tiled_ms"]} for f, x in zip(out["runs"], rows)},
        }

    dst = VDIR / "bench_median_20261127.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] {dst.relative_to(ROOT)}")
    for k, v in out["median"].items():
        if k == "batch":
            print(f"  batch   total {v['total_s']} s  {v['per_image_ms']} ms/张  {v['defects']} 处")
        else:
            ratio = v["tiled_ms"] / v["single_ms"]
            print(f"  {k:>12} 整图 {v['single_ms']:>4} ms  切片 {v['tiled_ms']:>5} ms  "
                  f"{v['tiles']:>2} 块  {ratio:.1f}×")


if __name__ == "__main__":
    main()