#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
selftest_system.py —— 系统层自测（不打开界面）

覆盖：SQLite 三张表的写入/统计/查询、CSV 与 JSON 导出、统计文字生成。
推理本身在 main.py --detect 里已单独验证过，这里不重复跑模型，省时间。
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "04_system" / "src"
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core.detector import DetectResult, Detection  # noqa: E402
from data.db import Store  # noqa: E402
from utils import exporter  # noqa: E402

WORK = ROOT / "tools" / "_tmp" / "system_selftest"
failures: list[str] = []
checks = 0


def _utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def check(cond: bool, msg: str) -> None:
    global checks
    checks += 1
    if not cond:
        failures.append(msg)


def make_result(path: str, dets: list[tuple[str, int, float]]) -> DetectResult:
    return DetectResult(
        image_path=path, width=1000, height=800,
        detections=[Detection(cid, name, conf, (10.0 * i, 20.0 * i, 60.0 * i, 70.0 * i))
                    for i, (name, cid, conf) in enumerate(dets)],
        elapsed_ms=123.4, model_name="baseline.pt", device="cpu", imgsz=640, conf_thres=0.25,
    )


def main() -> int:
    _utf8()
    print("=" * 60)
    print("系统层自测：数据库 + 导出")
    print("=" * 60)

    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    db_path = WORK / "records.db"

    store = Store(db_path)
    check(db_path.is_file(), "数据库文件没建出来")

    r1 = make_result("D:/x/imgA.jpg", [("open_circuit", 2, 0.92), ("short", 3, 0.81)])
    r2 = make_result("D:/x/imgA.jpg", [("spur", 4, 0.70)])
    r3 = make_result("D:/x/imgB.jpg", [("mouse_bite", 1, 0.88)])
    store.save_result(r1)
    store.save_result(r2)
    store.save_result(r3)

    cnt = store.counts()
    check(cnt["images"] == 2, f"images 应为 2，实际 {cnt['images']}")
    check(cnt["runs"] == 3, f"runs 应为 3，实际 {cnt['runs']}")
    check(cnt["detections"] == 4, f"detections 应为 4，实际 {cnt['detections']}")

    stats = dict((n, (c, a)) for n, c, a in store.class_stats())
    check(stats.get("open_circuit", (0,))[0] == 1, "open_circuit 计数不对")
    check(abs(stats.get("spur", (0, 0.0))[1] - 0.70) < 1e-6, "spur 平均置信度不对")

    runs = store.recent_runs()
    check(len(runs) == 3, f"recent_runs 应为 3，实际 {len(runs)}")
    check(runs[0].image_name == "imgB.jpg", f"最近一条应是 imgB.jpg，实际 {runs[0].image_name}")

    rows = store.all_detections()
    check(len(rows) == 4, f"all_detections 应为 4，实际 {len(rows)}")
    check({"image_path", "cls_name", "confidence", "x1", "created_at"} <= set(rows[0]),
          "导出字段不全")

    # CSV
    csv_path = exporter.to_csv(rows, WORK / "out.csv")
    raw = csv_path.read_bytes()
    check(raw.startswith(b"\xef\xbb\xbf"), "CSV 没有 UTF-8 BOM，Excel 打开会乱码")
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.reader(f))
    check(len(table) == 5, f"CSV 应为 1 表头 + 4 行，实际 {len(table)}")
    check("缺陷类别" in table[0], "CSV 表头没写中文列名")

    # JSON
    json_path = exporter.to_json(rows, WORK / "out.json", meta={"n_images": 2})
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    check(payload["meta"]["n_detections"] == 4, "JSON meta.n_detections 不对")
    check(payload["meta"]["n_images"] == 2, "JSON meta 透传失败")
    check(len(payload["detections"]) == 4, "JSON detections 行数不对")
    check(payload["meta"]["format_version"] == "1.0", "JSON 缺少 format_version")

    # 统计文字
    text = exporter.summary_text(rows, {"open_circuit": "开路"})
    check("累计检测 2 张图片" in text, f"统计文字不对：{text[:60]}")
    check("开路" in text, "统计文字没有映射中文类别名")

    # 清空
    store.clear_all()
    check(store.counts()["detections"] == 0, "clear_all 没清干净")

    print("-" * 60)
    if failures:
        print(f"❌ {len(failures)}/{checks} 项失败\n")
        for f in failures:
            print("  -", f)
        return 1
    print(f"✅ 全部 {checks} 项校验通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
