#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
db.py —— SQLite 数据层

三张表，对应论文里的 E-R 设计：
  image          一张被检测过的图片（路径、尺寸、创建时间）
  detection_run  一次检测动作（模型、设备、阈值、耗时、缺陷数）
  detection      一条检测结果（类别、置信度、坐标）

关系：image 1:N detection_run 1:N detection
所有表都带 created_at（有的带 updated_at），这是数据库设计的标准字段，
论文里写"保留创建人、创建时间、更新时间等标准字段"也靠这个对上。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS image (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    path        TEXT    NOT NULL UNIQUE,
    name        TEXT    NOT NULL,
    width       INTEGER NOT NULL DEFAULT 0,
    height      INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS detection_run (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id      INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    model_name    TEXT    NOT NULL DEFAULT '',
    device        TEXT    NOT NULL DEFAULT '',
    imgsz         INTEGER NOT NULL DEFAULT 640,
    conf_thres    REAL    NOT NULL DEFAULT 0.25,
    elapsed_ms    REAL    NOT NULL DEFAULT 0,
    n_detections  INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS detection (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES detection_run(id) ON DELETE CASCADE,
    cls_id      INTEGER NOT NULL,
    cls_name    TEXT    NOT NULL,
    confidence  REAL    NOT NULL,
    x1          REAL    NOT NULL DEFAULT 0,
    y1          REAL    NOT NULL DEFAULT 0,
    x2          REAL    NOT NULL DEFAULT 0,
    y2          REAL    NOT NULL DEFAULT 0,
    created_at  TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_run_image ON detection_run(image_id);
CREATE INDEX IF NOT EXISTS idx_det_run   ON detection(run_id);
CREATE INDEX IF NOT EXISTS idx_det_class ON detection(cls_name);
"""


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class RunRow:
    run_id: int
    image_name: str
    image_path: str
    model_name: str
    device: str
    imgsz: int
    conf_thres: float
    elapsed_ms: float
    n_detections: int
    created_at: str


class Store:
    """对 sqlite3 的薄封装。用 with 语句保证连接一定关掉。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------
    def _upsert_image(self, c: sqlite3.Connection, path: str, width: int, height: int) -> int:
        row = c.execute("SELECT id FROM image WHERE path = ?", (path,)).fetchone()
        ts = now()
        if row:
            c.execute("UPDATE image SET width=?, height=?, updated_at=? WHERE id=?",
                      (width, height, ts, row["id"]))
            return int(row["id"])
        cur = c.execute(
            "INSERT INTO image(path, name, width, height, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?)",
            (path, Path(path).name, width, height, ts, ts),
        )
        return int(cur.lastrowid)

    def save_result(self, result) -> int:
        """把一次 DetectResult 落库，返回 run_id。"""
        ts = now()
        with self._conn() as c:
            image_id = self._upsert_image(c, result.image_path or "<unknown>",
                                          result.width, result.height)
            cur = c.execute(
                "INSERT INTO detection_run(image_id, model_name, device, imgsz,"
                " conf_thres, elapsed_ms, n_detections, created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (image_id, result.model_name, result.device, result.imgsz,
                 result.conf_thres, result.elapsed_ms, result.count, ts),
            )
            run_id = int(cur.lastrowid)
            c.executemany(
                "INSERT INTO detection(run_id, cls_id, cls_name, confidence,"
                " x1, y1, x2, y2, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                [(run_id, d.cls_id, d.cls_name, d.conf, *d.xyxy, ts)
                 for d in result.detections],
            )
        return run_id

    # ------------------------------------------------------------------
    def recent_runs(self, limit: int = 100) -> list[RunRow]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT r.id AS run_id, i.name AS image_name, i.path AS image_path,"
                " r.model_name, r.device, r.imgsz, r.conf_thres, r.elapsed_ms,"
                " r.n_detections, r.created_at"
                " FROM detection_run r JOIN image i ON i.id = r.image_id"
                " ORDER BY r.id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [RunRow(**dict(r)) for r in rows]

    def counts(self) -> dict[str, int]:
        with self._conn() as c:
            q = lambda sql: int(c.execute(sql).fetchone()[0])  # noqa: E731
            return {
                "images": q("SELECT COUNT(*) FROM image"),
                "runs": q("SELECT COUNT(*) FROM detection_run"),
                "detections": q("SELECT COUNT(*) FROM detection"),
            }

    def class_stats(self) -> list[tuple[str, int, float]]:
        """每类缺陷的数量与平均置信度。"""
        with self._conn() as c:
            rows = c.execute(
                "SELECT cls_name, COUNT(*) AS n, AVG(confidence) AS avg_conf"
                " FROM detection GROUP BY cls_name ORDER BY n DESC"
            ).fetchall()
        return [(r["cls_name"], int(r["n"]), float(r["avg_conf"] or 0)) for r in rows]

    def all_detections(self) -> list[dict]:
        """导出用：把结果摊平成一行一条缺陷。"""
        with self._conn() as c:
            rows = c.execute(
                "SELECT r.id AS run_id, r.created_at, i.path AS image_path,"
                " i.name AS image_name, i.width, i.height, r.model_name, r.device,"
                " r.imgsz, r.conf_thres, r.elapsed_ms, d.cls_id, d.cls_name,"
                " d.confidence, d.x1, d.y1, d.x2, d.y2"
                " FROM detection d"
                " JOIN detection_run r ON r.id = d.run_id"
                " JOIN image i ON i.id = r.image_id"
                " ORDER BY r.id DESC, d.confidence DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_all(self) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM detection")
            c.execute("DELETE FROM detection_run")
            c.execute("DELETE FROM image")
