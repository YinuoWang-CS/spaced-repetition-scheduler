"""读公开数据。先运行 python scripts/get_data.py 下载。"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .personal import Logs

FOLDER = Path(__file__).resolve().parent.parent / "data" / "external"
PRIOR_USERS = 8000          # 前 8,000 人用来做先验，后面 1,999 人只用来考试


def load_users() -> tuple[np.ndarray, np.ndarray]:
    """约 1 万个真实 Anki 用户的参数 → （做先验的，考试用的）。先打乱顺序，再切开。"""
    w = []
    with open(FOLDER / "FSRS-6-recency.jsonl", encoding="utf-8") as f:
        for line in f:
            w.append(json.loads(line)["parameters"]["0"])
    w = np.array(w)[np.random.default_rng(42).permutation(len(w))]
    return w[:PRIOR_USERS], w[PRIOR_USERS:]


def load_review_log() -> Logs:
    """一位真实用户半年的复习记录：1,205 张卡片，12,580 次复习。

    Anki 的一天从凌晨 4 点开始，所以先减 4 个小时，再取日期。
    """
    rows = []
    path = next(FOLDER.glob("review_logs_*.csv"))
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = datetime.fromisoformat(r["review_time"])
            rows.append((t, int(r["card_id"]), int(r["review_rating"])))
    rows.sort()
    day = [(t - timedelta(hours=4)).date().toordinal() for t, _, _ in rows]
    return Logs.build([c for _, c, _ in rows], day, [g for _, _, g in rows])
