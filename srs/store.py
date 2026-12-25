"""把题目和复习记录存在 SQLite 里。

只存“哪天复习了哪道题、评了几分”，不存 S 和 D。需要时从记录里重新算一遍：
这样换了参数（个性化以后），所有题的记忆状态会一起更新，不会新旧混在一起。
"""

from __future__ import annotations

import csv
import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np

from .memory import DEFAULT, first_review, recall, review
from .personal import Logs, Prior, losses, personalize, predict
from .scheduler import Item, Pick, plan

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS items (
    id       INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE,
    topic    TEXT NOT NULL DEFAULT '',
    url      TEXT NOT NULL DEFAULT '',
    minutes  INTEGER NOT NULL CHECK (minutes BETWEEN 1 AND 600)
);
CREATE TABLE IF NOT EXISTS reviews (
    id       INTEGER PRIMARY KEY,
    item_id  INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    day      TEXT NOT NULL CHECK (day GLOB '????-??-??'),
    rating   INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 4),
    took     INTEGER CHECK (took IS NULL OR took BETWEEN 1 AND 600)     -- 实际用了几分钟
);
CREATE INDEX IF NOT EXISTS idx_reviews_item ON reviews(item_id, day);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
LEVEL_MINUTES = {"简单": 10, "easy": 10, "中等": 20, "medium": 20, "困难": 30, "hard": 30}
ENOUGH = 50         # 至少要这么多次复习，才学习个人参数


class Store:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------ 题目和记录

    def add(self, name: str, minutes: int = 20, topic: str = "", url: str = "") -> int:
        name = " ".join(name.split())
        if not name:
            raise ValueError("题名不能是空的")
        if not 1 <= int(minutes) <= 600:
            raise ValueError("分钟数要在 1 到 600 之间")
        with self.db:
            try:
                return self.db.execute("INSERT INTO items (name, topic, url, minutes) VALUES (?, ?, ?, ?)",
                                       (name, topic.strip(), url.strip(), int(minutes))).lastrowid
            except sqlite3.IntegrityError as error:
                raise ValueError(f"已经有这道题了：{name}") from error

    def import_table(self, path: Path) -> dict:
        """导入题单 CSV。认得的列：题名、难度、分钟、类型、链接（英文列名也可以）。"""
        names = {"name": {"题名", "题目", "name", "title"}, "level": {"难度", "difficulty", "level"}, "minutes": {"分钟", "minutes"},
                 "topic": {"类型", "标签", "topic", "tag"}, "url": {"链接", "url", "link"}}
        added = skipped = 0
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            column = {k: next((c for c in reader.fieldnames or [] if c.strip().lower() in v), None) for k, v in names.items()}
            if not column["name"]:
                raise ValueError(f"找不到题名这一列。现在的列名是：{reader.fieldnames}")
            for row in reader:
                r = {k: (row.get(c) or "").strip() if c else "" for k, c in column.items()}
                minutes = int(r["minutes"]) if r["minutes"].isdigit() else LEVEL_MINUTES.get(r["level"].lower(), 20)
                try:
                    self.add(r["name"], minutes, r["topic"], r["url"])
                    added += 1
                except ValueError:
                    skipped += 1
        return {"新增": added, "跳过": skipped}

    def record(self, item_id: int, rating: int, day: date | None = None, took: int | None = None) -> int:
        """记下一次复习。1 忘了，2 很吃力，3 会，4 很轻松。"""
        day = day or date.today()
        if rating not in (1, 2, 3, 4):
            raise ValueError("评分只能是 1（忘了）、2（很吃力）、3（会）、4（很轻松）")
        if self.db.execute("SELECT 1 FROM items WHERE id = ?", (item_id,)).fetchone() is None:
            raise ValueError(f"没有这道题：{item_id}")
        last = self.db.execute("SELECT MAX(day) FROM reviews WHERE item_id = ?", (item_id,)).fetchone()[0]
        if last and last > day.isoformat():
            raise ValueError(f"这道题在 {last} 已经复习过，不能再记更早的日期")
        with self.db:
            return self.db.execute("INSERT INTO reviews (item_id, day, rating, took) VALUES (?, ?, ?, ?)",
                                   (item_id, day.isoformat(), rating, took)).lastrowid

    def undo(self) -> str:
        """删掉最后一条记录（按错了的时候用）。"""
        r = self.db.execute("SELECT r.id, i.name FROM reviews r JOIN items i ON i.id = r.item_id ORDER BY r.id DESC LIMIT 1").fetchone()
        if r is None:
            raise ValueError("还没有复习记录")
        with self.db:
            self.db.execute("DELETE FROM reviews WHERE id = ?", (r["id"],))
        return r["name"]

    # ------------------------------------------------------------ 记忆状态

    @property
    def params(self) -> np.ndarray:
        r = self.db.execute("SELECT value FROM settings WHERE key = 'params'").fetchone()
        return np.array(json.loads(r["value"])) if r else DEFAULT

    def set_params(self, w: np.ndarray) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO settings VALUES ('params', ?)", (json.dumps([round(float(x), 6) for x in w]),))

    def items(self) -> tuple[list[Item], list[dict]]:
        """返回（做过的题和它们的记忆状态，还没做过的题）。"""
        w = self.params
        history: dict[int, list] = {}
        for r in self.db.execute("SELECT item_id, day, rating, took FROM reviews ORDER BY day, id"):
            history.setdefault(r["item_id"], []).append(r)
        done, new = [], []
        for i in self.db.execute("SELECT * FROM items ORDER BY id"):
            rows = history.get(i["id"])
            if not rows:
                new.append(dict(i))
                continue
            s, d = first_review(rows[0]["rating"], w)
            days = [date.fromisoformat(r["day"]).toordinal() for r in rows]
            for k in range(1, len(rows)):
                s, d = review(s, d, days[k] - days[k - 1], rows[k]["rating"], w)
            took = [r["took"] for r in rows if r["took"]]
            minutes = max(1, round((i["minutes"] + sum(took)) / (1 + len(took))))        # 用得越多，越接近你真实的用时
            done.append(Item(i["id"], i["name"], minutes, float(s), float(d), days[-1]))
        return done, new

    def plan(self, budget: int, today: date | None = None, exam: date | None = None) -> list[Pick]:
        today = today or date.today()
        done, _ = self.items()
        return plan(done, today.toordinal(), int(budget), self.params, exam.toordinal() if exam else None)

    def stats(self, today: date | None = None) -> dict:
        today = today or date.today()
        done, new = self.items()
        now = [float(recall(today.toordinal() - i.last_day, i.s, self.params)) for i in done]
        later = [float(recall(today.toordinal() + 30 - i.last_day, i.s, self.params)) for i in done]
        return {
            "做过的题": len(done), "没做过的题": len(new), "复习次数": self.db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0],
            "现在平均记得": round(float(np.mean(now)), 3) if now else None,
            "什么都不做，30 天后平均记得": round(float(np.mean(later)), 3) if later else None,
            "个性化": bool(self.db.execute("SELECT 1 FROM settings WHERE key = 'params'").fetchone()),
        }

    def learn(self, prior: Prior | None = None) -> dict:
        """用自己的记录学出个人参数。先拿最后 20% 的记录考一次，不比默认的好就不用。"""
        rows = self.db.execute("SELECT item_id, day, rating FROM reviews ORDER BY day, id").fetchall()
        if len(rows) < ENOUGH:
            raise ValueError(f"现在有 {len(rows)} 次复习记录，至少要 {ENOUGH} 次才能学习")
        logs = Logs.build([r["item_id"] for r in rows], [date.fromisoformat(r["day"]).toordinal() for r in rows], [r["rating"] for r in rows])
        prior, cut = prior or Prior.load(), int(len(rows) * 0.8)
        test = (logs.order >= cut) & (logs.days >= 1)
        if test.sum() == 0:
            raise ValueError("最近的复习都在同一天，没有办法检查")

        def score(w) -> float:
            return float(losses(predict(logs, w)[test], logs.rating[test]).mean())

        before, after = score(self.params), score(personalize(logs, prior, cut))
        better = after < before
        if better:
            self.set_params(personalize(logs, prior))
        return {"现在的参数，预测错得多少": round(before, 4), "个人参数，预测错得多少": round(after, 4), "已经换成个人参数": better}
