"""把我的方法拆开看：提高是从哪里来的？

我的方法比“最快忘的先做”多了两件事：① 算收益（现在复习，以后能多记得多少）；② 算时间（每道题要几分钟）。
这里一次只留一件，看各自有多大用处。学生的参数来自做先验的那些用户，不用考试的学生。

运行：python benchmarks/ablation.py （大约 1 分钟）
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from srs.data import load_users  # noqa: E402
from srs.memory import recall  # noqa: E402
from srs.scheduler import HORIZON, MAX_RECALL, gain, knapsack  # noqa: E402
from srs.simulate import Belief, ByDueDate, Fixed, Planner, World, fill, run  # noqa: E402

STUDENTS = 200


class Part(Belief):
    def look(self, day):
        """返回（还记得的可能性，可以复习哪些题，每道题的收益）。"""
        days = day - self.last
        r = recall(days, self.s, self.w)
        ready = self.known & (days >= 1) & (r < MAX_RECALL)
        return r, ready, np.where(ready, gain(self.s, self.d, days, HORIZON, self.w), 0)


class GainOnly(Part):
    """只算收益：收益最大的先做，不管要花几分钟。"""

    def choose(self, day, budget):
        _, ready, g = self.look(day)
        return fill(np.argsort(-g, kind="stable"), ready, self.minutes, budget)


class TimeOnly(Part):
    """只算时间：忘得最多的最有价值，用背包来选。"""

    def choose(self, day, budget):
        r, ready, _ = self.look(day)
        return knapsack(np.where(ready, 1 - r, 0), self.minutes, budget)


class Greedy(Part):
    """两件都算，但是不用背包：每分钟收益最大的先做。"""

    def choose(self, day, budget):
        _, ready, g = self.look(day)
        return fill(np.argsort(-g / self.minutes, kind="stable"), ready, self.minutes, budget)


METHODS = {
    "写死的间隔": Fixed, "最快忘的先做（两件都没有）": ByDueDate, "只算时间": TimeOnly, "只算收益": GainOnly,
    "收益和时间，贪心": Greedy, "收益和时间，背包（我的方法）": Planner,
}


def one(job) -> list[float]:
    i, params = job
    world = World.make(params, seed=9000 + i)
    return [float(run(world, make(world))["memory"][-1]) for make in METHODS.values()]


def main() -> None:
    students = load_users()[0][100 : 100 + STUDENTS]
    with Pool(2) as pool:
        x = np.array(pool.map(one, list(enumerate(students)), chunksize=10))
    out = {}
    for k, name in enumerate(METHODS):
        more = x[:, k] - x[:, 0]
        half = 1.96 * more.std(ddof=1) / np.sqrt(len(more))
        out[name] = {"第 180 天平均记得": round(float(x[:, k].mean()), 4), "比写死的间隔多": round(float(more.mean()), 4),
                     "95% 范围": [round(float(more.mean() - half), 4), round(float(more.mean() + half), 4)]}
    out = {"学生": STUDENTS, "结果": out}
    (ROOT / "results" / "ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
