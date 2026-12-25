"""今天复习哪些题？

每道题有两个数字：要花几分钟，复习它值多少分。在不超过今天时间的前提下，让总分最大。
这就是经典的 0/1 背包问题，用动态规划可以算出真正的最优解，不是“大概不错”。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .memory import DEFAULT, after_failure, after_success, recall


def gain(s, d, days, horizon: float, w=DEFAULT) -> np.ndarray:
    """今天复习一道题值多少分：horizon 天以后，还记得的可能性能提高多少。

    今天复习的结果现在还不知道，所以两种情况按可能性平均：
        想起来了（可能性 r）→ S 变大
        忘了（可能性 1 - r）→ 当场重新学会，S 从一个小的数字开始
    """
    r = recall(days, s, w)
    good = recall(horizon, after_success(s, d, r, w), w)
    bad = recall(horizon, after_failure(s, d, r, w), w)
    return r * good + (1 - r) * bad - recall(np.asarray(days) + horizon, s, w)


def knapsack(value: np.ndarray, minutes: np.ndarray, budget: int) -> list[int]:
    """返回选中的编号（从小到大）。保证：总时间不超过 budget，每道题最多选一次，总分最大。"""
    value, minutes = np.asarray(value, dtype=float), np.asarray(minutes, dtype=int)
    if (minutes <= 0).any():
        raise ValueError("每道题的时间都要大于 0")
    budget = int(budget)
    # 分数不大于 0 的，或者一道题就超时的，不用考虑
    items = [i for i in range(len(value)) if value[i] > 0 and minutes[i] <= budget]
    if not items:
        return []
    best = np.zeros(budget + 1)                     # best[t]：t 分钟里最多能得几分
    taken = np.zeros((len(items), budget + 1), dtype=bool)
    for k, i in enumerate(items):
        m = minutes[i]
        better = best[: budget + 1 - m] + value[i]  # 选这道题
        now = best[m:]
        taken[k, m:] = better > now + 1e-12
        best[m:] = np.where(taken[k, m:], better, now)
    # 从最后一道题往回看，找出选了哪些
    chosen, t = [], budget
    for k in range(len(items) - 1, -1, -1):
        if taken[k, t]:
            chosen.append(items[k])
            t -= minutes[items[k]]
    return sorted(chosen)


@dataclass
class Item:
    """一道题现在的情况。"""

    id: int
    name: str
    minutes: int            # 复习一次要几分钟
    s: float
    d: float
    last_day: int           # 上次复习是第几天（日期的序号）


@dataclass
class Pick:
    item: Item
    recall: float           # 现在还记得的可能性
    gain: float             # 复习它值多少分


MAX_RECALL = 0.95           # 还记得很牢的不用复习，太早复习没有用
HORIZON = 15                # 没有考试日期时，看 15 天以后。用 40 个模拟学生试过 7 到 120 天，差别都不大


def plan(items: list[Item], today: int, budget: int, w=DEFAULT, exam_day: int | None = None) -> list[Pick]:
    """今天的复习计划。exam_day 是面试或考试那天：离得越近，越照顾那天能不能想起来。"""
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("同一道题出现了两次")
    ready = [i for i in items if today - i.last_day >= 1]
    if not ready or budget <= 0:
        return []
    s, d = np.array([i.s for i in ready]), np.array([i.d for i in ready])
    days = np.array([today - i.last_day for i in ready])
    horizon = HORIZON if exam_day is None or exam_day <= today else max(exam_day - today, 1)
    r, value = recall(days, s, w), gain(s, d, days, horizon, w)
    value = np.where(r < MAX_RECALL, value, 0)
    chosen = knapsack(value, np.array([i.minutes for i in ready]), budget)
    picks = [Pick(ready[i], float(r[i]), float(value[i])) for i in chosen]
    return sorted(picks, key=lambda p: (p.recall, p.item.id))       # 快忘的先做，万一没做完，剩下的也不要紧

