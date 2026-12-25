"""模拟学生：同样的题、同样的时间，不同的排期方法，谁最后记得多？

学生的真实记忆由一组参数决定，来自一个真实的 Anki 用户（不在先验里）。
排期方法看不到这组参数，只能看到学生每次复习的结果，和真实使用时一样。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .memory import DEFAULT, first_review, recall, review
from .personal import Logs, Prior, personalize
from .scheduler import HORIZON, MAX_RECALL, gain, knapsack

FIRST = [0.24, 0.10, 0.49, 0.17]        # 第一次做：忘了/不会、很吃力、会、很轻松。大致按 Anki 用户的平均比例
LATER = [0.20, 0.65, 0.15]              # 以后想起来时：很吃力、会、很轻松


@dataclass
class World:
    """一个学生要面对的事：哪天学哪道题、每道题多久、每天有多少时间。每种方法面对的都一样。"""

    params: np.ndarray
    minutes: np.ndarray         # 每道题复习一次要几分钟
    learn_day: np.ndarray       # 每道题是第几天第一次做
    first_rating: np.ndarray
    budget: np.ndarray          # 每天有几分钟复习
    luck: np.ndarray            # 随机数，[天, 题]。每种方法用同一组，比较更公平

    @classmethod
    def make(cls, params, seed: int, items: int = 120, days: int = 180) -> "World":
        rng = np.random.default_rng(seed)
        budget = rng.choice([0, 20, 40, 60], size=days, p=[0.25, 0.25, 0.3, 0.2])
        return cls(np.asarray(params), rng.choice([10, 20, 30], size=items, p=[0.3, 0.5, 0.2]), np.arange(items) // 2,
                   rng.choice([1, 2, 3, 4], size=items, p=FIRST), budget, rng.random((days, items, 2)))


# ---------------------------------------------------------------- 各种方法
# 每种方法都有两个动作：learned / reviewed 记下结果；choose 决定今天复习哪些


class Fixed:
    """写死的间隔：第 3、7、16、35、90 天。忘了就从头开始。过期最久的先做，直到时间用完。"""

    steps = (3, 7, 16, 35, 90)

    def __init__(self, world: World):
        n = len(world.minutes)
        self.minutes, self.step, self.due = world.minutes, np.zeros(n, dtype=int), np.full(n, 10**6)

    def learned(self, i, day, rating):
        self.due[i] = day + self.steps[0]

    def reviewed(self, i, day, rating):
        self.step[i] = 0 if rating == 1 else min(self.step[i] + 1, len(self.steps) - 1)
        self.due[i] = day + self.steps[self.step[i]]

    def choose(self, day, budget):
        return fill(np.argsort(self.due, kind="stable"), self.due <= day, self.minutes, budget)


class Leitner(Fixed):
    """莱特纳盒子：每想起来一次，间隔翻倍。"""

    steps = (1, 2, 4, 8, 16, 32, 64, 128)


class SM2(Fixed):
    """SM-2：1987 年的经典算法，Anki 以前一直用它。每道题有自己的“容易程度”。"""

    def __init__(self, world):
        super().__init__(world)
        n = len(world.minutes)
        self.ease, self.gap, self.count = np.full(n, 2.5), np.zeros(n), np.zeros(n, dtype=int)

    def learned(self, i, day, rating):
        self.reviewed(i, day, rating)

    def reviewed(self, i, day, rating):
        q = rating + 1                                                          # 换成 SM-2 的 2 到 5 分
        self.ease[i] = max(1.3, self.ease[i] + 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
        if rating == 1:
            self.count[i], self.gap[i] = 0, 1
        else:
            self.count[i] += 1
            self.gap[i] = 1 if self.count[i] == 1 else 6 if self.count[i] == 2 else self.gap[i] * self.ease[i]
        self.due[i] = day + max(1, round(self.gap[i]))


class Belief:
    """用记忆模型的方法，都要自己估计每道题的 S 和 D。"""

    def __init__(self, world: World, w=DEFAULT):
        n = len(world.minutes)
        self.minutes, self.w = world.minutes, np.asarray(w)
        self.s, self.d, self.last, self.known = np.ones(n), np.full(n, 5.0), np.zeros(n, dtype=int), np.zeros(n, dtype=bool)
        self.log: list[tuple[int, int, int]] = []

    def learned(self, i, day, rating):
        self.s[i], self.d[i] = first_review(rating, self.w)
        self.last[i], self.known[i] = day, True
        self.log.append((i, day, rating))

    def reviewed(self, i, day, rating):
        self.s[i], self.d[i] = review(self.s[i], self.d[i], day - self.last[i], rating, self.w)
        self.last[i] = day
        self.log.append((i, day, rating))


class ByDueDate(Belief):
    """有记忆模型，但是没有规划：可能性降到 90% 就算到期，最快忘的先做，直到时间用完。"""

    def choose(self, day, budget):
        r = recall(day - self.last, self.s, self.w)
        return fill(np.argsort(r, kind="stable"), self.known & (r < 0.9) & (day > self.last), self.minutes, budget)


class Planner(Belief):
    """我的方法：每道题算一个分数，再用背包算法选出总分最高的组合。"""

    horizon = HORIZON

    def choose(self, day, budget):
        days = day - self.last
        r = recall(days, self.s, self.w)
        value = np.where(self.known & (days >= 1) & (r < MAX_RECALL), gain(self.s, self.d, days, self.horizon, self.w), 0)
        return knapsack(value, self.minutes, budget)


class PersonalPlanner(Planner):
    """我的方法 + 个性化：每 30 天用这个学生自己的记录，重新学一次参数。"""

    every = 30

    def __init__(self, world, prior: Prior):
        super().__init__(world, prior.params(np.zeros(21)))
        self.prior = prior

    def choose(self, day, budget):
        if day and day % self.every == 0:
            self.learn()
        return super().choose(day, budget)

    def learn(self):
        item, when, rating = (np.array(c) for c in zip(*self.log))
        self.w = personalize(Logs.build(item, when, rating), self.prior)
        for i in np.unique(item):                       # 参数变了，每道题的 S 和 D 也要从头再算一遍
            k = np.where(item == i)[0]
            s, d = first_review(rating[k[0]], self.w)
            for a, b in zip(k, k[1:]):
                s, d = review(s, d, when[b] - when[a], rating[b], self.w)
            self.s[i], self.d[i] = s, d


def fill(order, allowed, minutes, budget) -> list[int]:
    """按顺序往里放，放得下就放。"""
    out, left = [], budget
    for i in order:
        if allowed[i] and minutes[i] <= left:
            out.append(int(i))
            left -= minutes[i]
    return out


# ---------------------------------------------------------------- 跑一遍


def run(world: World, method) -> dict:
    """返回每天的平均记忆（学过的题里，真实的平均可能性）和用掉的时间。"""
    w, n = world.params, len(world.minutes)
    s, d, last, known = np.ones(n), np.full(n, 5.0), np.zeros(n, dtype=int), np.zeros(n, dtype=bool)
    memory, used = np.full(len(world.budget), np.nan), 0
    for day, budget in enumerate(world.budget):
        chosen = method.choose(day, int(budget)) if budget else []
        spent = int(world.minutes[chosen].sum()) if len(chosen) else 0
        if spent > budget or len(set(chosen)) != len(chosen) or not known[chosen].all():
            raise AssertionError("这个方法超时了，或者选了重复的、没学过的题")
        used += spent
        for i in chosen:
            r = recall(day - last[i], s[i], w)
            rating = 1 if world.luck[day, i, 0] >= r else 2 + int(np.searchsorted(np.cumsum(LATER), world.luck[day, i, 1]))
            rating = min(rating, 4)
            s[i], d[i] = review(s[i], d[i], day - last[i], rating, w)
            last[i] = day
            method.reviewed(i, day, rating)
        for i in np.where(world.learn_day == day)[0]:
            s[i], d[i] = first_review(world.first_rating[i], w)
            last[i], known[i] = day, True
            method.learned(int(i), day, int(world.first_rating[i]))
        memory[day] = recall(day - last[known], s[known], w).mean()
    out = {"memory": memory, "minutes": used}
    if isinstance(method, Belief):          # 最后一天，方法以为的可能性和真实的差多少
        day = len(world.budget) - 1
        out["error"] = float(np.abs(recall(day - method.last, method.s, method.w) - recall(day - last, s, w)).mean())
    return out
