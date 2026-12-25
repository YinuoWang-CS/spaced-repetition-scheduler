"""个性化：从你自己的复习记录里，学出你的遗忘速度。

难点：参数有 21 个，刚开始却只有几十次复习记录。直接训练会“记住”这几十次的偶然结果，反而更差。

做法叫经验贝叶斯：先看 8,000 个真实用户的参数是怎么分布的（先验），再用你的记录去修正。
    记录少 → 接近一般人；记录多 → 越来越像你自己
要最小化的是：预测得不准的程度 + 离一般人有多远
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .memory import DEFAULT, HIGH, LOW, first_review, recall, review

PRIOR_PATH = Path(__file__).resolve().parent / "prior.json"
START = np.arange(4)            # w[0] 到 w[3] 是天数，从 0.001 到 100，取对数以后再处理


# ---------------------------------------------------------------- 参数的两种写法
# 原来的参数有上下限，不方便优化。换成没有限制的数字 z，算完再换回来。


def _unit(w):
    """参数 → 0 到 1 之间的位置。"""
    w = np.asarray(w, dtype=float)
    u = (w - LOW) / (HIGH - LOW)
    lo, hi = np.log(LOW[START]), np.log(HIGH[START])
    u[..., START] = (np.log(np.maximum(w[..., START], LOW[START])) - lo) / (hi - lo)
    return np.clip(u, 0.01, 0.99)


def to_free(w):
    u = _unit(w)
    return np.log(u / (1 - u))


def from_free(z):
    u = expit(np.asarray(z, dtype=float))       # 1 / (1 + e^-z)，z 很小很大都不会溢出
    w = LOW + u * (HIGH - LOW)
    lo, hi = np.log(LOW[START]), np.log(HIGH[START])
    w[..., START] = np.exp(lo + u[..., START] * (hi - lo))
    return w


@dataclass
class Prior:
    """很多真实用户的参数：平均在哪里，一般差多少，哪些参数会一起变。"""

    mean: np.ndarray        # 21 个
    root: np.ndarray        # 21 × 21，协方差的平方根。z = mean + root @ x，x 是标准正态分布
    users: int

    @classmethod
    def from_users(cls, w: np.ndarray) -> "Prior":
        z = to_free(w)
        mean = z.mean(axis=0)
        cov = np.cov(z.T) + 1e-4 * np.eye(z.shape[1])       # 加一点点，保证能求逆
        value, vector = np.linalg.eigh(cov)
        return cls(mean, vector * np.sqrt(value), len(w))

    def params(self, x) -> np.ndarray:
        return from_free(self.mean + self.root @ np.asarray(x))

    def save(self, path: Path = PRIOR_PATH, **info) -> None:
        body = {"users": self.users, **info, "mean": self.mean.round(5).tolist(), "root": self.root.round(5).tolist()}
        path.write_text(json.dumps(body, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path = PRIOR_PATH) -> "Prior":
        body = json.loads(path.read_text(encoding="utf-8"))
        return cls(np.array(body["mean"]), np.array(body["root"]), body["users"])


# ---------------------------------------------------------------- 复习记录


@dataclass
class Logs:
    """每行一道题，每列是它的第几次复习。长短不一，后面用 0 补齐。"""

    days: np.ndarray        # 离上一次复习的天数
    rating: np.ndarray      # 评分，0 表示没有这次复习
    order: np.ndarray       # 这次复习在所有记录里排第几，用来按时间切开

    @classmethod
    def build(cls, item, day, rating) -> "Logs":
        """三列等长的数组：哪道题、第几天、评分。要按时间排好。"""
        item, day, rating = np.asarray(item), np.asarray(day, dtype=float), np.asarray(rating, dtype=int)
        _, row = np.unique(item, return_inverse=True)
        column = np.zeros(len(item), dtype=int)
        count = np.zeros(row.max() + 1 if len(row) else 0, dtype=int)
        for i, r in enumerate(row):
            column[i] = count[r]
            count[r] += 1
        shape = (len(count), count.max() if len(count) else 0)
        when, out = np.zeros(shape), cls(np.zeros(shape), np.zeros(shape, dtype=int), np.full(shape, -1))
        when[row, column] = day
        out.rating[row, column] = rating
        out.order[row, column] = np.arange(len(item))
        out.days[:, 1:] = np.where(out.rating[:, 1:] > 0, np.diff(when, axis=1), 0)
        return out


def predict(logs: Logs, w) -> np.ndarray:
    """每次复习之前，模型认为还记得的可能性。第一次和同一天的复习没有预测，是 nan。"""
    out = np.full(logs.rating.shape, np.nan)
    if out.size == 0:
        return out
    s, d = first_review(np.maximum(logs.rating[:, 0], 1), w)
    for k in range(1, out.shape[1]):
        here = logs.rating[:, k] > 0
        r = recall(logs.days[:, k], s, w)
        out[:, k] = np.where(here & (logs.days[:, k] >= 1), r, np.nan)
        s2, d2 = review(s, d, logs.days[:, k], np.maximum(logs.rating[:, k], 1), w)
        s, d = np.where(here, s2, s), np.where(here, d2, d)
    return out


def losses(p: np.ndarray, rating: np.ndarray) -> np.ndarray:
    """每次预测错得有多离谱（对数损失）。说 90% 记得却忘了，罚得多；说 50% 却忘了，罚得少。"""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -np.where(rating > 1, np.log(p), np.log(1 - p))


def personalize(logs: Logs, prior: Prior | None, first: int | None = None) -> np.ndarray:
    """用前 first 次复习，学出这个人的 21 个参数。prior 是 None 时不用先验，只看记录（对照组）。"""
    use = logs.order >= 0 if first is None else (logs.order >= 0) & (logs.order < first)
    rows = use.any(axis=1)
    width = int(use.sum(axis=1).max()) if rows.any() else 0
    part = Logs(logs.days[rows, :width], np.where(use, logs.rating, 0)[rows, :width], logs.order[rows, :width])
    known = part.rating > 0
    known[:, :1] = False
    known &= part.days >= 1
    if known.sum() == 0:
        return prior.params(np.zeros(21)) if prior else DEFAULT.copy()

    if prior is None:
        # 只靠记录。加一个几乎没有作用的惩罚，免得参数跑到无穷远
        start, scale, penalty = to_free(DEFAULT), 1.0, 1e-3
        params = lambda x: from_free(start + scale * x)     # noqa: E731
    else:
        penalty, params = 0.5, prior.params

    def objective(x):
        p = predict(part, params(x))
        return float(losses(p[known], part.rating[known]).sum() + penalty * (x @ x))

    best = minimize(objective, np.zeros(21), method="L-BFGS-B", options={"maxiter": 60, "maxfun": 60 * 22})
    return params(best.x)
