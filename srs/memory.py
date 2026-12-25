"""记忆模型：一道题做过几次以后，过了 t 天还记得的可能性是多少？

用的是公开的 FSRS-6 公式（Anki 现在用的算法），这里自己实现了一遍，并且和官方的 Python 包逐个数字对照过。

每道题有两个数字：
    S 稳定度   过了 S 天，还记得的可能性正好降到 90%。S 越大，忘得越慢
    D 难度     1 到 10。越难的题，每次复习后 S 增加得越少

评分：1 忘了，2 很吃力，3 会，4 很轻松。

参数一共 21 个，写成 w[0] 到 w[20]。所有函数都支持 numpy 数组，可以一次算很多道题。
"""

from __future__ import annotations

import numpy as np

# 官方的默认参数：从很多 Anki 用户的复习记录里训练出来的
DEFAULT = np.array([
    0.212, 1.2931, 2.3065, 8.2956,          # 第一次评分是 1、2、3、4 时，S 从多少开始
    6.4133, 0.8334, 3.0194, 0.001,          # 难度的起点和变化
    1.8722, 0.1666, 0.796,                  # 想起来了，S 增加多少
    1.4835, 0.0614, 0.2629, 1.6483,         # 忘了，S 掉到多少
    0.6014, 1.8729,                         # 很吃力要打折，很轻松有奖励
    0.5425, 0.0912, 0.0658,                 # 同一天里又复习一次
    0.1542,                                 # 遗忘曲线的形状
])
LOW = np.array([.001, .001, .001, .001, 1, .001, .001, .001, 0, 0, .001, .001, .001, .001, 0, 0, 1, 0, 0, 0, .1])
HIGH = np.array([100, 100, 100, 100, 10, 4, 4, .75, 4.5, .8, 3.5, 5, .25, .9, 4, 1, 6, 2, 2, .8, .8])
S_MIN = 0.001


def recall(days, s, w=DEFAULT):
    """过了 days 天，还记得的可能性。

    这是幂函数，不是指数函数：开始忘得快，后来越来越慢，更符合真实的复习记录。
    """
    decay = -w[20]
    factor = 0.9 ** (1 / decay) - 1
    return (1 + factor * np.maximum(days, 0) / s) ** decay


def days_until(target: float, s, w=DEFAULT):
    """还记得的可能性降到 target，要多少天。target = 0.9 时，正好是 S 天。"""
    decay = -w[20]
    factor = 0.9 ** (1 / decay) - 1
    return s / factor * (target ** (1 / decay) - 1)


def first_review(rating, w=DEFAULT):
    """第一次做完一道题 → (S, D)。"""
    rating = np.asarray(rating)
    s = np.maximum(np.asarray(w)[rating - 1], S_MIN)
    return s, np.clip(_start_difficulty(rating, w), 1, 10)


def _start_difficulty(rating, w):
    return w[4] - np.exp(w[5] * (rating - 1)) + 1


def after_success(s, d, r, w=DEFAULT, rating=3):
    """想起来了：S 变大。r 是复习时还记得的可能性。

    r 越低（隔得越久、越快忘了的时候）才想起来，S 增加得越多。这就是“间隔效应”。
    """
    rating = np.asarray(rating)
    bonus = np.where(rating == 2, w[15], np.where(rating == 4, w[16], 1.0))
    grow = np.exp(w[8]) * (11 - d) * s ** -w[9] * (np.exp((1 - r) * w[10]) - 1) * bonus
    return np.maximum(s * (1 + grow), S_MIN)


def after_failure(s, d, r, w=DEFAULT):
    """忘了：S 掉下来，但不会回到零。"""
    long_term = w[11] * d ** -w[12] * ((s + 1) ** w[13] - 1) * np.exp((1 - r) * w[14])
    return np.maximum(np.minimum(long_term, s / np.exp(w[17] * w[18])), S_MIN)


def same_day(s, rating, w=DEFAULT):
    """同一天里又复习了一次。"""
    rating = np.asarray(rating)
    change = np.exp(w[17] * (rating - 3 + w[18])) * s ** -w[19]
    return np.maximum(s * np.where(rating >= 2, np.maximum(change, 1.0), change), S_MIN)


def next_difficulty(d, rating, w=DEFAULT):
    """忘了会变难，很轻松会变简单。越靠近 10，变化越小。"""
    moved = d + (10 - d) * (-w[6] * (np.asarray(rating) - 3)) / 9
    return np.clip(w[7] * _start_difficulty(4, w) + (1 - w[7]) * moved, 1, 10)


def review(s, d, days, rating, w=DEFAULT):
    """复习一次以后，新的 (S, D)。days 是离上次复习的整天数，0 表示同一天。"""
    rating, days = np.asarray(rating), np.asarray(days)
    r = recall(days, s, w)
    later = np.where(rating == 1, after_failure(s, d, r, w), after_success(s, d, r, w, rating))
    return np.where(days < 1, same_day(s, rating, w), later), next_difficulty(d, rating, w)
