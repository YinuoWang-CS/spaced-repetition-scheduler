"""演示数据：40 道常见的算法练习，加上 60 天模拟的复习记录。都是编的，不是任何人的真实记录。"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from .memory import DEFAULT, first_review, recall, review
from .store import Store

TOPICS = {
    "数组": ["两数之和", "合并有序数组", "旋转数组", "最大子数组和", "接雨水"], "字符串": ["最长回文子串", "字母异位词分组", "最长不重复子串"],
    "链表": ["反转链表", "合并有序链表", "判断链表有环", "倒数第 K 个节点"], "栈和队列": ["有效的括号", "最小栈", "单调栈：下一个更大的数"],
    "二分": ["二分查找", "搜索旋转有序数组", "找左右边界"], "树": ["二叉树层序遍历", "验证二叉搜索树", "最近公共祖先", "二叉树最大路径和"],
    "图": ["岛屿数量", "课程表（拓扑排序）", "最短路：Dijkstra", "并查集：省份数量"], "堆": ["前 K 大的数", "合并 K 个有序链表", "数据流的中位数"],
    "回溯": ["全排列", "子集", "N 皇后"], "动态规划": ["爬楼梯", "零钱兑换", "最长递增子序列", "编辑距离", "0/1 背包", "打家劫舍"],
    "其他": ["LRU 缓存", "前缀树"],
}
HARD = {"接雨水", "二叉树最大路径和", "合并 K 个有序链表", "数据流的中位数", "N 皇后", "编辑距离", "最短路：Dijkstra"}
EASY = {"两数之和", "合并有序数组", "反转链表", "合并有序链表", "判断链表有环", "有效的括号", "最小栈", "二分查找", "爬楼梯"}


def fill(store: Store, today: date | None = None, seed: int = 3) -> dict:
    """前 34 道题已经做过，最后 6 道还没做。每天大约复习 40 分钟。"""
    today = today or date.today()
    rng = np.random.default_rng(seed)
    names = [(n, t) for t, group in TOPICS.items() for n in group]
    names = [names[i] for i in rng.permutation(len(names))]
    ids = [store.add(n, 30 if n in HARD else 10 if n in EASY else 20, t) for n, t in names]
    truth = DEFAULT.copy()
    truth[:4] *= 0.8                                        # 这个假想的人比一般人忘得快一点
    memory: dict[int, tuple] = {}
    n = 0
    for ago in range(60, 0, -1):
        day = today - timedelta(days=ago)
        if rng.random() < 0.8:
            for p in store.plan(40, day):
                s, d, last = memory[p.item.id]
                gap = (day - last).days
                rating = int(rng.choice([2, 3, 3, 4])) if rng.random() < recall(gap, s, truth) else 1
                memory[p.item.id] = (*review(s, d, gap, rating, truth), day)
                store.record(p.item.id, rating, day, took=max(1, round(p.item.minutes * float(rng.uniform(0.7, 1.3)))))
                n += 1
        if len(memory) < 34 and ago % 2 == 0:
            for i in ids[len(memory) : len(memory) + 2]:
                rating = int(rng.choice([1, 2, 3, 3, 4]))
                memory[i] = (*first_review(rating, truth), day)
                store.record(i, rating, day)
                n += 1
    return {"题": len(ids), "做过": len(memory), "复习记录": n}
