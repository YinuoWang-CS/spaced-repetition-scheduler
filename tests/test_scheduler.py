from itertools import combinations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from srs.memory import recall
from srs.scheduler import Item, gain, knapsack, plan


def brute_force(value, minutes, budget):
    """把所有组合都试一遍，找出最高分。慢，但一定对。"""
    n = len(value)
    return max((sum(value[i] for i in c) for k in range(n + 1) for c in combinations(range(n), k)
                if sum(minutes[i] for i in c) <= budget), default=0)


tasks = st.lists(st.tuples(st.floats(0.001, 1), st.integers(1, 40)), max_size=10)


@settings(max_examples=300, deadline=None)
@given(tasks, st.integers(0, 90))
def test_knapsack_is_really_the_best(items, budget):
    value, minutes = [v for v, _ in items], [m for _, m in items]
    chosen = knapsack(np.array(value), np.array(minutes, dtype=int), budget)
    assert sum(minutes[i] for i in chosen) <= budget                    # 不超时
    assert len(chosen) == len(set(chosen))                              # 不重复
    assert sum(value[i] for i in chosen) == pytest.approx(brute_force(value, minutes, budget), abs=1e-9)


item = st.builds(Item, id=st.integers(0, 10**6), name=st.just("x"), minutes=st.integers(1, 60), s=st.floats(0.01, 500),
                 d=st.floats(1, 10), last_day=st.integers(0, 400))


@settings(max_examples=300, deadline=None)
@given(st.lists(item, max_size=60, unique_by=lambda i: i.id), st.integers(0, 240), st.none() | st.integers(300, 700))
def test_plan_always_keeps_its_promises(items, budget, exam):
    today = 400
    picks = plan(items, today, budget, exam_day=exam)
    assert sum(p.item.minutes for p in picks) <= budget
    assert len({p.item.id for p in picks}) == len(picks)
    assert all(p.recall < 0.95 and p.gain > 0 and p.item.last_day < today for p in picks)
    assert [p.recall for p in picks] == sorted(p.recall for p in picks)
    assert plan(items, today, budget, exam_day=exam) == picks           # 每次算出来都一样


def test_210_minutes_never_fit_into_45():
    """7 道 30 分钟的题一共 210 分钟，45 分钟里只能排 1 道。"""
    items = [Item(i, "x", 30, 2.0, 5.0, 0) for i in range(7)]
    picks = plan(items, 10, 45)
    assert len(picks) == 1


def test_small_tasks_beat_one_big_task():
    items = [Item(1, "大", 40, 5.0, 5.0, 0), Item(2, "小", 20, 5.0, 5.0, 0), Item(3, "小", 20, 5.0, 5.0, 0)]
    assert [p.item.id for p in plan(items, 10, 40)] == [2, 3]


def test_fresh_items_and_today_items_are_left_alone():
    assert plan([Item(1, "刚做过", 10, 5.0, 5.0, 100), Item(2, "记得很牢", 10, 500.0, 5.0, 95)], 100, 60) == []


def test_repeated_item_is_an_error():
    with pytest.raises(ValueError):
        plan([Item(1, "a", 10, 1.0, 5.0, 0)] * 2, 10, 60)


def test_reviewing_is_never_harmful_and_matters_most_when_it_is_almost_forgotten():
    s = np.full(5, 10.0)
    days = np.array([1, 5, 10, 30, 90])
    g = gain(s, np.full(5, 5.0), days, 30)
    assert (g > 0).all() and (np.diff(g) > 0).all()


def test_close_exam_changes_the_plan():
    """明天考试，就先救明天想不起来的；离考试还远，就看长期。"""
    weak, strong = Item(1, "快忘了", 20, 0.4, 9.0, 0), Item(2, "基础好", 20, 12.0, 3.0, 0)
    tomorrow, later = plan([weak, strong], 20, 20, exam_day=21), plan([weak, strong], 20, 20, exam_day=200)
    assert tomorrow[0].item.id == 1 and later[0].item.id == 2


def test_order_is_most_forgotten_first():
    items = [Item(i, "x", 10, s, 5.0, 0) for i, s in enumerate([30.0, 1.0, 5.0])]
    picks = plan(items, 20, 60)
    assert [p.item.id for p in picks] == [1, 2, 0]
    assert picks[0].recall == pytest.approx(float(recall(20, 1.0)))
