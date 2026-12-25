from datetime import date, timedelta

import numpy as np
import pytest

from srs.memory import DEFAULT, first_review, review
from srs.personal import Prior
from srs.store import Store

DAY = date(2027, 1, 1)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "srs.db")
    yield s
    s.close()


def test_state_is_replayed_from_the_records(store):
    i = store.add("二分查找", 15)
    for gap, rating in ((0, 3), (4, 3), (10, 1), (12, 4)):
        store.record(i, rating, DAY + timedelta(days=gap))
    s, d = first_review(3)
    for gap, rating in ((4, 3), (6, 1), (2, 4)):
        s, d = review(s, d, gap, rating)
    item = store.items()[0][0]
    assert (item.s, item.d) == pytest.approx((float(s), float(d)))
    assert item.last_day == (DAY + timedelta(days=12)).toordinal()


def test_new_parameters_change_every_state_at_once(store):
    i = store.add("二分查找")
    store.record(i, 3, DAY)
    before = store.items()[0][0].s
    w = DEFAULT.copy()
    w[2] *= 3
    store.set_params(w)
    assert store.items()[0][0].s == pytest.approx(before * 3, rel=1e-4)


def test_plan_never_passes_the_time_limit(store):
    for k in range(12):
        store.record(store.add(f"题 {k}", 10 + k), 3, DAY)
    picks = store.plan(45, DAY + timedelta(days=20))
    assert 0 < sum(p.item.minutes for p in picks) <= 45


def test_real_time_slowly_replaces_the_guess(store):
    i = store.add("最短路", 20)
    store.record(i, 3, DAY, took=40)
    assert store.items()[0][0].minutes == 30
    store.record(i, 3, DAY + timedelta(days=3), took=42)
    assert store.items()[0][0].minutes == 34


def test_undo_removes_only_the_last_record(store):
    i = store.add("回溯")
    store.record(i, 3, DAY)
    store.record(i, 1, DAY + timedelta(days=5))
    assert store.undo() == "回溯"
    assert store.stats(DAY)["复习次数"] == 1


@pytest.mark.parametrize("bad", [
    lambda s: s.add(""), lambda s: s.add("a", 0), lambda s: s.record(99, 3), lambda s: s.record(1, 5), lambda s: s.undo(),
    lambda s: s.learn(),
])
def test_mistakes_are_explained(store, bad):
    with pytest.raises(ValueError):
        bad(store)


def test_same_name_twice_and_going_back_in_time_are_refused(store):
    i = store.add("两数之和")
    with pytest.raises(ValueError, match="已经有"):
        store.add(" 两数之和 ")
    store.record(i, 3, DAY)
    with pytest.raises(ValueError, match="更早"):
        store.record(i, 3, DAY - timedelta(days=1))


def test_import_table_uses_difficulty_for_minutes(store, tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("题名,难度,类型\n反转链表,简单,链表\n接雨水,困难,双指针\n反转链表,简单,链表\n", encoding="utf-8-sig")
    assert store.import_table(p) == {"新增": 2, "跳过": 1}
    assert [r["minutes"] for r in store.items()[1]] == [10, 30]


def test_learning_is_only_used_when_it_predicts_better(store):
    """先验的中心就是默认参数，每次复习都记得：学出来的参数要么更准，要么不采用。"""
    rng = np.random.default_rng(0)
    from srs.personal import to_free

    prior = Prior(to_free(DEFAULT), np.eye(21) * 0.5, 1)
    ids = [store.add(f"题 {k}") for k in range(30)]
    for k in range(5):
        for i in ids:
            store.record(i, int(rng.choice([1, 3, 3, 4])), DAY + timedelta(days=5 * k))
    out = store.learn(prior)
    assert out["已经换成个人参数"] == (out["个人参数，预测错得多少"] < out["现在的参数，预测错得多少"])
    assert store.stats(DAY)["个性化"] == out["已经换成个人参数"]
