from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from srs.memory import DEFAULT, after_failure, after_success, days_until, first_review, recall, review


def test_recall_is_90_percent_after_s_days():
    for s in (0.5, 3.0, 40.0):
        assert recall(s, s) == pytest.approx(0.9)
        assert days_until(0.9, s) == pytest.approx(s)
    assert recall(0, 5.0) == 1.0


def test_days_until_is_the_inverse_of_recall():
    assert recall(days_until(0.73, 12.0), 12.0) == pytest.approx(0.73)


def test_recall_only_goes_down():
    p = recall(np.arange(0, 400), 7.0)
    assert (np.diff(p) < 0).all()


def test_later_successful_review_helps_more():
    """间隔效应：快忘的时候才想起来，记得更牢。"""
    s, d = 10.0, 5.0
    grown = [after_success(s, d, recall(t, s)) for t in (1, 5, 10, 30)]
    assert grown == sorted(grown) and grown[0] > s


def test_failure_never_makes_memory_stronger():
    for s in (0.1, 1, 10, 100):
        for t in (1, 10, 300):
            assert after_failure(s, 5.0, recall(t, s)) <= s


def test_harder_items_grow_slower():
    assert after_success(10.0, 9.0, 0.9) < after_success(10.0, 2.0, 0.9)


def test_same_numbers_as_the_official_package():
    """随机生成 300 道题的复习历史，每一步的 S 和 D 都要和官方的 fsrs 包一样。"""
    fsrs = pytest.importorskip("fsrs")
    rng = np.random.default_rng(0)
    # 只比较公式，所以关掉官方包里“学习阶段”的分钟级安排
    official = fsrs.Scheduler(parameters=tuple(DEFAULT), learning_steps=(), relearning_steps=(), enable_fuzzing=False)
    checked = 0
    for _ in range(300):
        card, now = fsrs.Card(), datetime(2027, 1, 1, tzinfo=timezone.utc)
        s = d = None
        for _ in range(8):
            rating = int(rng.integers(1, 5))
            gap = int(rng.choice([0, 1, 2, 5, 13, 40, 200]))
            now += timedelta(days=gap)
            card, _ = official.review_card(card, fsrs.Rating(rating), now)
            s, d = first_review(rating) if s is None else review(s, d, gap, rating)
            assert float(s) == pytest.approx(card.stability, rel=1e-9)
            assert float(d) == pytest.approx(card.difficulty, rel=1e-9)
            checked += 1
    assert checked == 2400


def test_works_on_many_items_at_once():
    s, d = np.array([1.0, 5.0, 20.0]), np.array([3.0, 5.0, 8.0])
    days, rating = np.array([2, 0, 30]), np.array([3, 1, 1])
    many = review(s, d, days, rating)
    for i in range(3):
        one = review(s[i], d[i], days[i], rating[i])
        assert many[0][i] == pytest.approx(float(one[0])) and many[1][i] == pytest.approx(float(one[1]))
