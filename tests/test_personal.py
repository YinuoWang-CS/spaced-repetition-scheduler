import numpy as np
import pytest

from srs.memory import DEFAULT, HIGH, LOW, first_review, recall, review
from srs.personal import Logs, Prior, from_free, losses, personalize, predict, to_free


@pytest.fixture(scope="module")
def prior():
    """假的人群：每个人的参数都在默认参数附近。"""
    z = to_free(DEFAULT) + np.random.default_rng(0).normal(0, 0.4, (500, 21))
    return Prior.from_users(from_free(z))


def fake_logs(w, items=80, rounds=6, seed=1):
    """按参数 w 造一个人的复习记录。"""
    rng = np.random.default_rng(seed)
    item, day, rating = [], [], []
    state = {}
    for k in range(rounds):
        for i in range(items):
            t = k * 6 + i // 10
            if k == 0:
                g = int(rng.choice([1, 2, 3, 4]))
                state[i] = (*first_review(g, w), t)
            else:
                s, d, last = state[i]
                g = 3 if rng.random() < recall(t - last, s, w) else 1
                state[i] = (*review(s, d, t - last, g, w), t)
            item.append(i), day.append(t), rating.append(g)
    order = np.argsort(day, kind="stable")
    return Logs.build(np.array(item)[order], np.array(day)[order], np.array(rating)[order])


def test_two_ways_of_writing_parameters_are_the_same():
    w = np.array(DEFAULT)
    assert np.allclose(from_free(to_free(w)), w, atol=0.01)
    wild = from_free(np.random.default_rng(0).normal(0, 50, (100, 21)))
    assert (wild >= LOW - 1e-9).all() and (wild <= HIGH + 1e-9).all()       # 不管 z 是多少，参数都不会出界


def test_logs_are_grouped_by_item_in_time_order():
    logs = Logs.build([7, 5, 7, 7], [1, 1, 4, 9], [3, 1, 2, 4])
    assert logs.rating.tolist() == [[1, 0, 0], [3, 2, 4]]
    assert logs.days.tolist() == [[0, 0, 0], [0, 3, 5]]
    assert logs.order.tolist() == [[1, -1, -1], [0, 2, 3]]


def test_prediction_matches_step_by_step_calculation():
    logs = Logs.build([1, 1, 1, 1], [0, 3, 3, 10], [3, 1, 3, 3])
    p = predict(logs, DEFAULT)[0]
    s, d = first_review(3)
    assert np.isnan(p[0]) and p[1] == pytest.approx(recall(3, s))
    s, d = review(s, d, 3, 1)
    assert np.isnan(p[2])                   # 同一天的不预测
    s, d = review(s, d, 0, 3)
    assert p[3] == pytest.approx(recall(7, s))


def test_loss_punishes_being_sure_and_wrong():
    forgot = np.array([1, 1])
    a, b = losses(np.array([0.95, 0.5]), forgot)
    assert a > 3 * b


def test_without_records_you_are_an_average_person(prior):
    empty = Logs.build([], [], [])
    assert np.allclose(personalize(empty, prior), prior.params(np.zeros(21)))


def test_personal_parameters_learn_a_fast_forgetter(prior):
    truth = DEFAULT.copy()
    truth[:4] *= 0.3                        # 这个人忘得很快
    logs = fake_logs(truth)
    real = predict(logs, truth)
    k = ~np.isnan(real)
    mine, usual = predict(logs, personalize(logs, prior)), predict(logs, DEFAULT)
    assert np.abs(mine - real)[k].mean() < 0.6 * np.abs(usual - real)[k].mean()


def test_only_the_first_records_are_used(prior):
    logs = fake_logs(DEFAULT)
    changed = Logs(logs.days, np.where((logs.order >= 200) & (logs.rating > 0), 1, logs.rating), logs.order)
    assert np.allclose(personalize(logs, prior, 200), personalize(changed, prior, 200))      # 后面的记录变了，不影响


def test_prior_can_be_saved(prior, tmp_path):
    prior.save(tmp_path / "p.json")
    again = Prior.load(tmp_path / "p.json")
    x = np.random.default_rng(0).normal(size=21)
    assert np.allclose(again.params(x), prior.params(x), rtol=1e-3)
