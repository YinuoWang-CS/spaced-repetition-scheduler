"""记忆模型的考试：复习记录越来越多时，预测“你还记不记得”准不准？

    1. 真实的人：一位 Anki 用户半年的 12,580 次复习。用前面的训练，用最后 30% 考试
    2. 模拟的人：100 个学生，参数来自没有参加先验的真实用户。因为知道正确答案，可以直接看差多少

比较三种做法：默认参数（不学习）、只看自己的记录、自己的记录 + 先验（我的方法）。
运行：python benchmarks/memory_benchmark.py （大约 5 分钟）
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from srs.data import load_review_log, load_users  # noqa: E402
from srs.memory import DEFAULT  # noqa: E402
from srs.personal import Logs, Prior, losses, personalize, predict  # noqa: E402
from srs.simulate import Planner, World, run  # noqa: E402

REAL_SIZES = [50, 100, 200, 400, 800, 1600, 3200]
FAKE_SIZES = [25, 50, 100, 200, 300]
STUDENTS, TEST_FROM = 100, 300          # 一个学生半年大约复习 450 次：前 300 次训练，后面的考试


def calibration(p: np.ndarray, right: np.ndarray, bins: int = 10) -> float:
    """说“80% 记得”的那些，是不是真的有 80% 记得？分成 10 组，看平均差多少。"""
    group = np.array_split(np.argsort(p), bins)
    return float(sum(len(g) * abs(p[g].mean() - right[g].mean()) for g in group) / len(p))


def real_person(prior: Prior) -> dict:
    logs = load_review_log()
    n = int((logs.rating > 0).sum())
    cut = int(n * 0.7)
    test = (logs.order >= cut) & (logs.days >= 1)
    right = logs.rating[test] > 1

    def score(w) -> dict:
        p = predict(logs, w)[test]
        return {"损失": round(float(losses(p, logs.rating[test]).mean()), 4), "平均预测": round(float(p.mean()), 3),
                "校准误差": round(calibration(p, right), 4)}

    always = np.full(test.sum(), (logs.rating[(logs.order < cut) & (logs.days >= 1)] > 1).mean())
    out = {
        "考试的复习次数": int(test.sum()), "真的记得的比例": round(float(right.mean()), 3),
        "对照：永远猜以前的平均数": round(float(losses(always, logs.rating[test]).mean()), 4),
        "默认参数": score(DEFAULT), "一般人的参数（先验的中心）": score(prior.params(np.zeros(21))), "用自己的记录训练": [],
    }
    for size in [*REAL_SIZES, cut]:
        out["用自己的记录训练"].append({"用了几次复习": size, "有先验": score(personalize(logs, prior, size)),
                                  "没有先验": score(personalize(logs, None, size))})
    return out


def fake_person(job) -> list | None:
    index, params, prior = job
    world = World.make(params, seed=5000 + index)
    method = Planner(world, DEFAULT)
    run(world, method)
    logs = Logs.build(*(np.array(c) for c in zip(*method.log)))
    test = (logs.order >= TEST_FROM) & (logs.days >= 1)
    if test.sum() < 50:
        return None
    truth = predict(logs, params)[test]
    off = lambda w: float(np.abs(predict(logs, w)[test] - truth).mean())  # noqa: E731
    row = [off(DEFAULT), off(prior.params(np.zeros(21)))]
    for size in FAKE_SIZES:
        row += [off(personalize(logs, prior, size)), off(personalize(logs, None, size))]
    return row


def main() -> None:
    start = time.time()
    prior_users, exam_users = load_users()
    prior = Prior.from_users(prior_users)
    prior.save(source="open-spaced-repetition/srs-benchmark, result/FSRS-6-recency.jsonl")
    with Pool(2) as pool:
        # 从后往前取人，和排期考试用的学生不重复
        rows = [r for r in pool.map(fake_person, [(i, exam_users[-1 - i], prior) for i in range(STUDENTS)], chunksize=5) if r]
    mean = np.array(rows).mean(axis=0)
    out = {
        "真实的人": real_person(prior),
        "模拟的人": {
            "学生": len(rows), "说明": "数字是：估计的可能性和真实的可能性平均差多少", "默认参数": round(float(mean[0]), 4),
            "一般人的参数（先验的中心）": round(float(mean[1]), 4),
            "用自己的记录训练": [{"用了几次复习": s, "有先验": round(float(mean[2 + 2 * i]), 4), "没有先验": round(float(mean[3 + 2 * i]), 4)}
                          for i, s in enumerate(FAKE_SIZES)],
        },
    }
    (ROOT / "results" / "memory_benchmark.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"总用时 {time.time() - start:.0f} 秒")


if __name__ == "__main__":
    main()
