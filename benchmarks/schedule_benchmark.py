"""排期方法的考试：同样的学生、同样的题、同样的时间，180 天以后谁记得多？

学生的参数来自真实 Anki 用户，这些人没有参加先验，也没有用来调参数。
运行：python benchmarks/schedule_benchmark.py          300 个学生（两个核心大约 15 分钟）
      python benchmarks/schedule_benchmark.py 20       只用 20 个学生，快速试一下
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
from srs.data import load_users  # noqa: E402
from srs.memory import DEFAULT  # noqa: E402
from srs.personal import Prior  # noqa: E402
from srs.simulate import SM2, ByDueDate, Fixed, Leitner, PersonalPlanner, Planner, World, run  # noqa: E402

METHODS = {
    "写死的间隔 3、7、16、35、90 天": lambda w, p, prior: Fixed(w),
    "莱特纳盒子（每次翻倍）": lambda w, p, prior: Leitner(w),
    "SM-2（以前的 Anki）": lambda w, p, prior: SM2(w),
    "记忆模型 + 最快忘的先做": lambda w, p, prior: ByDueDate(w, DEFAULT),
    "记忆模型 + 背包规划（我的方法）": lambda w, p, prior: Planner(w, DEFAULT),
    "我的方法 + 个性化": lambda w, p, prior: PersonalPlanner(w, prior),
    "上限：直接告诉它学生的真实参数": lambda w, p, prior: Planner(w, p),
}
MINE, FIXED = "记忆模型 + 背包规划（我的方法）", "写死的间隔 3、7、16、35、90 天"
TIMES = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def one_student(job):
    index, params, prior = job
    world = World.make(params, seed=index)
    out = {}
    for name, make in METHODS.items():
        r = run(world, make(world, params, prior))
        out[name] = [r["memory"][-1], np.nanmean(r["memory"][60:]), r["minutes"], r.get("error", np.nan)]
    sweep = {}
    base = world.budget
    for name in (FIXED, "SM-2（以前的 Anki）", "记忆模型 + 最快忘的先做", MINE):
        row = []
        for k in TIMES:
            world.budget = (base * k).astype(int)
            r = run(world, METHODS[name](world, params, prior))
            row.append([r["memory"][-1], r["minutes"]])
        sweep[name] = row
    return out, sweep


def interval(x: np.ndarray, seed: int = 0) -> list[float]:
    """平均数的 95% 范围：随机重抽学生 5,000 次。"""
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (5000, len(x)))].mean(axis=1)
    return [round(float(v), 4) for v in np.quantile(means, [0.025, 0.975])]


def minutes_for(target: float, sweep: np.ndarray) -> float | None:
    """要达到同样的记忆，需要多少分钟？在试过的几种时间之间画直线估计。"""
    memory, minutes = sweep[:, 0], sweep[:, 1]
    if target > memory.max():
        return None
    order = np.argsort(memory)
    return float(np.interp(target, memory[order], minutes[order]))


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    start = time.time()
    prior_users, exam_users = load_users()
    prior = Prior.from_users(prior_users)
    with Pool(2) as pool:
        results = pool.map(one_student, [(i, exam_users[i], prior) for i in range(n)], chunksize=5)
    data = {k: np.array([r[0][k] for r in results], dtype=float) for k in METHODS}
    fixed = data[FIXED]
    table = {}
    for k, v in data.items():
        diff = v[:, 0] - fixed[:, 0]
        table[k] = {
            "第 180 天平均记得": round(float(v[:, 0].mean()), 4), "第 60 到 180 天平均记得": round(float(v[:, 1].mean()), 4),
            "比写死的间隔多": round(float(diff.mean()), 4), "95% 范围": interval(diff),
            "比写死的间隔好的学生": round(float((diff > 0).mean()), 3), "平均用时（小时）": round(float(v[:, 2].mean() / 60), 1),
        }
        if not np.isnan(v[:, 3]).any():
            table[k]["最后一天，估计的可能性平均差多少"] = round(float(v[:, 3].mean()), 4)
    sweep = {k: np.array([r[1][k] for r in results], dtype=float).mean(axis=0) for k in results[0][1]}
    normal = TIMES.index(1.0)
    target, mine_minutes = sweep[MINE][normal]
    out = {
        "学生": n, "题": 120, "天": 180, "每天的复习时间": "0、20、40、60 分钟，随机，平均 29 分钟", "结果": table,
        "时间变多或变少": {k: [{"时间倍数": t, "第 180 天平均记得": round(float(a), 4), "平均用时（小时）": round(float(m / 60), 1)}
                          for t, (a, m) in zip(TIMES, v)] for k, v in sweep.items()},
        "达到我的方法同样的效果，要多花多少时间": {
            k: (None if (x := minutes_for(target, v)) is None else round(x / mine_minutes - 1, 3)) for k, v in sweep.items() if k != MINE},
    }
    name = "schedule_benchmark.json" if n >= 300 else "schedule_quick.json"
    (ROOT / "results" / name).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"总用时 {time.time() - start:.0f} 秒")


if __name__ == "__main__":
    main()
