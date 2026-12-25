"""为什么没有用多邻国的公开数据来训练？先看看隔得越久，忘得越多吗。

结果：隔几分钟和隔几个月，答对的比例只差几个百分点。可能是因为单词练习比较容易，不能代表
“一道编程题，几周以后还会不会做”。所以没有用它训练，只把这个检查留在这里。

运行：python benchmarks/duolingo_check.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DAY = 86400
BUCKETS = [("5 分钟以内", 300), ("5 分钟到 1 天", DAY), ("1 到 7 天", 7 * DAY), ("7 到 30 天", 30 * DAY), ("30 到 120 天", 120 * DAY), ("120 天以上", float("inf"))]


def main() -> None:
    count = {name: [0, 0, 0] for name, _ in BUCKETS}        # 行数、答题次数、答对次数
    with open(ROOT / "data" / "external" / "duolingo_200k.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            name = next(n for n, end in BUCKETS if float(r["delta"]) <= end)
            c = count[name]
            c[0] += 1
            c[1] += int(r["session_seen"])
            c[2] += int(r["session_correct"])
    out = {name: {"行数": n, "答对的比例": round(right / seen, 4)} for name, (n, seen, right) in count.items()}
    (ROOT / "results" / "duolingo_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
