"""下载重跑考试需要的公开数据到 data/external/（一共约 24 MB）。只想使用工具的话，不需要运行这个。

    python scripts/get_data.py

    FSRS-6-recency.jsonl    约 1 万个真实 Anki 用户各自的记忆参数（没有写许可证，所以只下载，不放进这个仓库）
    review_logs_josh_…csv   一位用户半年的复习记录（py-fsrs 项目，MIT 许可）
    duolingo_200k.csv       多邻国公开数据的前 20 万行（CC BY-NC 4.0），只用来检查遗忘的规律（benchmarks/duolingo_check.py）
文件固定在某一个版本，下载后核对 SHA-256。
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "data" / "external"
RAW = "https://raw.githubusercontent.com/"
LOG = "review_logs_josh_1711744352250_to_1728234780857.csv"
FILES = {
    "FSRS-6-recency.jsonl": (RAW + "open-spaced-repetition/srs-benchmark/57c0b0700c8a63cc7b68ffb9c8270271db8fd021/result/FSRS-6-recency.jsonl", "46970e2e0dfda30ff798d6f089d4cc2732dabc09344dde7296abff877f738b54"),
    LOG: (RAW + f"open-spaced-repetition/py-fsrs/cb8b14e5157d14e7f8e448be2e5cbb933197ff6c/tests/{LOG}", "1cebb655825974579538877d018b5ffc8cc324bb6bb6fda9cbd5da85cfe9e445"),
    "duolingo_200k.csv": (RAW + "VKwongData/Duolingo/0ad96ee27e0b41629207b30fdd5fc4d2368b8baf/learning_traces.13m.csv", "16b95d551d5515dd096b7486c27a7d8dacb5b8df266380ec294096103234034e"),
}


def main() -> int:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = FOLDER / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            print("已经有了：", name)
            continue
        print("下载", url)
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != expected:
            print("文件内容和预期不一样，不使用：", name, file=sys.stderr)
            return 1
        path.write_bytes(data)
    print("完成，放在", FOLDER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
