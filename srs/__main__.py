"""命令行：python -m srs 命令

    demo                                建一个演示用的数据库
    add 题名 --minutes 20 --topic 数组     加一道题
    import 题单.csv                      导入题单（列名：题名、难度、分钟、类型、链接）
    today --minutes 45                  今天复习什么（加 --exam 2027-03-01 会照顾面试那天）
    new                                 还没做过的题
    done 编号 评分 --took 18              记下结果：1 忘了，2 很吃力，3 会，4 很轻松
    undo                                删掉最后一条记录
    stats                               现在记得多少
    learn                               用自己的记录学出个人参数
    web                                 打开网页
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from .store import Store


def show_plan(store: Store, minutes: int, exam: date | None) -> None:
    picks = store.plan(minutes, exam=exam)
    if not picks:
        print("今天不用复习。可以做新题：python -m srs new")
        return
    total = sum(p.item.minutes for p in picks)
    print(f"今天复习 {len(picks)} 道题，大约 {total} 分钟（你有 {minutes} 分钟）\n")
    print("编号  还记得  分钟  题名")
    for p in picks:
        print(f"{p.item.id:>4}  {p.recall:>5.0%}  {p.item.minutes:>4}  {p.item.name}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m srs", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default="srs.db", help="数据库文件，默认 srs.db")
    sub = p.add_subparsers(dest="command", required=True, metavar="命令")
    for name in ("demo", "new", "undo", "stats", "learn"):
        sub.add_parser(name)
    a = sub.add_parser("add")
    a.add_argument("name")
    a.add_argument("--minutes", type=int, default=20)
    a.add_argument("--topic", default="")
    a.add_argument("--url", default="")
    sub.add_parser("import").add_argument("path", type=Path)
    t = sub.add_parser("today")
    t.add_argument("--minutes", type=int, default=45)
    t.add_argument("--exam", type=date.fromisoformat)
    d = sub.add_parser("done")
    d.add_argument("id", type=int)
    d.add_argument("rating", type=int)
    d.add_argument("--took", type=int)
    sub.add_parser("web").add_argument("--port", type=int, default=8001)
    args = p.parse_args(argv)
    try:
        return run(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"出错了：{error}", file=sys.stderr)
        return 1


def run(a: argparse.Namespace) -> int:
    if a.command == "web":
        import uvicorn

        from .web import create_app

        print(f"打开浏览器：http://127.0.0.1:{a.port}    按 Ctrl+C 停止")
        uvicorn.run(create_app(a.db), host="127.0.0.1", port=a.port, log_level="warning")
        return 0
    if a.command == "demo" and Path(a.db).exists():
        raise ValueError(f"{a.db} 已经存在。换个名字（--db 名字.db），或者自己删掉它")
    store = Store(a.db)
    if a.command == "demo":
        from .demo import fill

        print(fill(store))
    elif a.command == "add":
        print("编号", store.add(a.name, a.minutes, a.topic, a.url))
    elif a.command == "import":
        print(store.import_table(a.path))
    elif a.command == "today":
        show_plan(store, a.minutes, a.exam)
    elif a.command == "new":
        for r in store.items()[1]:
            print(f"{r['id']:>4}  {r['minutes']:>3} 分钟  {r['name']}  {r['topic']}")
    elif a.command == "done":
        store.record(a.id, a.rating, took=a.took)
        print("已记录")
    elif a.command == "undo":
        print("删掉了最后一条记录：", store.undo())
    elif a.command == "stats":
        for k, v in store.stats().items():
            print(f"{k}：{v}")
    elif a.command == "learn":
        for k, v in store.learn().items():
            print(f"{k}：{v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
