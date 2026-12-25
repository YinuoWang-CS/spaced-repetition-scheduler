"""用 results/ 里的数字画 README 的两张图。运行：python scripts/make_figures.py"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "docs" / "images"
INK, SOFT, GRID, BLUE, ORANGE, GRAY = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#9a9a9a"
plt.rcParams.update({
    "font.sans-serif": ["PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"],
    "font.size": 12, "axes.unicode_minus": False, "axes.edgecolor": "#c2c2c2", "text.color": INK,
    "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "savefig.dpi": 200,
})


def read(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def clean(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def methods() -> None:
    """每种方法比“写死的间隔”多记得几个百分点，横线是 95% 范围。"""
    result = read("schedule_benchmark.json")
    rows = [
        ("上限：直接知道真实参数", "上限：直接告诉它学生的真实参数", GRAY),
        ("我的方法 + 个性化", "我的方法 + 个性化", BLUE),
        ("我的方法", "记忆模型 + 背包规划（我的方法）", BLUE),
        ("SM-2（以前的 Anki）", "SM-2（以前的 Anki）", GRAY),
        ("最快忘的先做", "记忆模型 + 最快忘的先做", GRAY),
        ("莱特纳盒子", "莱特纳盒子（每次翻倍）", GRAY),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for y, (_, key, color) in enumerate(reversed(rows)):
        r = result["结果"][key]
        low, high = (100 * x for x in r["95% 范围"])
        value = 100 * r["比写死的间隔多"]
        ax.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(value, y, "o", color=color, markersize=9)
        left = high < 0                                     # 数字不要压在 0 的竖线上
        ax.text(low - 0.12 if left else high + 0.12, y, f"{value:+.1f}".replace("-", "−"), va="center", ha="right" if left else "left",
                color=INK, fontweight="bold" if color == BLUE else "normal")
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_xlim(-1.2, 4.8)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("第 180 天，比“写死的间隔”多记得几个百分点（横线是 95% 范围）")
    ax.set_title(f"同样的复习时间，{result['学生']} 个模拟学生", loc="left", fontsize=13, pad=12)
    clean(ax)
    fig.tight_layout()
    fig.savefig(IMAGES / "methods.png")


def personal() -> None:
    """记录越多，个人参数估计得越准；没有先验时，记录少反而更差。"""
    r = read("memory_benchmark.json")["模拟的人"]
    rows = r["用自己的记录训练"]
    x = [v["用了几次复习"] for v in rows]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for key, label, color, place in (("没有先验", "只看自己的记录", ORANGE, (112, 16.9)),
                                     ("有先验", "自己的记录，加上 8,000 个真实用户的规律", BLUE, (100, 3.0))):
        y = [100 * v[key] for v in rows]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7)
        ax.text(*place, label, color=INK)
        ax.text(x[-1] + 7, y[-1], f"{y[-1]:.1f}", va="center", color=INK, fontweight="bold")
    default = 100 * r["默认参数"]
    ax.axhline(default, color=GRAY, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(x[-1] + 7, default + 1.0, f"所有人用默认参数 {default:.1f}", va="center", color=SOFT)
    ax.set_xlim(0, 400)
    ax.set_ylim(0, 21)
    ax.set_xticks(x)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("学习时用了几次复习记录")
    ax.set_title("估计的记忆和真实的记忆，平均差几个百分点（越低越好）", loc="left", fontsize=13, pad=12)
    clean(ax)
    fig.tight_layout()
    fig.savefig(IMAGES / "personal.png")


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    methods()
    personal()
    print("完成，放在", IMAGES)
