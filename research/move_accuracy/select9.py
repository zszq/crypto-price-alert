"""第九轮选参（PLAN.md 第九轮「选参」，只用选参期 24 个月）：单窗口与双窗口候选、写定的选参规则、PBO 与取舍前沿。

用法：select9.py   读 r9/grid_sel_<变体>[_atrpct].json 与 r9/refs.json，输出 r9/select9.json
"""

from __future__ import annotations

import itertools
import json
import math
import sys

import numpy as np
from common import ALL_MONTHS
from r8 import PERIODS, SEL, YEARS, days
from r9 import OUT9

MAIN, SECOND = "amp30_5", "late30_3"
COUNT_RANGE = (110.0, 274.0)
TIE = 0.005
FAST = ("L5F5", "L10F10")
SLOW = ("L20F20", "L30F30")
# 原候选族与「候选族补充」（ATR 占比）
FAMILIES = ("", "_atrpct")
REPORT = ("amp30_3", "amp15_3", "amp60_5", "late30_2", "late60_3", "disp30_2", "disp60_3")


def load_grid(period: str = "sel") -> tuple[list[str], dict[str, np.ndarray]]:
    """全部单窗口候选的按月数组：n 与各指标的分子、分母，形状（候选, 月份）。"""
    names, cols = [], {}
    for v, suffix in itertools.product(FAST + SLOW, FAMILIES):
        d = json.loads((OUT9 / f"grid_{period}_{v}{suffix}.json").read_text(encoding="utf-8"))
        assert d["months"] == PERIODS[period]
        for k, a in d["agg"].items():
            names.append(f"{v} {k}")
            for f, vals in a.items():
                cols.setdefault(f, []).append(vals)
    return names, {f: np.array(v, float) for f, v in cols.items()}


def parse(name: str) -> dict:
    v, a, b, c, pool, burst = name.split()
    return {"variant": v, "a": float(a), "b": float(b), "c": int(c), "pool": pool, "burst": burst}


def month_cols(months: list[str]) -> np.ndarray:
    return np.array([SEL.index(m) for m in months])


def main() -> None:
    names, g = load_grid()
    info = [parse(n) for n in names]
    # 双窗口：快 + 慢，合约池与成交暴增相同、慢窗口涨跌幅更高；各指标按月相加
    pairs = []
    groups: dict[tuple[str, str], tuple[list[int], list[int]]] = {}
    for i, x in enumerate(info):
        fast, slow = groups.setdefault((x["pool"], x["burst"]), ([], []))
        (fast if x["variant"] in FAST else slow).append(i)
    for fast, slow in groups.values():
        fa = np.array([info[i]["a"] for i in fast])
        sa = np.array([info[j]["a"] for j in slow])
        fi, sj = np.nonzero(sa[None, :] > fa[:, None])
        pairs += list(zip(np.array(fast)[fi].tolist(), np.array(slow)[sj].tolist(), strict=True))
    pi = np.array([p[0] for p in pairs])
    pj = np.array([p[1] for p in pairs])
    cand_names = names + [f"{names[i]} + {names[j]}" for i, j in pairs]
    windows = np.r_[np.ones(len(names)), np.full(len(pairs), 2)]
    cols = {f: np.vstack([v, v[pi] + v[pj]]) for f, v in g.items()}

    sel_days = days(SEL)
    per_day = cols["n"].sum(axis=1) / sel_days

    def rate(metric: str, months: list[str] | None = None) -> np.ndarray:
        k = month_cols(months) if months else slice(None)
        num = cols[metric][:, k].sum(axis=1)
        den = cols[f"{metric}_n"][:, k].sum(axis=1)
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)

    refs = json.loads((OUT9 / "refs.json").read_text(encoding="utf-8"))
    ref_keys = {"amp30_5": "amp30>=5", "late30_3": "late30>=3"}
    r8_year = [[refs["r8"]["years"][y][ref_keys[m]] for y in range(2)] for m in (MAIN, SECOND)]

    main_all, second_all = rate(MAIN), rate(SECOND)
    main_y = [rate(MAIN, y) for y in YEARS]
    second_y = [rate(SECOND, y) for y in YEARS]
    counted = (per_day >= COUNT_RANGE[0]) & (per_day <= COUNT_RANGE[1])
    beats = counted.copy()
    for y in range(2):
        beats &= (main_y[y] > r8_year[0][y]) & (second_y[y] > r8_year[1][y])
    eligible = np.flatnonzero(beats)

    selected = None
    if len(eligible):
        best = np.nanmax(main_all[eligible])
        tied = eligible[main_all[eligible] >= best - TIE]
        order = sorted(tied, key=lambda k: (-second_all[k], -per_day[k], windows[k]))
        selected = int(order[0])

    # PBO：条数约束内的全部候选，12 个两月块，按 big5
    blocks = [SEL[i : i + 2] for i in range(0, len(SEL), 2)]
    idx = np.flatnonzero(counted)
    perf = np.column_stack([rate(MAIN, b)[idx] for b in blocks])
    logits = []
    for ins in itertools.combinations(range(len(blocks)), len(blocks) // 2):
        outs = [k for k in range(len(blocks)) if k not in ins]
        best = int(np.nanargmax(np.nanmean(perf[:, list(ins)], axis=1)))
        oos = np.nanmean(perf[:, outs], axis=1)
        rank = (oos < oos[best]).sum() + 0.5 * ((oos == oos[best]).sum() - 1)
        w = (rank + 0.5) / len(idx)
        logits.append(math.log(w / (1 - w)))
    pbo = float(np.mean(np.array(logits) <= 0))

    def row(k: int) -> dict:
        out = {
            "name": cand_names[k],
            "per_day": round(float(per_day[k]), 1),
            MAIN: round(float(main_all[k]), 4),
            SECOND: round(float(second_all[k]), 4),
            f"{MAIN}_y": [round(float(main_y[y][k]), 4) for y in range(2)],
            f"{SECOND}_y": [round(float(second_y[y][k]), 4) for y in range(2)],
        }
        for m in REPORT:
            out[m] = round(float(rate(m)[k]), 4)
        return out

    # 取舍前沿（描述性）：每天条数分档，各档 big5 最高且两年都优于第八轮方案的一组
    frontier = []
    for lo, hi in ((20, 50), (50, 80), (80, 110), (110, 150), (150, 200), (200, 274), (274, 400), (400, 600)):
        m = np.ones(len(per_day), bool)
        for y in range(2):
            m &= (main_y[y] > r8_year[0][y]) & (second_y[y] > r8_year[1][y])
        m &= (per_day >= lo) & (per_day < hi)
        k = np.flatnonzero(m)
        if len(k):
            frontier.append({"range": [lo, hi], "count": int(len(k))} | row(int(k[np.nanargmax(main_all[k])])))
    top = eligible[np.argsort(-main_all[eligible])][:30] if len(eligible) else []
    # 描述性：只在原候选族（不加 ATR 占比）里按同样规则选，看新条件贡献多少
    base = [k for k in eligible if "atrpct" not in cand_names[k]]
    best_base = max(base, key=lambda k: main_all[k]) if base else None
    res = {
        "r8_years": {MAIN: r8_year[0], SECOND: r8_year[1]},
        "candidates": len(cand_names),
        "counted": int(counted.sum()),
        "eligible": int(len(eligible)),
        "selected": row(selected) if selected is not None else None,
        "pbo": pbo,
        "best_without_atrpct": row(int(best_base)) if best_base is not None else None,
        "top": [row(int(k)) for k in top],
        "frontier": frontier,
    }
    (OUT9 / "select9.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("candidates", res["candidates"], "counted", res["counted"], "eligible", res["eligible"], "pbo", pbo)
    print("selected", res["selected"])
    print("best_without_atrpct", res["best_without_atrpct"])
    for r in res["top"][:15]:
        print(" ", r["name"], r["per_day"], r[MAIN], r[SECOND], r[f"{MAIN}_y"], r[f"{SECOND}_y"])
    print("frontier")
    for r in frontier:
        print(" ", r["range"], r["count"], r["name"], r["per_day"], r[MAIN], r[SECOND])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    _ = ALL_MONTHS
    main()
