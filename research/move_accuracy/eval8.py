"""第八轮样本外（2026-10，只运行一次）：选中的一组、现行、随机基准按动能口径对比，判据见 PLAN.md 第八轮「目标修订」。

用法：eval8.py [oos|sup]   先跑 engine8.py 进程数 <月份...>
oos 输出 r8/eval8.json；sup（补充检验 2024-04~09）输出 r8/eval8_sup.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
from explore8 import random_table
from explore8b import back
from grid8 import COOLDOWN, TRADES
from r8 import (
    OUT,
    PERIODS,
    POOL,
    LeadIndex,
    Params,
    Table,
    alerts,
    big,
    chunks,
    days,
    dead,
    dump,
    first_go,
    load_chunk,
    load_current,
    month_mask,
    nanmean,
    save_current,
    side,
    table,
    touch_score,
)

REPS = 5000


def describe(tab: Table, n_days: float, lead: np.ndarray | None = None) -> dict:
    out = {
        "n": len(tab),
        "per_day": round(len(tab) / n_days, 1),
        "go10": round(nanmean(first_go(tab)), 4),
        "back10": round(nanmean(back(tab)), 4),
        "dead": round(nanmean(dead(tab)), 4),
        "big": round(nanmean(big(tab)), 4),
        "go05": round(nanmean(first_go(tab, 0.5)), 4),
        "D": round(nanmean(touch_score(tab["tu"], tab["td"])), 4),
        "side60": round(nanmean(side(tab, 60)), 4),
    }
    if lead is not None:
        ok = np.isfinite(lead)
        out["matched"] = round(float(ok.mean()), 3)
        out["lead_median"] = float(np.median(lead[ok])) if ok.any() else None
        out["lead_ge5"] = round(float((lead[ok] >= 5).mean()), 3) if ok.any() else None
    if "dir" in tab.cols:
        for d, label in ((1, "up"), (-1, "down")):
            sub = tab.take(tab["dir"] == d)
            out[f"go10_{label}"] = round(nanmean(first_go(sub)), 4)
            out[f"n_{label}"] = len(sub)
    return out


def by_day(tab: Table, values: np.ndarray, day_index: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """每天的分子、分母（比值按天块重抽后再相除）。"""
    num, den = np.zeros(len(day_index)), np.zeros(len(day_index))
    d = np.array([day_index[int(x)] for x in np.floor(tab["t"] / 86400)])
    ok = np.isfinite(values)
    np.add.at(num, d[ok], values[ok])
    np.add.at(den, d[ok], 1)
    return num, den


def bootstrap(a: tuple, b: tuple, seed: int) -> list[float]:
    """a − b 的天块自助法 95% 区间。"""
    rng = np.random.default_rng(seed)
    n = len(a[0])
    diffs = []
    for _ in range(REPS):
        k = rng.integers(0, n, n)
        diffs.append(a[0][k].sum() / a[1][k].sum() - b[0][k].sum() / b[1][k].sum())
    return [round(float(x), 4) for x in np.quantile(diffs, [0.025, 0.975])]


def main(period: str = "oos") -> None:
    months = PERIODS[period]
    grid = json.loads((OUT / "grid8.json").read_text(encoding="utf-8"))
    selected = grid["selected"]
    name, a, b, c = selected.split()
    p = Params(float(a), float(b), int(c), TRADES, COOLDOWN, POOL)
    save_current(period)
    cur = load_current(period)
    parts = []
    for files in chunks(name, months):
        rows = load_chunk(name, months, files)
        parts.append(table(rows, alerts(rows, p), name))
    cand = Table.concat(parts)
    rnd = random_table(months)
    n_days = days(months)
    lead = LeadIndex(cur).lead(cand)

    all_days = sorted({int(x) for x in np.floor(np.r_[cur["t"], cand["t"]] / 86400)})
    day_index = {d: i for i, d in enumerate(all_days)}
    go_c, go_k = by_day(cand, first_go(cand), day_index), by_day(cur, first_go(cur), day_index)
    dd_c, dd_k = by_day(cand, dead(cand), day_index), by_day(cur, dead(cur), day_index)
    res = {
        "selected": selected,
        "candidate": describe(cand, n_days, lead),
        "current": describe(cur, n_days),
        "random": {k: v for k, v in describe(rnd, n_days).items() if k in ("n", "go10", "back10", "dead", "big", "D")},
        "go10_vs_current_ci": bootstrap(go_c, go_k, 1),
        "dead_vs_current_ci": bootstrap(dd_c, dd_k, 2),
    }
    cand_d, cur_d, rnd_d = res["candidate"], res["current"], res["random"]
    res["criteria"] = {
        "1 go10 高于现行（区间下限 > 0）": res["go10_vs_current_ci"][0] > 0,
        "2 dead 低于现行（区间上限 < 0）": res["dead_vs_current_ci"][1] < 0,
        "3 go10 高于随机": cand_d["go10"] > rnd_d["go10"],
        "4 不晚于现行（领先中位数 ≥ 0）": cand_d["lead_median"] is not None and cand_d["lead_median"] >= 0,
        "5 PBO < 0.5（选参期）": grid["pbo"] is not None and grid["pbo"] < 0.5,
    }
    res["count_ratio"] = round(cand_d["per_day"] / cur_d["per_day"], 3)
    if len(months) > 1:
        res["monthly"] = {}
        for m in months:
            mc, mk = month_mask(cand, [m]), month_mask(cur, [m])
            res["monthly"][m] = {
                "per_day": [round(mc.sum() / days([m]), 1), round(mk.sum() / days([m]), 1)],
                "go10": [round(nanmean(first_go(cand.take(mc))), 4), round(nanmean(first_go(cur.take(mk))), 4)],
                "dead": [round(nanmean(dead(cand.take(mc))), 4), round(nanmean(dead(cur.take(mk))), 4)],
            }
    dump("eval8.json" if period == "oos" else f"eval8_{period}.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:2])
