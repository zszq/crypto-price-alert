"""第八轮选参（PLAN.md 第八轮「候选族」「选参」，只用选参期 24 个月）：
按检测器口径重算候选族，逐月汇总动能指标，选参并算 PBO。

用法：grid8.py   输出 r8/grid8.json（逐组逐月汇总、选中的一组、PBO）
"""

from __future__ import annotations

import itertools
import math
import sys

import numpy as np
from common import ALL_MONTHS
from r8 import (
    POOL,
    SEL,
    SHORTS,
    YEARS,
    LeadIndex,
    Params,
    Table,
    alerts,
    chunks,
    dead,
    dump,
    first_go,
    load_chunk,
    load_current,
    short_name,
    table,
)
from sim import Simulator, month_days

CHANGES = (1.0, 1.3, 1.6, 2.0, 2.5, 3.0)
ATRS = (1.0, 1.5, 2.0)
CONFIRMS = (1, 2)
TRADES, COOLDOWN = 15, 30.0
COUNT_RANGE = (110.0, 183.0)
BLOCKS = [SEL[i : i + 2] for i in range(0, len(SEL), 2)]


def monthly(tab: Table) -> dict[str, list[float]]:
    """逐月的条数与 go10 / dead 的分子分母，选参、两年对比、CSCV 都从这里汇总。"""
    go, dd = first_go(tab), dead(tab)
    out = {"n": [], "go": [], "go_n": [], "dead": [], "dead_n": []}
    for m in SEL:
        k = tab["month"] == ALL_MONTHS.index(m) if len(tab) else np.zeros(0, bool)
        out["n"].append(int(k.sum()))
        out["go"].append(float(np.nansum(go[k])))
        out["go_n"].append(int(np.isfinite(go[k]).sum()))
        out["dead"].append(float(np.nansum(dd[k])))
        out["dead_n"].append(int(np.isfinite(dd[k]).sum()))
    return out


def rate(agg: dict, key: str, months: list[str]) -> float:
    idx = [SEL.index(m) for m in months]
    num = sum(agg[key][i] for i in idx)
    den = sum(agg[f"{key}_n"][i] for i in idx)
    return num / den if den else float("nan")


def per_day(agg: dict, months: list[str]) -> float:
    return sum(agg["n"][SEL.index(m)] for m in months) / sum(month_days(m) for m in months)


def pbo(names: list[str], aggs: dict[str, dict]) -> float:
    """CSCV：12 块对半分，样本内 go10 最好的一组在样本外的相对排名落在中位以下的比例。"""
    perf = np.array([[rate(aggs[n], "go", b) for b in BLOCKS] for n in names])
    logits = []
    for ins in itertools.combinations(range(len(BLOCKS)), len(BLOCKS) // 2):
        outs = [i for i in range(len(BLOCKS)) if i not in ins]
        best = int(np.argmax(perf[:, list(ins)].mean(axis=1)))
        oos = perf[:, outs].mean(axis=1)
        rank = (oos < oos[best]).sum() + 0.5 * ((oos == oos[best]).sum() - 1)
        w = (rank + 0.5) / len(names)
        logits.append(math.log(w / (1 - w)))
    return float(np.mean(np.array(logits) <= 0))


def main() -> None:
    cur = load_current("sel")
    lead_index = LeadIndex(cur)
    aggs: dict[str, dict] = {"current": monthly(cur)}
    leads: dict[str, float] = {}
    grid = list(itertools.product(CHANGES, ATRS, CONFIRMS))
    for n in SHORTS:
        name = short_name(n)
        parts: dict[tuple, list[Table]] = {g: [] for g in grid}
        for files in chunks(name, SEL):
            rows = load_chunk(name, SEL, files)
            sim = Simulator(rows)
            for a, b, c in grid:
                idx = alerts(rows, Params(a, b, c, TRADES, COOLDOWN, POOL), sim=sim)
                parts[(a, b, c)].append(table(rows, idx, name))
        for (a, b, c), p in parts.items():
            tab = Table.concat(p)
            key = f"{name} {a} {b} {c}"
            aggs[key] = monthly(tab)
            lead = lead_index.lead(tab) if len(tab) else np.zeros(0)
            ok = np.isfinite(lead)
            leads[key] = float(np.median(lead[ok])) if ok.any() else float("nan")
            print(key, round(per_day(aggs[key], SEL), 1), round(rate(aggs[key], "go", SEL), 4),
                  round(rate(aggs[key], "dead", SEL), 4), leads[key], flush=True)

    cur_agg = aggs["current"]
    summary, eligible, counted = {}, [], []
    for key, agg in aggs.items():
        if key == "current":
            continue
        row = {
            "per_day": round(per_day(agg, SEL), 1),
            "go10": round(rate(agg, "go", SEL), 4),
            "dead": round(rate(agg, "dead", SEL), 4),
            "go10_y": [round(rate(agg, "go", y), 4) for y in YEARS],
            "dead_y": [round(rate(agg, "dead", y), 4) for y in YEARS],
            "lead_median": leads[key],
        }
        summary[key] = row
        in_count = COUNT_RANGE[0] <= row["per_day"] <= COUNT_RANGE[1]
        if in_count:
            counted.append(key)
        better = all(rate(agg, "go", y) > rate(cur_agg, "go", y) and rate(agg, "dead", y) < rate(cur_agg, "dead", y)
                     for y in YEARS)
        if in_count and better and row["lead_median"] >= 0:
            eligible.append(key)
    eligible.sort(key=lambda k: (summary[k]["go10"], summary[k]["per_day"]), reverse=True)
    res = {
        "current": {"per_day": round(per_day(cur_agg, SEL), 1), "go10": round(rate(cur_agg, "go", SEL), 4),
                    "dead": round(rate(cur_agg, "dead", SEL), 4),
                    "go10_y": [round(rate(cur_agg, "go", y), 4) for y in YEARS],
                    "dead_y": [round(rate(cur_agg, "dead", y), 4) for y in YEARS]},
        "candidates": summary,
        "monthly": aggs,
        "counted": counted,
        "eligible": eligible,
        "selected": eligible[0] if eligible else None,
        "pbo": pbo(counted, aggs) if len(counted) > 1 else None,
    }
    dump("grid8.json", res)
    print("current", res["current"])
    print("counted", len(counted), "eligible", len(eligible), "pbo", res["pbo"])
    for k in eligible[:10]:
        print(k, summary[k])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
