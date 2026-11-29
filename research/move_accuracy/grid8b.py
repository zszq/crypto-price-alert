"""第八轮「只看大波动」选参（PLAN.md 同名一节，只用选参期 24 个月）：候选族同 grid8，主指标 dead、第二指标 big。

用法：grid8b.py   输出 r8/grid8b.json（逐组汇总、选中的一组、PBO）
"""

from __future__ import annotations

import itertools
import math
import sys

import numpy as np
from common import ALL_MONTHS
from grid8 import ATRS, BLOCKS, CHANGES, CONFIRMS, COOLDOWN, COUNT_RANGE, TRADES, per_day, rate
from r8 import (
    POOL,
    SEL,
    SHORTS,
    YEARS,
    LeadIndex,
    Params,
    Table,
    alerts,
    big,
    chunks,
    dead,
    dump,
    first_go,
    load_chunk,
    load_current,
    short_name,
    table,
)
from sim import Simulator

TIE = 0.0001


def monthly(tab: Table) -> dict[str, list[float]]:
    vals = {"dead": dead(tab), "big": big(tab), "go": first_go(tab)} if len(tab) else {}
    out = {"n": []} | {k: [] for key in ("dead", "big", "go") for k in (key, f"{key}_n")}
    for m in SEL:
        k = tab["month"] == ALL_MONTHS.index(m) if len(tab) else np.zeros(0, bool)
        out["n"].append(int(k.sum()))
        for key in ("dead", "big", "go"):
            v = vals[key][k] if vals else np.zeros(0)
            out[key].append(float(np.nansum(v)))
            out[f"{key}_n"].append(int(np.isfinite(v).sum()))
    return out


def pbo(names: list[str], aggs: dict[str, dict]) -> float:
    """CSCV：12 块对半分，样本内 dead 最低的一组在样本外的相对排名落在中位以下的比例。"""
    perf = -np.array([[rate(aggs[n], "dead", b) for b in BLOCKS] for n in names])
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
            print(key, round(per_day(aggs[key], SEL), 1), round(rate(aggs[key], "dead", SEL), 4),
                  round(rate(aggs[key], "big", SEL), 4), flush=True)

    def row(agg: dict) -> dict:
        return {
            "per_day": round(per_day(agg, SEL), 1),
            "dead": round(rate(agg, "dead", SEL), 5),
            "big": round(rate(agg, "big", SEL), 4),
            "go10": round(rate(agg, "go", SEL), 4),
            "dead_y": [round(rate(agg, "dead", y), 5) for y in YEARS],
            "big_y": [round(rate(agg, "big", y), 4) for y in YEARS],
        }

    cur_agg = aggs["current"]
    summary, eligible, counted = {}, [], []
    for key, agg in aggs.items():
        if key == "current":
            continue
        summary[key] = row(agg) | {"lead_median": leads[key]}
        if not COUNT_RANGE[0] <= summary[key]["per_day"] <= COUNT_RANGE[1]:
            continue
        counted.append(key)
        if all(rate(agg, "dead", y) < rate(cur_agg, "dead", y) and rate(agg, "big", y) > rate(cur_agg, "big", y)
               for y in YEARS):
            eligible.append(key)
    eligible.sort(key=lambda k: summary[k]["dead"])
    selected = None
    if eligible:
        low = summary[eligible[0]]["dead"]
        tied = [k for k in eligible if summary[k]["dead"] - low <= TIE]
        selected = max(tied, key=lambda k: summary[k]["big"])
    res = {
        "current": row(cur_agg),
        "candidates": summary,
        "monthly": aggs,
        "counted": counted,
        "eligible": eligible,
        "selected": selected,
        "pbo": pbo(counted, aggs) if len(counted) > 1 else None,
    }
    dump("grid8b.json", res)
    print("current", res["current"])
    print("counted", len(counted), "eligible", len(eligible), "selected", selected, "pbo", res["pbo"])
    for k in eligible[:10]:
        print(k, summary[k])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
