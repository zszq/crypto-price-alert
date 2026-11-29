"""第八轮慢窗口取舍曲线（PLAN.md 第八轮「慢窗口取舍曲线」，只用选参期 24 个月，描述性、不选参）。

快窗口固定为选中的一组，再加一个慢窗口（检测器的 long_window），看条数与大行情抓到比例怎么换。
用法：curve8.py   输出 r8/curve8.json（每组指标与帕累托前沿）
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
from grid8 import COOLDOWN, TRADES
from r8 import (
    POOL,
    SEL,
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
    nanmean,
    short_name,
    table,
)
from recall8 import GAP, episodes
from sim import Simulator

SLOW_WINDOWS = (10, 20, 30)
CHANGES = (2.0, 2.5, 3.0, 4.0)
ATRS = (1.5, 2.0, 3.0)
CONFIRMS = (1, 2, 3)
SIZES = (2.0, 3.0, 5.0)
SCALE = 1e10  # 合约-方向编号 × SCALE + 时间，一次 searchsorted 查同合约同方向（时间约 1.7e9，留足间隔）


def keyed(tab: Table, ids: dict[str, int]) -> np.ndarray:
    keys = np.char.add(tab["stem"].astype(str), np.where(tab["dir"] > 0, "+", "-"))
    # 慢窗口可能报到快窗口与现行都没报过的合约-方向，按需编号
    return np.array([ids.setdefault(k, len(ids)) for k in keys], np.float64) * SCALE


def first_in(ref: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """ref（已排序）中落在 [lo, hi] 的第一个值，没有为 NaN；lo/hi 已带合约-方向编号。"""
    j = np.searchsorted(ref, lo)
    ok = j < len(ref)
    out = np.full(len(lo), np.nan)
    v = ref[np.minimum(j, len(ref) - 1)] if len(ref) else np.zeros(len(lo))
    ok &= v <= hi
    out[ok] = v[ok]
    return out


def main() -> None:
    cur = load_current("sel")
    n_days = days(SEL)
    eps = episodes(cur)
    p_fast = Params(1.6, 1.0, 1, TRADES, COOLDOWN, POOL)
    fast_parts = []
    for files in chunks(short_name(5), SEL):
        rows = load_chunk(short_name(5), SEL, files)
        fast_parts.append(table(rows, alerts(rows, p_fast), short_name(5)))
    fast = Table.concat(fast_parts)

    stems = np.unique(np.r_[eps["key"], np.char.add(fast["stem"].astype(str), np.where(fast["dir"] > 0, "+", "-"))])
    ids = {k: i for i, k in enumerate(stems)}
    ep_base = np.array([ids[k] for k in eps["key"]], np.float64) * SCALE
    ep_lo, ep_hi = ep_base + eps["start"] - GAP, ep_base + eps["end"] + GAP
    fast_key = keyed(fast, ids) + fast["t"]
    fast_sorted = np.sort(fast_key)

    def describe(slow: Table | None) -> dict:
        if slow is not None and not slow.cols:
            slow = None
        tab = fast if slow is None else Table.concat([fast, slow])
        ref = fast_sorted if slow is None else np.sort(np.r_[fast_key, keyed(slow, ids) + slow["t"]])
        first = first_in(ref, ep_lo, ep_hi)
        lag = first - ep_base - eps["start"]
        hit = np.isfinite(first)
        out = {"per_day": round(len(tab) / n_days, 1), "go10": round(nanmean(first_go(tab)), 4),
               "dead": round(nanmean(dead(tab)), 4), "big": round(nanmean(big(tab)), 4)}
        if slow is not None and len(slow):
            base = keyed(slow, ids)
            near = first_in(fast_sorted, base + slow["t"] - GAP, base + slow["t"] + GAP)
            out["slow_per_day"] = round(len(slow) / n_days, 1)
            out["new_per_day"] = round(float(np.isnan(near).sum()) / n_days, 1)
            out["slow_go10"] = round(nanmean(first_go(slow)), 4)
        for s in SIZES:
            m = eps["size"] >= s
            out[f"caught{s:g}"] = round(float(hit[m].mean()), 3)
        m = (eps["size"] >= 2.0) & hit
        out["lag2_median"] = round(float(np.median(lag[m])), 1)
        return out

    res = {"episodes2_per_day": round(float((eps["size"] >= 2).sum()) / n_days, 1),
           "current": {"per_day": round(len(cur) / n_days, 1), "go10": round(nanmean(first_go(cur)), 4),
                       "dead": round(nanmean(dead(cur)), 4)},
           "fast_only": describe(None), "candidates": {}}
    print("fast_only", res["fast_only"], flush=True)
    grid = list(itertools.product(CHANGES, ATRS, CONFIRMS))
    for n in SLOW_WINDOWS:
        name = short_name(n)
        parts: dict[tuple, list[Table]] = {g: [] for g in grid}
        for files in chunks(name, SEL):
            rows = load_chunk(name, SEL, files)
            sim = Simulator(rows)
            for a, b, c in grid:
                if c > n:
                    continue
                idx = alerts(rows, Params(a, b, c, TRADES, COOLDOWN, POOL), sim=sim)
                parts[(a, b, c)].append(table(rows, idx, name))
        for (a, b, c), p in parts.items():
            key = f"L{n} {a} {b} {c}"
            res["candidates"][key] = describe(Table.concat(p))
            print(key, res["candidates"][key], flush=True)

    # 帕累托前沿：条数更少或相同、≥ 2% 抓到比例更高或相同的组存在就去掉
    pts = sorted(res["candidates"].items(), key=lambda kv: (kv[1]["per_day"], -kv[1]["caught2"]))
    front, best = [], -1.0
    for k, v in pts:
        if v["caught2"] > best:
            front.append(k)
            best = v["caught2"]
    res["pareto"] = front
    dump("curve8.json", res)
    print("pareto")
    for k in front:
        print(k, res["candidates"][k])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
