"""第八轮补充（用户问「条数少了很多，是不是错过很多行情」）：以现行提醒为参照，看选中的一组漏掉多少段行情。

现行提醒同一段行情会连报多条（冷却 30 秒），先按（合约, 方向）相邻间隔 ≤ GAP 秒合并成一段；
一段里任一条提醒 180 秒内顺向最大涨跌幅（mfe）作为这段行情的大小。
选中的一组在 [段首 − GAP, 段尾 + GAP] 内有同合约同方向的提醒算抓到。描述性统计，不是判据。

用法：recall8.py [oos|sup]   输出 r8/recall8_{period}.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
from grid8 import COOLDOWN, TRADES
from r8 import (
    OUT,
    PERIODS,
    POOL,
    Params,
    Table,
    alerts,
    chunks,
    days,
    dump,
    first_go,
    load_chunk,
    load_current,
    table,
)

GAP = 120
SIZES = (0.0, 1.0, 2.0, 3.0, 5.0)


def episodes(cur: Table) -> dict[str, np.ndarray]:
    keys = np.char.add(cur["stem"].astype(str), np.where(cur["dir"] > 0, "+", "-"))
    order = np.lexsort((cur["t"], keys))
    keys, t = keys[order], cur["t"][order]
    mfe = cur["mfe"][order, 1]
    go = first_go(cur.take(order))
    chg = cur["chg"][order]
    new = np.r_[True, (keys[1:] != keys[:-1]) | (np.diff(t) > GAP)]
    ep = np.cumsum(new) - 1
    n = ep[-1] + 1
    start = t[new]
    end = np.full(n, -np.inf)
    np.maximum.at(end, ep, t)
    size = np.full(n, -np.inf)
    np.maximum.at(size, ep, np.nan_to_num(mfe, nan=-np.inf))
    follow = np.zeros(n)
    np.maximum.at(follow, ep, np.nan_to_num(go, nan=0))
    count = np.bincount(ep, minlength=n)
    return {"key": keys[new], "start": start, "end": end, "size": size, "go": follow, "count": count,
            "chg": chg[new]}


def coverage(eps: dict, cand: Table) -> np.ndarray:
    """抓到时返回选中一组第一条提醒相对段首的秒数（负数 = 比现行这段的第一条早），没抓到为 NaN。"""
    keys = np.char.add(cand["stem"].astype(str), np.where(cand["dir"] > 0, "+", "-"))
    times: dict[str, np.ndarray] = {}
    order = np.lexsort((cand["t"], keys))
    k, t = keys[order], cand["t"][order]
    cuts = np.flatnonzero(np.r_[True, k[1:] != k[:-1], True])
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        times[k[a]] = t[a:b]
    out = np.full(len(eps["key"]), np.nan)
    for i, (key, s, e) in enumerate(zip(eps["key"], eps["start"], eps["end"], strict=True)):
        ts = times.get(key)
        if ts is None:
            continue
        j = np.searchsorted(ts, s - GAP)
        if j < len(ts) and ts[j] <= e + GAP:
            out[i] = ts[j] - s
    return out


def main(period: str = "oos") -> None:
    months = PERIODS[period]
    grid = json.loads((OUT / "grid8.json").read_text(encoding="utf-8"))
    name, a, b, c = grid["selected"].split()
    p = Params(float(a), float(b), int(c), TRADES, COOLDOWN, POOL)
    cur = load_current(period)
    parts = []
    for files in chunks(name, months):
        rows = load_chunk(name, months, files)
        parts.append(table(rows, alerts(rows, p), name))
    cand = Table.concat(parts)
    n_days = days(months)
    eps = episodes(cur)
    lag = coverage(eps, cand)
    hit = np.isfinite(lag)
    res = {"period": period, "days": n_days, "current_alerts_per_day": round(len(cur) / n_days, 1),
           "candidate_per_day": round(len(cand) / n_days, 1), "episodes_per_day": round(len(hit) / n_days, 1),
           "alerts_per_episode": round(float(eps["count"].mean()), 2), "by_size": {}}
    for s in SIZES:
        m = eps["size"] >= s
        lg = lag[m & hit]
        res["by_size"][f"mfe>={s}"] = {
            "per_day": round(m.sum() / n_days, 1),
            "caught": round(float(hit[m].mean()), 3) if m.any() else None,
            "missed_per_day": round((m & ~hit).sum() / n_days, 1),
            "lag_median": round(float(np.median(lg)), 1) if len(lg) else None,
            "earlier_share": round(float((lg < 0).mean()), 3) if len(lg) else None,
        }
    m = eps["go"] > 0
    res["followable"] = {"per_day": round(m.sum() / n_days, 1), "caught": round(float(hit[m].mean()), 3),
                         "missed_per_day": round((m & ~hit).sum() / n_days, 1)}
    # 漏掉的段是不是慢涨慢跌：段首那条现行提醒 30 秒窗口的涨跌幅
    big = eps["size"] >= 2.0
    res["first_chg_median"] = {
        "caught": round(float(np.median(np.abs(eps["chg"][big & hit]))), 2) if (big & hit).any() else None,
        "missed": round(float(np.median(np.abs(eps["chg"][big & ~hit]))), 2) if (big & ~hit).any() else None,
    }
    dump(f"recall8_{period}.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:2])
