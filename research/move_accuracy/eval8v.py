"""第八轮慢窗口验证（PLAN.md「慢窗口验证」，2023-04 ~ 09，只运行一次）：快窗口 + 30 秒慢窗口对现行、只快窗口、随机基准。

用法：eval8v.py   先跑 engine8.py 进程数 202304 ... 202309（带 L30F5）与 verify8.py --slow；输出 r8/eval8_valid.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
from curve8 import first_in, keyed
from eval8 import bootstrap, by_day, describe
from explore8 import random_table
from grid8 import COOLDOWN, TRADES
from r8 import (
    PERIODS,
    POOL,
    LeadIndex,
    Params,
    Table,
    alerts,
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
    table,
)
from recall8 import GAP, episodes

PERIOD = "valid"
FAST = ("L5F5", Params(1.6, 1.0, 1, TRADES, COOLDOWN, POOL))
SLOW = ("L30F5", Params(2.5, 1.5, 2, TRADES, COOLDOWN, POOL))
# 选参期曲线用的近似（补齐上限 30 秒），只用来报告与检测器口径差多少
SLOW_APPROX = ("L30F30", SLOW[1])
SIZES = (2.0, 3.0, 5.0)


def run(name: str, p: Params, months: list[str]) -> Table:
    parts = []
    for files in chunks(name, months):
        rows = load_chunk(name, months, files)
        parts.append(table(rows, alerts(rows, p), name))
    return Table.concat(parts)


def caught(eps: dict, tab: Table, ids: dict, n_days: float) -> dict:
    base = np.array([ids.setdefault(k, len(ids)) for k in eps["key"]], np.float64) * 1e10
    ref = np.sort(keyed(tab, ids) + tab["t"])
    first = first_in(ref, base + eps["start"] - GAP, base + eps["end"] + GAP)
    hit = np.isfinite(first)
    lag = first - base - eps["start"]
    out = {}
    for s in SIZES:
        m = eps["size"] >= s
        out[f"caught{s:g}"] = round(float(hit[m].mean()), 3)
        out[f"missed{s:g}_per_day"] = round(float((m & ~hit).sum()) / n_days, 1)
    m = (eps["size"] >= 2) & hit
    out["lag2_median"] = round(float(np.median(lag[m])), 1)
    return out


def main() -> None:
    months = PERIODS[PERIOD]
    n_days = days(months)
    save_current(PERIOD)
    cur = load_current(PERIOD)
    fast, slow, approx = run(*FAST, months), run(*SLOW, months), run(*SLOW_APPROX, months)
    combo = Table.concat([fast, slow])
    rnd = random_table(months)
    lead = LeadIndex(cur).lead(combo)

    all_days = sorted({int(x) for x in np.floor(np.r_[cur["t"], combo["t"]] / 86400)})
    day_index = {d: i for i, d in enumerate(all_days)}
    eps = episodes(cur)
    ids: dict[str, int] = {}
    go_c, go_k = by_day(combo, first_go(combo), day_index), by_day(cur, first_go(cur), day_index)
    dd_c, dd_k = by_day(combo, dead(combo), day_index), by_day(cur, dead(cur), day_index)
    res = {
        "combo": describe(combo, n_days, lead),
        "fast": describe(fast, n_days),
        "slow": describe(slow, n_days),
        "current": describe(cur, n_days),
        "random": {k: v for k, v in describe(rnd, n_days).items() if k in ("n", "go10", "back10", "dead", "big", "D")},
        "go10_vs_current_ci": bootstrap(go_c, go_k, 1),
        "dead_vs_current_ci": bootstrap(dd_c, dd_k, 2),
        "episodes2_per_day": round(float((eps["size"] >= 2).sum()) / n_days, 1),
        "recall_combo": caught(eps, combo, ids, n_days),
        "recall_fast": caught(eps, fast, ids, n_days),
    }
    # 慢窗口里与快窗口同一段行情（±120 秒内同向）的条数
    base = keyed(slow, ids)
    near = first_in(np.sort(keyed(fast, ids) + fast["t"]), base + slow["t"] - GAP, base + slow["t"] + GAP)
    res["slow_new_per_day"] = round(float(np.isnan(near).sum()) / n_days, 1)
    # 检测器口径（F5）与曲线近似（F30）的慢窗口提醒差多少：按（合约, 方向, 秒）比较
    def keys(t: Table) -> set:
        return set(zip(t["stem"].astype(str), t["dir"].tolist(), np.floor(t["t"]).astype(int).tolist(), strict=True))

    a, b = keys(slow), keys(approx)
    res["slow_f5_vs_f30"] = {"f5_per_day": round(len(a) / n_days, 1), "f30_per_day": round(len(b) / n_days, 1),
                             "same_share": round(len(a & b) / max(len(a | b), 1), 4)}

    c, k, r, sl = res["combo"], res["current"], res["random"], res["slow"]
    gain = res["recall_combo"]["caught2"] - res["recall_fast"]["caught2"]
    res["criteria"] = {
        "1 go10 高于现行（区间下限 > 0）": res["go10_vs_current_ci"][0] > 0,
        "2 dead 低于现行（区间上限 < 0）": res["dead_vs_current_ci"][1] < 0,
        "3 go10 高于随机": c["go10"] > r["go10"],
        "4 慢窗口提醒 go10 高于现行、dead 低于现行": sl["go10"] > k["go10"] and sl["dead"] < k["dead"],
        "5 ≥2% 抓到比例比只快窗口高 ≥ 8 个百分点": gain >= 0.08,
        "6 条数 ≤ 现行的 1/2": c["per_day"] <= k["per_day"] / 2,
        "7 领先中位数 ≥ 0": c["lead_median"] is not None and c["lead_median"] >= 0,
    }
    res["caught2_gain"] = round(gain, 3)
    res["monthly"] = {}
    for m in months:
        mc, mk = month_mask(combo, [m]), month_mask(cur, [m])
        res["monthly"][m] = {
            "per_day": [round(mc.sum() / days([m]), 1), round(mk.sum() / days([m]), 1)],
            "go10": [round(nanmean(first_go(combo.take(mc))), 4), round(nanmean(first_go(cur.take(mk))), 4)],
            "dead": [round(nanmean(dead(combo.take(mc))), 4), round(nanmean(dead(cur.take(mk))), 4)],
        }
    dump(f"eval8_{PERIOD}.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
