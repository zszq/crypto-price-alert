"""第八轮「只看大波动」验证（PLAN.md 同名一节，2022-10 ~ 2023-03，只运行一次）：
grid8b 选中的一组对现行、5 秒方案、随机基准。

用法：eval8b.py   先跑 grid8b.py、engine8.py 进程数 202210 ... 202303 与 verify8.py --short=...；输出 r8/eval8_big.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
from eval8 import bootstrap, by_day, describe
from eval8v import caught, run
from explore8 import random_table
from grid8 import COOLDOWN, TRADES
from r8 import (
    OUT,
    PERIODS,
    POOL,
    LeadIndex,
    Params,
    big,
    days,
    dead,
    dump,
    load_current,
    month_mask,
    nanmean,
    save_current,
)
from recall8 import episodes

PERIOD = "big"
FAST5 = ("L5F5", Params(1.6, 1.0, 1, TRADES, COOLDOWN, POOL))


def main() -> None:
    months = PERIODS[PERIOD]
    n_days = days(months)
    grid = json.loads((OUT / "grid8b.json").read_text(encoding="utf-8"))
    name, a, b, c = grid["selected"].split()
    cand = run(name, Params(float(a), float(b), int(c), TRADES, COOLDOWN, POOL), months)
    fast = run(*FAST5, months)
    save_current(PERIOD)
    cur = load_current(PERIOD)
    rnd = random_table(months)

    all_days = sorted({int(x) for x in np.floor(np.r_[cur["t"], cand["t"], fast["t"]] / 86400)})
    day_index = {d: i for i, d in enumerate(all_days)}

    def ci(x, y, fn, seed):
        return bootstrap(by_day(x, fn(x), day_index), by_day(y, fn(y), day_index), seed)

    lead = LeadIndex(cur)
    eps = episodes(cur)
    res = {
        "selected": grid["selected"],
        "candidate": describe(cand, n_days, lead.lead(cand)),
        "fast5": describe(fast, n_days, lead.lead(fast)),
        "current": describe(cur, n_days),
        "random": {k: v for k, v in describe(rnd, n_days).items() if k in ("n", "go10", "back10", "dead", "big", "D")},
        "dead_vs_current_ci": ci(cand, cur, dead, 1),
        "big_vs_current_ci": ci(cand, cur, big, 2),
        "dead_vs_fast5_ci": ci(cand, fast, dead, 3),
        "episodes2_per_day": round(float((eps["size"] >= 2).sum()) / n_days, 1),
        "recall_candidate": caught(eps, cand, {}, n_days),
        "recall_fast5": caught(eps, fast, {}, n_days),
    }
    k, r, cd = res["current"], res["random"], res["candidate"]
    res["criteria"] = {
        "1 dead 低于现行（区间上限 < 0）": res["dead_vs_current_ci"][1] < 0,
        "2 big 高于现行（区间下限 > 0）": res["big_vs_current_ci"][0] > 0,
        "3 dead 低于 5 秒方案（区间上限 < 0）": res["dead_vs_fast5_ci"][1] < 0,
        "4 big 高于随机": cd["big"] > r["big"],
        "5 条数 ≤ 现行的 1/2": cd["per_day"] <= k["per_day"] / 2,
        "6 PBO < 0.5（选参期）": grid["pbo"] is not None and grid["pbo"] < 0.5,
    }
    res["monthly"] = {}
    for m in months:
        masks = [month_mask(t, [m]) for t in (cand, fast, cur)]
        tabs = [t.take(mk) for t, mk in zip((cand, fast, cur), masks, strict=True)]
        res["monthly"][m] = {
            "per_day": [round(mk.sum() / days([m]), 1) for mk in masks],
            "dead": [round(nanmean(dead(t)), 4) for t in tabs],
            "big": [round(nanmean(big(t)), 4) for t in tabs],
        }
    dump(f"eval8_{PERIOD}.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
