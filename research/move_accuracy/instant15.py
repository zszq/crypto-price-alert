"""第十五轮（PLAN.md 第十五轮）：瞬时异动备选只留 30 秒窗口时调长冷却，看重复少多少、遗漏多多少。

急动行情与抓到的口径、提醒的算法都沿用第十四轮（instant14）。

用法：instant15.py [期 ...]（默认 r9oos r12 oos），输出 r15/eval_<期>.json
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
from eval9 import summary
from instant14 import LONG_V, episodes, ok_atr, recall, window_alerts
from r8 import PERIODS, Params, Table, days
from r9 import OUT9

OUT15 = OUT9.parent / "r15"
COOLDOWNS = (30.0, 60.0, 90.0, 120.0, 180.0, 300.0)
STREAK_MIN, STREAK_TOLERANCE = 3, 30.0  # config/instant-alt.yaml 的连续提醒：3 条、容差 30 秒


def streaks(tab: Table, cooldown: float) -> int:
    """连续提醒条数的估计：同合约同方向、相邻间隔 ≤ 冷却 + 容差连成一串（反向提醒打断），每串第 3 条时追加 1 条。"""
    stems, ts, ds = tab["stem"].astype(str), tab["t"].astype(float), tab["dir"].astype(int)
    order = np.lexsort((ts, stems))
    count, run, prev = 0, 0, None
    for i in order:
        key = (stems[i], ds[i])
        if prev is not None and prev[0] == key and ts[i] - prev[1] <= cooldown + STREAK_TOLERANCE:
            run += 1
        else:
            run = 1
        if run == STREAK_MIN:
            count += 1
        prev = (key, ts[i])
    return count


def evaluate(period: str) -> dict:
    months = PERIODS[period]
    n_days = days(months)
    eps = episodes(months)
    res: dict = {"period": period, "months": months,
                 "episodes": {str(x): {"per_day": round(len(e["stem"]) / n_days, 1)} for x, e in eps.items()}}
    for cooldown in COOLDOWNS:
        tab, _ = window_alerts(LONG_V, Params(3.0, 1.0, 1, 15, cooldown, 0), months, ok_atr)
        s = summary(tab, n_days)
        res[f"cd{cooldown:g}"] = {k: s.get(k) for k in ("per_day", "big5", "late3", "amp30_med")} | {
            "streak_per_day": round(streaks(tab, cooldown) / n_days, 1)} | {
            f"x{x:g}": recall(e, [tab], n_days) for x, e in eps.items()}
        print(period, cooldown, json.dumps(res[f"cd{cooldown:g}"], ensure_ascii=False), flush=True)
    res["run_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    OUT15.mkdir(parents=True, exist_ok=True)
    (OUT15 / f"eval_{period}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for p in sys.argv[1:] or ["r9oos", "r12", "oos"]:
        evaluate(p)
