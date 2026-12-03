"""第十六轮（PLAN.md 第十六轮）：瞬时异动备选只留 30 秒窗口，冷却内价格比上次提醒再走远够步长照报。

在 sim.scan 的检测器扫描逻辑上加放行条件（scan_step），提醒价取被判定那一秒的成交 VWAP（ultra13.second_vwap）。
急动行情、抓到的口径沿用第十四轮（instant14），连续提醒估计沿用第十五轮（instant15）。

用法：instant16.py [期 ...]（默认 r9oos r12 oos），输出 r16/eval_<期>.json
"""

from __future__ import annotations

import itertools
import json
import sys
from datetime import UTC, datetime

import numba as nb
import numpy as np
from eval9 import summary
from explore9 import table9
from instant14 import ATR_PCT, LONG_V, episodes, recall
from instant15 import streaks
from r8 import PERIODS, Params, Table, chunks, days, load_chunk
from r9 import OUT9, with_long
from sim import Simulator
from ultra13 import second_vwap

OUT16 = OUT9.parent / "r16"
BASE = Params(3.0, 1.0, 1, 15, 30.0, 0)  # 备选的 30 秒窗口；冷却由候选覆盖
# （冷却秒, 步长 %, 分方向）；第一组是现状，步长 0 表示冷却内一律不报
CANDIDATES = [(30.0, 0.0, False)] + [
    (c, s, d) for c, s, d in itertools.product((60.0, 120.0, 180.0, 300.0), (1.0, 2.0, 3.0), (False, True))]
# 事后补充（没有写进 PLAN.md 的候选）：写定的候选里分方向的组抓到比例都不掉，说明第十五轮的遗漏主要是反方向提醒挡掉的，
# 补看分方向、冷却内一律不报。--extra 时只跑这些，输出 r16/extra_<期>.json。
EXTRA = [(30.0, 0.0, False)] + [(c, 0.0, True) for c in (30.0, 60.0, 90.0, 120.0, 180.0, 300.0)]


@nb.njit(cache=True)
def scan_step(group, sec, t, real, lchg, latrm, ok, direction, price, a, b, c, cooldown, step, per_dir):
    """sim.scan 加放行：冷却内与参考提醒同方向、价格比它顺方向再走远 ≥ step% 时照报。

    per_dir 为真时急涨、急跌各自冷却与参考；否则共用（与现行检测器相同）。step 为 0 时冷却内一律不报。"""
    out = np.empty(len(sec), np.int64)
    m = 0
    current = -1
    reset_sec = -(1 << 60)
    last_t = np.full(3, -1e18)  # 下标 0 共用，1 急涨，2 急跌
    last_p = np.full(3, np.nan)
    last_d = np.zeros(3, np.int8)
    for i in range(len(sec)):
        if group[i] != current:
            current = group[i]
            reset_sec = -(1 << 60)
            last_t[:] = -1e18
            last_p[:] = np.nan
            last_d[:] = 0
        if sec[i] - reset_sec < c:
            continue
        if not real[i] or lchg[i] < a or latrm[i] < b or not ok[i]:
            continue
        k = (1 if direction[i] > 0 else 2) if per_dir else 0
        fire = t[i] - last_t[k] >= cooldown
        if not fire and step > 0 and last_d[k] == direction[i] and np.isfinite(price[i]) and np.isfinite(last_p[k]):
            fire = direction[i] * (price[i] / last_p[k] - 1.0) * 100.0 >= step
        if fire:
            out[m] = i
            m += 1
            last_t[k] = t[i]
            last_p[k] = price[i]
            last_d[k] = direction[i]
        reset_sec = sec[i]
    return out[:m]


def candidate_alerts(months: list[str], candidates: list[tuple]) -> dict[tuple, Table]:
    parts: dict[tuple, list[Table]] = {cand: [] for cand in candidates}
    for files in chunks(LONG_V, months):
        rows = load_chunk(LONG_V, months, files)
        idx = Simulator(rows).eligible(BASE)
        ok = ((rows["pool"][idx] >> BASE.pool) & 1 == 1) & (rows["atrpct"][idx] >= ATR_PCT)
        stems = np.array(rows.symbols)[rows.group[idx]]
        price = np.full(len(idx), np.nan)
        for stem in np.unique(stems[ok]):
            m = ok & (stems == stem)
            price[m] = second_vwap(stem, rows["sec"][idx][m])
        r = rows
        for cand in candidates:
            cooldown, step, per_dir = cand
            hit = scan_step(r.group[idx], r["sec"][idx], r["t"][idx], r["real"][idx], r["lchg"][idx], r["latrm"][idx],
                            ok, r["dir"][idx].astype(np.int8), price, BASE.a, BASE.b, BASE.c, cooldown, step, per_dir)
            parts[cand].append(table9(rows, idx[hit], LONG_V))
    return {cand: with_long(Table.concat(p)) for cand, p in parts.items()}


def name(cand: tuple) -> str:
    cooldown, step, per_dir = cand
    return f"cd{cooldown:g}" + (f"_step{step:g}" if step else "") + ("_dir" if per_dir else "")


def evaluate(period: str, extra: bool = False) -> dict:
    months = PERIODS[period]
    n_days = days(months)
    eps = episodes(months)
    res: dict = {"period": period, "months": months}
    for cand, tab in candidate_alerts(months, EXTRA if extra else CANDIDATES).items():
        s = summary(tab, n_days)
        res[name(cand)] = {k: s.get(k) for k in ("per_day", "big5", "late3", "amp30_med")} | {
            "streak_per_day": round(streaks(tab, cand[0]) / n_days, 1)} | {
            f"x{x:g}": recall(e, [tab], n_days) for x, e in eps.items()}
        print(period, name(cand), json.dumps(res[name(cand)], ensure_ascii=False), flush=True)
    res["run_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    OUT16.mkdir(parents=True, exist_ok=True)
    out = OUT16 / f"{'extra' if extra else 'eval'}_{period}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    extra = "--extra" in sys.argv
    for p in [a for a in sys.argv[1:] if a != "--extra"] or ["r9oos", "r12", "oos"]:
        evaluate(p, extra)
