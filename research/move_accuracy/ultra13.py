"""第十三轮（PLAN.md 第十三轮）：超短提醒 1 分钟窗口报过后，3 分钟窗口同方向不再报，除非价格又顺方向走远 2%。

规则由用户指定，不选参，只做描述性对比：现行（不拦）、本方案（走远 2% 照报）、对照（一律不报）。
3 分钟窗口确认 1 秒，被拦的秒按 r8.alerts 的 ok_fn 口径处理（只拦这一秒、不开始冷却），与检测器冷却拦下等价。
秒 VWAP 从逐笔成交现算（研究行里没有价格）。

用法：ultra13.py [期 ...]（默认 r9oos oos r12），输出 r13/eval_<期>.json
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from functools import lru_cache

import numpy as np
from engine import load_trades
from eval9 import MAIN, rate, summary
from explore9 import table9
from r8 import PERIODS, Table, alerts, days, load_chunk
from r9 import OUT9, with_long
from sim import Simulator
from slow10 import RECENT, ok_fn, r9_times, r9_within, symbol_of
from ultra11 import LONG, LONG_ATR_PCT, LONG_PARAMS, SHORT, chunks10
from ultra12 import selected

OUT13 = OUT9.parent / "r13"
BLOCK = LONG_PARAMS.cooldown  # 1 分钟提醒后 3 分钟窗口被拦的时长：3 分钟窗口自己的冷却
STEP = 2.0  # 顺方向再走远这么多（%）照报


@lru_cache(maxsize=4)
def _sums(stem: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 同一合约在一个块里会被连着查几次（两个方向、两种方案），留最近几个，免得反复解析成交
    sym, month = stem.rsplit("-", 1)
    t, p, s = load_trades(sym, month)
    w = np.abs(s).astype(np.float64)
    return np.floor(t).astype(np.int64), np.r_[0, np.cumsum(w)], np.r_[0, np.cumsum(p * w)], np.r_[0, np.cumsum(p)]


def second_vwap(stem: str, secs: np.ndarray) -> np.ndarray:
    """该合约-月份在给定各秒的成交 VWAP（检测器的提醒价）；没有成交的秒为 NaN。"""
    sec, cw, cpw, cp = _sums(stem)
    want = np.floor(secs).astype(np.int64)
    lo, hi = np.searchsorted(sec, want, "left"), np.searchsorted(sec, want, "right")
    vol, n = cw[hi] - cw[lo], hi - lo
    # 零成交量时检测器退化为算术均价
    out = np.where(vol > 0, (cpw[hi] - cpw[lo]) / np.where(vol > 0, vol, 1), (cp[hi] - cp[lo]) / np.maximum(n, 1))
    return np.where(n > 0, out, np.nan)


class ShortIndex:
    """1 分钟窗口提醒按（合约-月份, 方向）排好的时间与价格。

    时间是行的 t（触发结算的成交时间，即检测器的提醒时间）；价格是被判定那一秒（行的 sec）的 VWAP，即提醒价。"""

    def __init__(self, stems: np.ndarray, ts: np.ndarray, ds: np.ndarray, secs: np.ndarray, block: float = BLOCK):
        # block：短窗口提醒后长窗口被拦的时长（检测器里是长窗口的冷却）；第十四轮瞬时异动用 30 / 120 秒
        self.block = block
        self.by: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
        stems, ts, ds, secs = stems.astype(str), ts.astype(float), ds.astype(int), secs.astype(np.int64)
        for stem in np.unique(stems):
            for d in (1, -1):
                m = (stems == stem) & (ds == d)
                if m.any():
                    order = np.argsort(ts[m], kind="stable")
                    self.by[(stem, d)] = (ts[m][order], second_vwap(stem, secs[m][order]))

    @classmethod
    def of_rows(cls, rows, idx: np.ndarray, block: float = BLOCK) -> ShortIndex:
        return cls(np.array(rows.symbols)[rows.group[idx]], rows["t"][idx], rows["dir"][idx], rows["sec"][idx], block)

    def latest(self, stem: str, d: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """每个 t 在 (t − block, t] 内最近一条同方向短窗口提醒的价格（没有为 NaN）与是否存在。"""
        st, sp = self.by.get((stem, d), (np.empty(0), np.empty(0)))
        if not len(st):
            return np.full(len(t), np.nan), np.zeros(len(t), bool)
        j = np.searchsorted(st, t, "right") - 1
        has = (j >= 0) & (t - st[np.maximum(j, 0)] < self.block)
        return np.where(has, sp[np.maximum(j, 0)], np.nan), has


def gate(index: ShortIndex, step: float | None, atr_pct: float = LONG_ATR_PCT):
    """长窗口的附加条件：ATR 占比 ≥ atr_pct，且没有被最近的同方向短窗口提醒拦下（step 为 None 时一律拦）。"""
    def ok(rows, idx):
        base = rows["atrpct"][idx] >= atr_pct
        stems = np.array(rows.symbols)[rows.group[idx]]
        t, d, sec = rows["t"][idx].astype(float), rows["dir"][idx].astype(int), rows["sec"][idx]
        blocked = np.zeros(len(idx), bool)
        for stem in np.unique(stems[base]):
            for dd in (1, -1):
                m = base & (stems == stem) & (d == dd)
                if not m.any():
                    continue
                p1, has = index.latest(stem, dd, t[m])
                if step is None or not has.any():
                    blocked[m] = has
                    continue
                p = np.full(m.sum(), np.nan)
                p[has] = second_vwap(stem, sec[m][has])
                ext = dd * (p - p1) / p1 * 100.0
                # 价格取不到（理论上提醒秒都有成交）时按拦下处理
                blocked[m] = has & ~(ext >= step)
        return base & ~blocked
    return ok


def short_alerts(months: list[str]) -> tuple[Table, ShortIndex]:
    params, atr_pct = selected()
    parts, indexes = [], []
    for files in chunks10(SHORT, months):
        rows = load_chunk(SHORT, months, files)
        idx = alerts(rows, params, ok_fn(atr_pct), sim=Simulator(rows))
        parts.append(table9(rows, idx, SHORT))
        indexes.append((np.array(rows.symbols)[rows.group[idx]], rows["t"][idx], rows["dir"][idx], rows["sec"][idx]))
    return with_long(Table.concat(parts)), ShortIndex(*(np.concatenate(x) for x in zip(*indexes, strict=True)))


def long_alerts_with(months: list[str], ok_fn) -> Table:
    parts = []
    for files in chunks10(LONG, months):
        rows = load_chunk(LONG, months, files)
        parts.append(table9(rows, alerts(rows, LONG_PARAMS, ok_fn, sim=Simulator(rows)), LONG))
    return with_long(Table.concat(parts))


def keys(tab: Table) -> np.ndarray:
    return np.char.add(tab["stem"].astype(str), np.char.mod("@%d", np.floor(tab["t"].astype(float)).astype(np.int64)))


def evaluate(period: str) -> dict:
    months = PERIODS[period]
    n_days = days(months)
    short, index = short_alerts(months)
    now = long_alerts_with(months, lambda rr, i: rr["atrpct"][i] >= LONG_ATR_PCT)
    plan = long_alerts_with(months, gate(index, STEP))
    block_all = long_alerts_with(months, gate(index, None))
    r9 = r9_times(period)

    def new_of(tab: Table) -> Table:
        return tab.take(~r9_within(r9, symbol_of(tab["stem"]), tab["t"].astype(float), -RECENT, 0.0))

    def brief(tab: Table) -> dict:
        s = summary(tab, n_days)
        return {k: s.get(k) for k in ("n", "per_day", "big5", "late3", "amp30_med", "big5_fresh")}

    k_now, k_plan = keys(now), keys(plan)
    lost = now.take(~np.isin(k_now, k_plan))
    added = plan.take(~np.isin(k_plan, k_now))
    # 本方案里仍有 (t − 180, t] 同方向 1 分钟提醒的，就是因走远 2% 放行的
    released = np.zeros(len(plan), bool)
    for i, (stem, t, d) in enumerate(zip(plan["stem"].astype(str), plan["t"].astype(float), plan["dir"].astype(int),
                                         strict=True)):
        released[i] = index.latest(stem, d, np.array([t]))[1][0]
    res = {
        "period": period,
        "months": months,
        "short": brief(short),
        "long_now": brief(now),
        "long_plan": brief(plan),
        "long_block_all": brief(block_all),
        "lost_by_plan": brief(lost),
        "added_by_plan": brief(added),
        "released_by_step": brief(plan.take(released)),
        "both_now": brief(Table.concat([short, now])),
        "both_plan": brief(Table.concat([short, plan])),
        "both_block_all": brief(Table.concat([short, block_all])),
        "both_now_new": brief(new_of(Table.concat([short, now]))),
        "both_plan_new": brief(new_of(Table.concat([short, plan]))),
        "both_block_all_new": brief(new_of(Table.concat([short, block_all]))),
        "lost_big5_vs_kept": [round(rate(lost, MAIN), 4) if len(lost) else None,
                              round(rate(plan, MAIN), 4) if len(plan) else None],
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    OUT13.mkdir(parents=True, exist_ok=True)
    (OUT13 / f"eval_{period}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for period in sys.argv[1:] or ["r9oos", "oos", "r12"]:
        print(json.dumps(evaluate(period), ensure_ascii=False), flush=True)
