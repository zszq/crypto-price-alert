"""第十四轮（PLAN.md 第十四轮）：瞬时异动现行与备选谁漏得少，10 秒 / 30 秒留一个还是去重。

「遗漏」用不依赖检测器的急动行情衡量：1 分钟 K 线上某分钟最高价比此前 5 分钟内最低价高 ≥ X%（急跌对称），
同合约同方向相邻 ≤ 5 分钟合并成一段；只看当时在 500 万池里、有逐笔成交数据的合约。
各方案的提醒用 rows8（L10F10、L30F30）按检测器口径重算，去重沿用第十三轮的 ultra13.gate。

用法：instant14.py [期 ...]（默认 r9oos r12 oos），输出 r14/eval_<期>.json
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from multiprocessing import Pool

import numpy as np
from common import DATA, load_klines, month_start
from engine import TRADES
from eval9 import summary
from explore9 import table9
from pool import membership
from r8 import PERIODS, Params, Table, alerts, chunks, days, load_chunk
from r9 import OUT9, with_long
from sim import Simulator
from ultra13 import STEP as ULTRA_STEP
from ultra13 import ShortIndex, gate
from ultra13 import long_alerts_with as ultra_long_with
from ultra13 import short_alerts as ultra_short_alerts

OUT14 = OUT9.parent / "r14"
SHORT_V, LONG_V = "L10F10", "L30F30"
ATR_PCT = 1.3
POOL_QUOTE = 5e6
# 现行（第九轮选中）与备选（config/instant-alt.yaml）：（10 秒窗口, 30 秒窗口）
BASES = {
    "A": (Params(3.0, 1.0, 2, 15, 30.0, 0), Params(4.0, 1.0, 1, 15, 30.0, 0)),
    "B": (Params(2.5, 1.0, 1, 15, 30.0, 0), Params(3.0, 1.0, 1, 15, 30.0, 0)),
}
DEDUPE = ((30.0, 1.0), (30.0, 2.0), (120.0, 1.0), (120.0, 2.0))  # （拦截秒数, 步长 %）
SIZES = (3.0, 5.0, 10.0)
SPAN = 5  # 急动行情：此前 5 分钟内（含本分钟）
MERGE = 5  # 相邻达标分钟不超过 5 分钟合并成一段（30 分钟会把高波动币几小时的行情并成一段，抓到比例虚高）
LEAD = 60.0  # 段首前 60 秒内的提醒也算抓到


def ok_atr(rows, idx):
    return rows["atrpct"][idx] >= ATR_PCT


def window_alerts(variant: str, p: Params, months: list[str], ok) -> tuple[Table, tuple]:
    """提醒表与（合约-月份, 提醒时间, 方向, 被判定的秒），后者供去重时建短窗口索引。"""
    parts, keys = [], []
    for files in chunks(variant, months):
        rows = load_chunk(variant, months, files)
        idx = alerts(rows, p, ok, sim=Simulator(rows))
        parts.append(table9(rows, idx, variant))
        keys.append((np.array(rows.symbols)[rows.group[idx]], rows["t"][idx], rows["dir"][idx], rows["sec"][idx]))
    return with_long(Table.concat(parts)), tuple(np.concatenate(x) for x in zip(*keys, strict=True))


# ---------- 急动行情 ----------

def episodes_of(job: tuple[str, str, np.ndarray, np.ndarray]) -> dict[float, list[tuple]]:
    """一个合约-月份里各门槛的急动行情段：（方向, 段首, 段尾, 第一次达标那分钟的结束, 最大幅度 %）。"""
    sym, month, marks, member = job
    k = load_klines(sym, month)
    out: dict[float, list[tuple]] = {x: [] for x in SIZES}
    if not len(k):
        return out
    start = month_start(month)
    n = int((marks[-1] + 600 - start) // 60)
    m = ((k[:, 0] - start) // 60).astype(np.int64)
    ok = (m >= 0) & (m < n)
    m, close, high, low = m[ok], k[ok, 2], k[ok, 3], k[ok, 4]
    if not len(m):
        return out
    # 缺的分钟按上一收盘价补平线（与 Gate、检测器的口径相同）
    c = np.full(n, np.nan)
    c[m] = close
    idx = np.where(np.isfinite(c), np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    c = c[idx]
    hi, lo = c.copy(), c.copy()
    hi[m], lo[m] = high, low
    first = m[0]
    hi[:first] = lo[:first] = np.nan
    slot = np.clip(np.arange(n) * 60 // 600, 0, len(member) - 1)
    in_pool = member[slot]
    pad = np.full(SPAN - 1, np.nan)
    win_lo = np.lib.stride_tricks.sliding_window_view(np.r_[pad, lo], SPAN)
    win_hi = np.lib.stride_tricks.sliding_window_view(np.r_[pad, hi], SPAN)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo_min = np.nanmin(np.where(np.isnan(win_lo), np.inf, win_lo), axis=1)
        hi_max = np.nanmax(np.where(np.isnan(win_hi), -np.inf, win_hi), axis=1)
        up = (hi / lo_min - 1) * 100
        down = (1 - lo / hi_max) * 100
    up_at = np.argmin(np.where(np.isnan(win_lo), np.inf, win_lo), axis=1)
    down_at = np.argmax(np.where(np.isnan(win_hi), -np.inf, win_hi), axis=1)
    for x in SIZES:
        for d, amp, at in ((1, up, up_at), (-1, down, down_at)):
            ev = np.flatnonzero(in_pool & np.isfinite(amp) & (amp >= x))
            if not len(ev):
                continue
            cuts = np.flatnonzero(np.diff(ev) > MERGE) + 1
            for seg in np.split(ev, cuts):
                f, last = int(seg[0]), int(seg[-1])
                origin = f - (SPAN - 1) + int(at[f])
                out[x].append((d, start + 60.0 * origin, start + 60.0 * (last + 1), start + 60.0 * (f + 1),
                               float(np.max(amp[seg]))))
    return out


def episodes(months: list[str]) -> dict[float, dict[str, np.ndarray]]:
    jobs = []
    for month in months:
        with np.load(DATA / f"volume_{month}.npz") as v:
            marks, symbols, vols = v["marks"], list(v["symbols"]), v["vols"]
        member = membership(vols, POOL_QUOTE)
        for i, sym in enumerate(symbols):
            if member[i].any() and (TRADES / f"{sym}-{month}.csv.gz").exists():
                jobs.append((sym, month, marks, member[i]))
    out = {x: {"stem": [], "dir": [], "start": [], "end": [], "done": [], "size": []} for x in SIZES}
    with Pool(6) as pool:
        for (sym, month, _, _), res in zip(jobs, pool.imap(episodes_of, jobs, chunksize=8), strict=True):
            for x, segs in res.items():
                for d, s, e, done, size in segs:
                    for key, val in zip(("stem", "dir", "start", "end", "done", "size"),
                                        (f"{sym}-{month}", d, s, e, done, size), strict=True):
                        out[x][key].append(val)
    return {x: {k: np.array(v) for k, v in cols.items()} for x, cols in out.items()}


def recall(eps: dict[str, np.ndarray], tabs: list[Table], n_days: float) -> dict:
    """抓到、及早抓到的比例，第一条提醒距段首的秒数中位数，抓到的段平均几条提醒、每天多出来几条。"""
    by: dict[tuple[str, int], list[float]] = {}
    for tab in tabs:
        for s, t, d in zip(tab["stem"].astype(str), tab["t"].astype(float), tab["dir"].astype(int), strict=True):
            by.setdefault((s, d), []).append(t)
    times = {k: np.sort(v) for k, v in by.items()}
    n = len(eps["stem"])
    caught, early, delay, count = np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan), np.zeros(n)
    for i in range(n):
        at = times.get((eps["stem"][i], int(eps["dir"][i])))
        if at is None:
            continue
        j0 = np.searchsorted(at, eps["start"][i] - LEAD, "left")
        j1 = np.searchsorted(at, eps["end"][i], "right")
        if j1 > j0:
            caught[i], count[i] = True, j1 - j0
            early[i] = at[j0] <= eps["done"][i]
            delay[i] = at[j0] - eps["start"][i]
    return {
        "episodes_per_day": round(n / n_days, 1),
        "caught": round(float(caught.mean()), 4) if n else None,
        "early": round(float(early.mean()), 4) if n else None,
        "delay_median": round(float(np.nanmedian(delay)), 1) if caught.any() else None,
        "alerts_per_caught": round(float(count[caught].mean()), 2) if caught.any() else None,
        "extra_per_day": round(float((count[caught] - 1).sum()) / n_days, 1),
    }


def evaluate(period: str) -> dict:
    months = PERIODS[period]
    n_days = days(months)
    eps = episodes(months)
    res: dict = {"period": period, "months": months,
                 "episodes": {str(x): {"per_day": round(len(e["stem"]) / n_days, 1)} for x, e in eps.items()}}

    def report(name: str, tabs: list[Table]) -> None:
        s = summary(Table.concat(tabs), n_days)
        res[name] = {k: s.get(k) for k in ("per_day", "big5", "late3", "amp30_med")} | {
            f"x{x:g}": recall(e, tabs, n_days) for x, e in eps.items()}
        print(period, name, json.dumps(res[name], ensure_ascii=False), flush=True)

    ultra_short, uindex = ultra_short_alerts(months)
    ultra_long = ultra_long_with(months, gate(uindex, ULTRA_STEP))
    for base, (p10, p30) in BASES.items():
        s_tab, s_keys = window_alerts(SHORT_V, p10, months, ok_atr)
        l_tab, _ = window_alerts(LONG_V, p30, months, ok_atr)
        report(base, [s_tab, l_tab])
        report(f"{base}_10", [s_tab])
        report(f"{base}_30", [l_tab])
        # 30 秒窗口的提醒里，前 30 秒内（含同一秒）已有同方向 10 秒提醒的比例
        index = ShortIndex(*s_keys, block=30.0)
        has = [bool(index.latest(s, d, np.array([t]))[1][0]) for s, t, d in
               zip(l_tab["stem"].astype(str), l_tab["t"].astype(float), l_tab["dir"].astype(int), strict=True)]
        res[f"{base}_overlap_30s_after_10s"] = round(float(np.mean(has)), 4) if has else None
        for block, step in DEDUPE:
            index.block = block
            l2, _ = window_alerts(LONG_V, p30, months, gate(index, step, ATR_PCT))
            report(f"{base}_dedupe_{block:g}s_{step:g}pct", [s_tab, l2])
        report(f"{base}+ultra", [s_tab, l_tab, ultra_short, ultra_long])
    res["ultra"] = {f"x{x:g}": recall(e, [ultra_short, ultra_long], n_days) for x, e in eps.items()}
    res["run_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    OUT14.mkdir(parents=True, exist_ok=True)
    (OUT14 / f"eval_{period}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for p in sys.argv[1:] or ["r9oos", "r12", "oos"]:
        evaluate(p)
