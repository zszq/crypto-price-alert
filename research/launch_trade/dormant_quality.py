"""冷门启动提醒质量：提醒的币之后是不是「真正启动」，口径、判据与结果见 dormant_quality.md。

前几轮（dormant_solo ~ dormant_best）的「准」是提醒后 60/240 分钟内先涨 3%/5%，在这个口径下各种条件的准确率几乎是常数。
本轮换成用户要的「真正启动」：提醒之后还有一大段涨幅（例如 24 小时内先涨 20%、没有先跌 10%），并加入前几轮没用过的长周期
背景特征，先探索有没有能分出真启动的信息，再按事先写定的判据检验。

冷门、K 线口径、现行两组提醒（main 与 slow，含第 N 波与跟踪补报）与 dormant_loosen 相同（直接沿用其代码）。

用法（仓库根目录，$P 见 README.md）：
  & $P research/launch_trade/dormant_quality.py extract    # 现行提醒与宽松候选的特征、各种后续结果
  & $P research/launch_trade/dormant_quality.py explore    # 探索：只用选参期（2022-03 ~ 2026-10-22）
  & $P research/launch_trade/dormant_quality.py confirm    # 探索：确认后再报（只用选参期）
  & $P research/launch_trade/dormant_quality.py evaluate   # 第四节：选参、PBO、样本外检验
  & $P research/launch_trade/dormant_quality.py verify     # 真实检测器与研究的提醒对拍
  & $P research/launch_trade/dormant_quality.py ceiling    # 方向的可预测上限（按年份滚动的 LightGBM）
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime

import numpy as np
from dormant_calm import _features
from dormant_loosen import _main_alerts
from dormant_slow import B3_COOLDOWN, B3_W, COOLDOWN, FEATURES, _cumsum, _extract
from dormant_solo import PRE, _dormant_legs
from dormant_waves import SLOW, UPPER, _run
from launch_alerts import BOOTSTRAP, CSCV_BLOCKS, FORWARD, HOLDS, TARGETS, _validity
from launch_grid import EPOCH, _last_jump, _multiplier, _rolling_extreme
from load_data import load_contracts, load_series
from numba import njit
from paths import REPO, RESULTS

OUT = RESULTS / "dormant_quality"
GATE = 1e6
CALM = 240
DAY = 1440
WEEK_MIN = 7 * DAY
MONTH = 30 * DAY
SLOW_WINDOW = 60
SLOW_LATE = 0.4  # config/default/dormant.yaml 的 dormant.slow.min_late_quote_share
FOLLOW_STEP = 5.0
FOLLOW_MINUTES = 240
# 宽松候选：现行一组的窗口，门槛放到前几轮候选族最松的一档；同一合约前 60 分钟内没有满足过才算一条（一段行情一条）。
CAND_CHANGE = 5.0
CAND_QUOTE = 5e3
CAND_ACTIVE = 5
CAND_JUMP = 8.0
CAND_GAP = 60

FEATURE_NAMES = (
    "chg15", "q15", "act15", "lastq", "late15", "jump15", "body15", "vol240", "pre24", "ratio15", "er15", "retr15",
    "up15", "chg5", "acc5", "maxq_share", "chg60", "q60", "act60", "er60", "ret24", "ret7d", "dist24", "dist7d",
    "dist30d", "up30low", "q7d", "qtrend", "age", "legs30", "since", "logprice", "tick", "range24", "btc60", "btc24",
)
F = {name: i for i, name in enumerate(FEATURE_NAMES)}
# 后续结果：horizon 分钟内先涨到 +up 记 1，先跌到 −down 或都没到记 0（同一分钟两边都碰到记 0），之后数据不全记 -1。
HITS = ((0.10, 0.05, 240), (0.10, 0.10, DAY), (0.20, 0.10, DAY), (0.30, 0.15, DAY), (0.50, 0.20, 3 * DAY))
HIT_NAMES = tuple(f"u{int(u * 100)}d{int(d * 100)}h{h // 60}" for u, d, h in HITS)
PATH_NAMES = ("mfe240", "mfe1440", "mae1440", "ret240", "ret1440", "qnext1440")
# 确认后再报：第 1 波（宽松候选同样）先不报，之后 CONFIRM_WAIT 分钟内收盘价比触发价再涨 step 时才报。
CONFIRM_STEPS = (0.03, 0.05, 0.08, 0.10, 0.15)
CONFIRM_WAIT = 240

_BTC: dict = {}


def _btc() -> tuple[np.ndarray, int]:
    if "close" not in _BTC:
        contracts = load_contracts()
        series = load_series("BTC_USDT", _multiplier(contracts["BTC_USDT"]))
        _BTC["close"] = np.where(series.covered, series.close, np.nan)
        _BTC["t0"] = series.t0 // 60
    return _BTC["close"], _BTC["t0"]


# ---------------------------------------------------------------- 后续结果


@njit(cache=True)
def _outcomes(high, low, close, quote, cum_uncovered, index, ups, downs, horizons):
    m = len(index)
    n = len(close)
    hits = np.full((m, len(ups)), -1, np.int8)
    paths = np.full((m, 6), np.nan)
    for k in range(m):
        t = index[k]
        p = close[t]
        for h in range(len(ups)):
            hz = horizons[h]
            if t + hz >= n or cum_uncovered[t + hz + 1] - cum_uncovered[t] != 0:
                continue
            res = 0
            for j in range(1, hz + 1):
                reach = high[t + j] >= p * (1 + ups[h])
                stop = low[t + j] <= p * (1 - downs[h])
                if reach or stop:
                    res = 1 if (reach and not stop) else 0
                    break
            hits[k, h] = res
        if t + DAY < n and cum_uncovered[t + DAY + 1] - cum_uncovered[t] == 0:
            hi240 = -np.inf
            hi = -np.inf
            lo = np.inf
            q = 0.0
            for j in range(1, DAY + 1):
                hi = max(hi, high[t + j])
                lo = min(lo, low[t + j])
                q += quote[t + j]
                if j == 240:
                    hi240 = hi
            paths[k, 0] = hi240 / p - 1
            paths[k, 1] = hi / p - 1
            paths[k, 2] = lo / p - 1
            paths[k, 3] = close[t + 240] / p - 1
            paths[k, 4] = close[t + DAY] / p - 1
            paths[k, 5] = math.log10(q + 1)
    return hits, paths


@njit(cache=True)
def _confirm(low, close, cum_uncovered, index, steps, wait):
    """每个触发、每个步长：确认的 K 线下标（-1 没确认）与确认之前（含确认那一分钟）的最低价相对触发价。"""
    m = len(index)
    n = len(close)
    at = np.full((m, len(steps)), -1, np.int64)
    dip = np.full((m, len(steps)), np.nan)
    for k in range(m):
        t = index[k]
        p = close[t]
        lo = np.inf
        for j in range(1, wait + 1):
            u = t + j
            if u >= n or cum_uncovered[u + 1] - cum_uncovered[u] != 0:
                break
            lo = min(lo, low[u])
            for h in range(len(steps)):
                if at[k, h] < 0 and close[u] >= p * (1 + steps[h]):
                    at[k, h] = u
                    dip[k, h] = lo / p - 1
    return at, dip


# ---------------------------------------------------------------- 特征


@njit(cache=True)
def _loose(close, cum_quote, cum_active, cum_uncovered, jump15):
    """宽松条件逐分钟是否满足（窗口 15，冷门闸门同现行）。"""
    n = len(close)
    w = B3_W
    ok = np.zeros(n, np.bool_)
    for t in range(w + PRE, n):
        s = t - w
        first = s + 1 - PRE
        if cum_uncovered[t + 1] - cum_uncovered[first - 1] != 0:
            continue
        if cum_quote[s + 1] - cum_quote[first] > GATE:
            continue
        if cum_quote[t + 1] - cum_quote[s + 1] < CAND_QUOTE:
            continue
        if (close[t] / close[s] - 1) * 100 < CAND_CHANGE or jump15[t] > CAND_JUMP:
            continue
        if cum_active[t + 1] - cum_active[s + 1] < CAND_ACTIVE:
            continue
        ok[t] = True
    return ok


@njit(cache=True)
def _window_features(open_, high, low, close, quote, cum_quote, cum_active, cum_uncovered, cum_tr, cum_move,
                     minute_change, index, hi24, lo24, hi7d, hi30d, lo30d, leg_starts, loose_t, first_cov,
                     btc_close, btc_shift):
    m = len(index)
    nf = 36
    f = np.full((m, nf), np.nan)
    w = B3_W
    half = (w + 1) // 2
    for k in range(m):
        t = index[k]
        s = t - w
        q15 = cum_quote[t + 1] - cum_quote[s + 1]
        f[k, 0] = (close[t] / close[s] - 1) * 100
        f[k, 1] = math.log10(q15 + 1)
        f[k, 2] = cum_active[t + 1] - cum_active[s + 1]
        f[k, 3] = math.log10(quote[t] + 1)
        f[k, 4] = (cum_quote[t + 1] - cum_quote[t + 1 - half]) / q15 if q15 > 0 else 0.0
        jm = 0.0
        body = 0.0
        span = 0.0
        up = 0
        maxq = 0.0
        whi = 0.0
        for j in range(s + 1, t + 1):
            jm = max(jm, minute_change[j])
            body += abs(close[j] - open_[j])
            span += high[j] - low[j]
            if close[j] > close[j - 1]:
                up += 1
            maxq = max(maxq, quote[j])
            whi = max(whi, high[j])
        f[k, 5] = jm
        f[k, 6] = body / span if span > 0 else 0.0
        f[k, 7] = (cum_tr[s + 1] - cum_tr[s + 1 - CALM]) / CALM
        pre = cum_quote[s + 1] - cum_quote[s + 1 - PRE]
        f[k, 8] = math.log10(pre + 1)
        f[k, 9] = math.log10(q15 / (pre / PRE * w)) if pre > 0 else 6.0
        path = cum_move[t + 1] - cum_move[s + 1]
        f[k, 10] = abs(close[t] - close[s]) / path if path > 0 else 0.0
        f[k, 11] = (whi - close[t]) / (whi - close[s]) if whi > close[s] else 0.0
        f[k, 12] = up
        f[k, 13] = (close[t] / close[t - 5] - 1) * 100
        f[k, 14] = (cum_quote[t + 1] - cum_quote[t - 4]) / q15 if q15 > 0 else 0.0
        f[k, 15] = maxq / q15 if q15 > 0 else 0.0
        if cum_uncovered[t + 1] - cum_uncovered[t - 60] == 0:
            q60 = cum_quote[t + 1] - cum_quote[t - 59]
            f[k, 16] = (close[t] / close[t - 60] - 1) * 100
            f[k, 17] = math.log10(q60 + 1)
            f[k, 18] = cum_active[t + 1] - cum_active[t - 59]
            p60 = cum_move[t + 1] - cum_move[t - 59]
            f[k, 19] = abs(close[t] - close[t - 60]) / p60 if p60 > 0 else 0.0
        # 窗口之前的背景（窗口前一根 s 及更早）；冷门闸门已保证之前 24 小时都有数据。
        f[k, 20] = (close[s] / close[s - PRE] - 1) * 100
        f[k, 22] = (close[t] / hi24[s] - 1) * 100
        f[k, 33] = (hi24[s] / lo24[s] - 1) * 100
        if s - WEEK_MIN >= first_cov:
            if cum_uncovered[s - WEEK_MIN + 1] - cum_uncovered[s - WEEK_MIN] == 0:
                f[k, 21] = (close[s] / close[s - WEEK_MIN] - 1) * 100
            if np.isfinite(hi7d[s]):
                f[k, 23] = (close[t] / hi7d[s] - 1) * 100
            q7 = cum_quote[s + 1] - cum_quote[s + 1 - WEEK_MIN]
            f[k, 26] = math.log10(q7 + 1)
            f[k, 27] = math.log10((pre + 1) / (q7 / 7 + 1))
        if s - MONTH >= first_cov:
            if np.isfinite(hi30d[s]):
                f[k, 24] = (close[t] / hi30d[s] - 1) * 100
            if np.isfinite(lo30d[s]):
                f[k, 25] = (close[t] / lo30d[s] - 1) * 100
        f[k, 28] = (t - first_cov) / DAY
        # 之前 30 天里开始的冷门启动行情（≥10%）段数。
        lo_i = np.searchsorted(leg_starts, t - MONTH)
        hi_i = np.searchsorted(leg_starts, s)
        f[k, 29] = hi_i - lo_i
        # 距上一次满足宽松条件（窗口开始之前）多少分钟，30 天封顶。
        j = np.searchsorted(loose_t, s + 1) - 1
        f[k, 30] = min(MONTH, s - loose_t[j]) if j >= 0 else MONTH
        f[k, 31] = math.log10(close[t])
        # 经验报价单位：之前 24 小时相邻收盘的最小非零差 ÷ 价格。
        tick = np.inf
        for j2 in range(s - PRE + 1, s + 1):
            d = abs(close[j2] - close[j2 - 1])
            if d > 0 and d < tick:
                tick = d
        f[k, 32] = tick / close[s] * 100 if np.isfinite(tick) else np.nan
        bi = t + btc_shift
        if bi - DAY >= 0 and bi < len(btc_close):
            f[k, 34] = (btc_close[bi] / btc_close[bi - 60] - 1) * 100
            f[k, 35] = (btc_close[bi] / btc_close[bi - DAY] - 1) * 100
    return f


@njit(cache=True)
def _episodes(ok, gap):
    """满足宽松条件、且前 gap 分钟内没有满足过的分钟。"""
    out = []
    last = -10**9
    for t in range(len(ok)):
        if ok[t]:
            if t - last > gap:
                out.append(t)
            last = t
    return np.array(out, np.int64)


def _waves(t: np.ndarray, cooldown: int) -> np.ndarray:
    """现行一组的波次：距上次提醒不足冷却的是下一波（第 N 波条件已在 _main_alerts 里判过）。"""
    wave = np.ones(len(t), np.int64)
    for k in range(1, len(t)):
        if t[k] - t[k - 1] < cooldown:
            wave[k] = wave[k - 1] + 1
    return wave


def _extract_symbol(args: tuple[int, str, float]) -> tuple[int, dict]:
    sym_id, symbol, multiplier = args
    out: dict = {}
    prepared = _features(symbol, multiplier)
    if prepared is None:
        return sym_id, out
    series, cum_quote, cum_active, cum_uncovered, cum_tr, minute_change = prepared
    open_, high, low, close, quote = series.open, series.high, series.low, series.close, series.quote
    base = series.t0 // 60 - EPOCH // 60  # K 线下标 + base = 距 2021-09-01 的分钟数
    covered = (cum_uncovered[1:] - cum_uncovered[:-1]) == 0
    if not covered.any():
        return sym_id, out
    first_cov = int(np.argmax(covered))
    ok = covered & np.concatenate([[False], covered[:-1]])
    cum_move = _cumsum(np.nan_to_num(np.where(ok, np.abs(np.diff(close, prepend=close[0])), 0.0)))
    jump15 = _rolling_extreme(minute_change, B3_W, True)

    # 现行一组（含第 N 波）。
    main_t = _main_alerts(open_, high, low, close, quote, cum_quote, cum_active, cum_uncovered, cum_tr, jump15, 8.0)
    main_w = _waves(main_t, B3_COOLDOWN)
    # 慢启动一组（含跟踪补报），口径同 dormant_loosen 的 B 0.4。
    cum_body = _cumsum(np.nan_to_num(np.abs(close - open_)))
    cum_span = _cumsum(np.nan_to_num(high - low))
    index, f = _extract(open_, high, low, close, cum_quote, cum_active, cum_uncovered, cum_tr, cum_move, cum_body,
                        cum_span, _rolling_extreme(minute_change, SLOW_WINDOW, True),
                        _rolling_extreme(high, SLOW_WINDOW, True), SLOW_WINDOW)
    passed = np.ones(len(index), np.bool_)
    for name, value in {**SLOW, "late": SLOW_LATE}.items():
        column = f[:, FEATURES.index(name)]
        passed &= column <= value if name in UPPER else column >= value
    cond = np.zeros(len(close), np.bool_)
    cond[index[passed]] = True
    slow_t, slow_w = _run(close, cond, covered, 0, FOLLOW_STEP, FOLLOW_MINUTES, COOLDOWN)
    # 慢启动窗口 60，特征按窗口 15 算，要求前面至少 15 + 24 小时 K 线（慢启动本身已要求 60 + 24 小时）。

    loose = _loose(close, cum_quote, cum_active, cum_uncovered, jump15)
    loose_t = np.flatnonzero(loose).astype(np.int64)
    cand_t = _episodes(loose, CAND_GAP)

    hi_v = np.where(covered, high, -np.inf)
    lo_v = np.where(covered, low, np.inf)
    hi24 = _rolling_extreme(hi_v, PRE, True)
    lo24 = _rolling_extreme(lo_v, PRE, False)
    hi7d = _rolling_extreme(hi_v, WEEK_MIN, True)
    hi30d = _rolling_extreme(hi_v, MONTH, True)
    lo30d = _rolling_extreme(lo_v, MONTH, False)
    leg_starts, _ = _dormant_legs(close, cum_quote, cum_uncovered, 0.10)
    btc_close, btc_t0 = _btc()
    btc_shift = series.t0 // 60 - btc_t0
    ups = np.array([u for u, _, _ in HITS])
    downs = np.array([d for _, d, _ in HITS])
    horizons = np.array([h for _, _, h in HITS], np.int64)
    targets = np.array(TARGETS)
    holds = np.array(HOLDS, np.int64)
    steps = np.array(CONFIRM_STEPS)

    for name, t, wave in (("main", main_t, main_w), ("slow", slow_t, slow_w),
                          ("cand", cand_t, np.zeros(len(cand_t), np.int64))):
        keep = t >= B3_W + PRE
        t, wave = t[keep], wave[keep]
        feats = _window_features(open_, high, low, close, quote, cum_quote, cum_active, cum_uncovered, cum_tr,
                                 cum_move, minute_change, t, hi24, lo24, hi7d, hi30d, lo30d, leg_starts, loose_t,
                                 first_cov, btc_close, btc_shift)
        hits, paths = _outcomes(high, low, close, quote, cum_uncovered, t, ups, downs, horizons)
        valid = _validity(high, low, close, cum_uncovered, t, np.ones(len(t), np.int8), targets, holds, FORWARD)
        rec = {"t": (t + base).astype(np.int64), "price": close[t], "wave": wave, "f": feats.astype(np.float32),
               "hits": hits, "paths": paths.astype(np.float32), "valid": valid,
               "is_main": np.isin(t, main_t), "is_slow": np.isin(t, slow_t)}
        # 确认后再报只对第 1 波（宽松候选的 wave 为 0）算；其余行留 -1 / NaN。
        first = wave <= 1
        at, dip = _confirm(low, close, cum_uncovered, t[first], steps, CONFIRM_WAIT)
        m, ns = len(t), len(CONFIRM_STEPS)
        conf_at = np.full((m, ns), -1, np.int64)
        conf_dip = np.full((m, ns), np.nan)
        conf_at[first], conf_dip[first] = at, dip
        conf_hits = np.full((m, ns, len(HITS)), -1, np.int8)
        conf_valid = np.full((m, ns, len(TARGETS) * len(HOLDS)), -1, np.int8)
        conf_paths = np.full((m, ns, len(PATH_NAMES)), np.nan)
        done = conf_at >= 0
        if done.any():
            u = conf_at[done]
            h_, p_ = _outcomes(high, low, close, quote, cum_uncovered, u, ups, downs, horizons)
            conf_hits[done] = h_
            conf_paths[done] = p_
            conf_valid[done] = _validity(high, low, close, cum_uncovered, u, np.ones(len(u), np.int8), targets, holds,
                                         FORWARD)
        rec.update({"conf_wait": np.where(done, conf_at - t[:, None], -1).astype(np.int16),
                    "conf_dip": conf_dip.astype(np.float32), "conf_hits": conf_hits, "conf_valid": conf_valid,
                    "conf_paths": conf_paths.astype(np.float32)})
        out[name] = rec
    return sym_id, out


def cmd_extract(args) -> None:
    contracts = load_contracts()
    symbols = sorted(s for s in contracts if _multiplier(contracts[s]))
    if args.limit:
        symbols = symbols[: args.limit]
    jobs = [(i, s, _multiplier(contracts[s])) for i, s in enumerate(symbols)]
    parts: dict = {"main": [], "slow": [], "cand": []}
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for done, (sym_id, result) in enumerate(executor.map(_extract_symbol, jobs, chunksize=2), 1):
            for name, rec in result.items():
                rec["sym"] = np.full(len(rec["t"]), sym_id, np.int32)
                parts[name].append(rec)
            if done % 100 == 0:
                print(f"{done}/{len(jobs)} {time.time() - started:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "symbols.json").write_text(json.dumps(symbols, ensure_ascii=False), encoding="utf-8")
    for name, chunks in parts.items():
        merged = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
        np.savez(OUT / f"{name}.npz", **merged)
        print(f"{name}: {len(merged['t'])} 条", flush=True)
    print(f"完成 {time.time() - started:.0f}s")


# ---------------------------------------------------------------- 划分与探索

# 选参期之外的两段都没有用来设计特征或选参：2022-03 之前（2020-01 起，前几轮只用过 2021-09 之后），
# 以及 2026-10-23 之后（前几轮的数据到 2026-10-22）。
DEV_FROM = int(datetime(2022, 3, 1, tzinfo=UTC).timestamp() - EPOCH) // 60
DEV_TO = int(datetime(2026, 10, 23, tzinfo=UTC).timestamp() - EPOCH) // 60


def load(name: str) -> dict:
    with np.load(OUT / f"{name}.npz") as data:
        rec = {key: data[key] for key in data.files}
    valid = rec["valid"].astype(np.float32)
    valid[valid < 0] = np.nan
    rec["short"] = valid.mean(1)
    return rec


def period(t: np.ndarray) -> np.ndarray:
    """0 选参期，1 旧样本外（2022-03 之前），2 新样本外（2026-10-23 之后）。"""
    return np.where(t < DEV_FROM, 1, np.where(t >= DEV_TO, 2, 0))


def _rate(x: np.ndarray) -> tuple[float, int]:
    x = x[x >= 0]
    return (float(x.mean()) if len(x) else float("nan")), len(x)


def cmd_explore(args) -> None:
    import lightgbm as lgb

    recs = {name: load(name) for name in ("main", "slow", "cand")}
    label = HIT_NAMES.index(args.label)
    print(f"标签 {args.label}；只看选参期")
    for name, rec in recs.items():
        dev = period(rec["t"]) == 0
        waves = (("全部", dev), ("第 1 波", dev & (rec["wave"] <= 1)), ("第 2 波起", dev & (rec["wave"] >= 2)))
        for wave_name, mask in waves:
            if not mask.any():
                continue
            parts = [f"{HIT_NAMES[j]} {_rate(rec['hits'][mask, j])[0]:.3f}" for j in range(len(HITS))]
            short = np.nanmean(rec["short"][mask])
            print(f"{name} {wave_name} {mask.sum()} 条：短期准 {short:.3f}；" + "，".join(parts))

    # 单个特征五等分（选参期），看真启动率差多少。
    for name in ("main", "slow"):
        rec = recs[name]
        dev = period(rec["t"]) == 0
        y = rec["hits"][dev, label].astype(np.float64)
        ok = y >= 0
        print(f"\n== {name}：各特征五等分的 {args.label}（短期准） ==")
        for i, fname in enumerate(FEATURE_NAMES):
            x = rec["f"][dev, i].astype(np.float64)
            good = ok & np.isfinite(x)
            if good.sum() < 200:
                continue
            edges = np.unique(np.nanpercentile(x[good], [20, 40, 60, 80]))
            bucket = np.searchsorted(edges, x[good], side="right")
            rates = []
            for b in range(len(edges) + 1):
                sel = bucket == b
                rates.append(f"{y[good][sel].mean():.3f}({np.nanmean(rec['short'][dev][good][sel]):.2f})")
            print(f"  {fname:10s} " + " ".join(rates) + "  分位 " + " ".join(f"{e:.3g}" for e in edges))

    # LightGBM：选参期按时间前 60% 训练、后 40% 验证，看能不能分出真启动。
    for train_on in ("cand", "main", "slow"):
        rec = recs[train_on]
        dev = (period(rec["t"]) == 0) & (rec["hits"][:, label] >= 0)
        order = np.argsort(rec["t"][dev])
        x = rec["f"][dev][order]
        y = rec["hits"][dev, label][order]
        cut = int(len(y) * 0.6)
        model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        model.fit(x[:cut], y[:cut])
        print(f"\n== LightGBM 用 {train_on} 训练（{cut} 条）==")
        for name in ("cand", "main", "slow"):
            r = recs[name]
            m = (period(r["t"]) == 0) & (r["hits"][:, label] >= 0)
            tm = r["t"][m]
            later = tm >= np.sort(rec["t"][dev])[cut]
            xv, yv = r["f"][m][later], r["hits"][m, label][later]
            if len(yv) < 100:
                continue
            p = model.predict_proba(xv)[:, 1]
            auc = _auc(p, yv)
            q = np.quantile(p, [0.5, 0.8])
            print(f"  验证 {name} {len(yv)} 条 AUC {auc:.3f}，基准 {yv.mean():.3f}，前 50% {yv[p >= q[0]].mean():.3f}，"
                  f"前 20% {yv[p >= q[1]].mean():.3f}，后 50% {yv[p < q[0]].mean():.3f}")
        gains = model.booster_.feature_importance("gain")
        imp = sorted(zip(gains, FEATURE_NAMES, strict=True), reverse=True)[:12]
        print("  重要性 " + "，".join(f"{n} {v / sum(i for i, _ in imp):.2f}" for v, n in imp))


def _summary(hits: np.ndarray, valid: np.ndarray, paths: np.ndarray, days: float) -> str:
    """一组提醒的条数与各种后续结果：短期准（4 种设置平均）、各真启动标签、24 小时收益均值、24 小时最大涨幅中位。"""
    v = valid.astype(np.float32)
    v[v < 0] = np.nan
    short = np.nanmean(v.mean(1)) if len(v) else np.nan
    parts = [f"{len(hits) / days:5.2f}/天", f"短期 {short:.3f}"]
    for j, name in enumerate(HIT_NAMES):
        parts.append(f"{name} {_rate(hits[:, j])[0]:.3f}")
    parts.append(f"ret240 {np.nanmean(paths[:, 3]) * 100:+.1f}%")
    parts.append(f"ret1440 {np.nanmean(paths[:, 4]) * 100:+.1f}%")
    parts.append(f"mfe1440中位 {np.nanmedian(paths[:, 1]) * 100:.1f}%")
    return "，".join(parts)


def cmd_confirm(args) -> None:
    """探索：第 1 波先不报、再涨 step 才报（只看选参期）。"""
    days = (DEV_TO - DEV_FROM) / DAY
    for name in ("main", "slow", "cand"):
        rec = load(name)
        dev = period(rec["t"]) == 0
        print(f"\n== {name} ==")
        groups = [("全部", dev), ("第 1 波", dev & (rec["wave"] <= 1)), ("第 2 波起", dev & (rec["wave"] >= 2))]
        for label, mask in groups:
            if mask.any():
                print(f"  {label:12s} " + _summary(rec["hits"][mask], rec["valid"][mask], rec["paths"][mask], days))
        first = dev & (rec["wave"] <= 1)
        for h, step in enumerate(CONFIRM_STEPS):
            for wait in (30, 60, 120, 240):
                for cancel in (None, 0.05, 0.10):
                    w = rec["conf_wait"][:, h]
                    mask = first & (w >= 0) & (w <= wait)
                    if cancel is not None:
                        mask &= rec["conf_dip"][:, h] > -cancel
                    tag = f"确认 +{step:.0%} ≤{wait}分" + ("" if cancel is None else f" 跌{cancel:.0%}作废")
                    print(f"  {tag:18s} " + _summary(rec["conf_hits"][mask, h], rec["conf_valid"][mask, h],
                                                      rec["conf_paths"][mask, h], days))


# ---------------------------------------------------------------- 预先写定的候选与判据（dormant_quality.md 第四节）

MAIN_POLICIES = ("全部报", "第 1 波不报")
SLOW_POLICIES = ("全部报", "第 1 波不报", "关闭")
COMBOS = [(m, s) for m in MAIN_POLICIES for s in SLOW_POLICIES]
CURRENT = 0
MIN_PER_DAY = 2.0
SLACK = 0.01
B_START = datetime(2026, 11, 21, 13, 20, tzinfo=UTC)
WEEK_SECONDS = 7 * 86400
# 每周计数的列：条数、T 计分 / 命中、短期准计分 / 合计、B 计分 / 命中、B 分出胜负计分 / 命中、24 小时收益计分 / 合计。
COLS = ("alerts", "t_n", "t_hit", "s_n", "s_sum", "b_n", "b_hit", "r_n", "r_hit", "ret_n", "ret_sum")


def _keep(policy: str, wave: np.ndarray) -> np.ndarray:
    if policy == "全部报":
        return np.ones(len(wave), np.bool_)
    if policy == "第 1 波不报":
        return wave >= 2
    return np.zeros(len(wave), np.bool_)


def _weekly(recs: dict, lo: int, hi: int) -> np.ndarray:
    """[lo, hi) 分钟内的提醒，每个组合每周的计数，形状（组合，周，列）；周按提醒时刻所在的周，从 lo 所在的周起。"""
    first = (EPOCH + lo * 60) // WEEK_SECONDS
    n_weeks = (EPOCH + (hi - 1) * 60) // WEEK_SECONDS - first + 1
    out = np.zeros((len(COMBOS), n_weeks, len(COLS)))
    for c, (mp, sp) in enumerate(COMBOS):
        for rec, policy in ((recs["main"], mp), (recs["slow"], sp)):
            keep = _keep(policy, rec["wave"]) & (rec["t"] >= lo) & (rec["t"] < hi)
            pos = (EPOCH + rec["t"][keep] * 60) // WEEK_SECONDS - first
            hits = rec["hits"][keep]
            short = rec["short"][keep]
            paths = rec["paths"][keep]
            t_ = hits[:, HIT_NAMES.index("u20d10h24")]
            b_ = hits[:, HIT_NAMES.index("u10d10h24")]
            resolved = (paths[:, 1] >= 0.10) | (paths[:, 2] <= -0.10)
            ret = paths[:, 4]
            cols = [np.ones(len(pos)), t_ >= 0, t_ == 1, np.isfinite(short), np.nan_to_num(short), b_ >= 0, b_ == 1,
                    (b_ >= 0) & resolved, (b_ == 1) & resolved, np.isfinite(ret), np.nan_to_num(ret)]
            for j, values in enumerate(cols):
                out[c, :, j] += np.bincount(pos, weights=values.astype(np.float64), minlength=n_weeks)
    return out


def _scores(x: np.ndarray, days: float) -> dict:
    """x 的最后一维是 COLS（已按周求和）。"""
    r = {name: x[..., i] for i, name in enumerate(COLS)}

    def div(a, b):
        return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=np.asarray(b) > 0)

    return {"per_day": r["alerts"] / days, "T": div(r["t_hit"], r["t_n"]), "short": div(r["s_sum"], r["s_n"]),
            "B": div(r["b_hit"], r["b_n"]), "B_resolved": div(r["r_hit"], r["r_n"]),
            "ret1440": div(r["ret_sum"], r["ret_n"]), "true_per_day": div(r["t_hit"], r["t_n"]) * r["alerts"] / days}


def _eligible(s: dict) -> np.ndarray:
    cur = {k: np.asarray(v)[CURRENT] for k, v in s.items()}
    return (s["per_day"] >= MIN_PER_DAY) & (s["short"] >= cur["short"]) & (s["B"] >= cur["B"])


def _pick(s: dict) -> int:
    t = np.where(_eligible(s), s["T"], -np.inf)
    return int(np.argmax(t))


def _cscv(dev: np.ndarray, days_per_week: float) -> float:
    """dev：（组合，周，列）。返回 PBO。"""
    from itertools import combinations

    n_weeks = dev.shape[1]
    blocks = np.array_split(np.arange(n_weeks), CSCV_BLOCKS)
    sums = np.array([dev[:, b].sum(1) for b in blocks])  # （块，组合，列）
    lengths = np.array([len(b) for b in blocks])
    logits = []
    for chosen in combinations(range(CSCV_BLOCKS), CSCV_BLOCKS // 2):
        mask = np.zeros(CSCV_BLOCKS, np.bool_)
        mask[list(chosen)] = True
        s_in = _scores(sums[mask].sum(0), lengths[mask].sum() * days_per_week)
        s_out = _scores(sums[~mask].sum(0), lengths[~mask].sum() * days_per_week)
        best = _pick(s_in)
        score = np.where(_eligible(s_out), s_out["T"], -np.inf)
        rank = (np.sum(score < score[best]) + 0.5 * (np.sum(score == score[best]) - 1) + 1) / (len(score) + 1)
        logits.append(math.log(rank / (1 - rank)))
    return float(np.mean(np.array(logits) <= 0))


def cmd_evaluate(args) -> None:
    recs = {name: load(name) for name in ("main", "slow")}
    cand = load("cand")
    last_t = int(max(r["t"].max() for r in (*recs.values(), cand)))
    a_from = int((datetime(2020, 1, 1, tzinfo=UTC).timestamp() - EPOCH) // 60)
    bounds = {"dev": (DEV_FROM, DEV_TO), "A": (a_from, DEV_FROM), "B": (DEV_TO, last_t + 1)}
    days = {"dev": (DEV_TO - DEV_FROM) / DAY, "A": (DEV_FROM - a_from) / DAY,
            "B": 9 + (EPOCH + last_t * 60 - B_START.timestamp()) / 86400}  # 11-01 ~ 11-21 13:20 没有数据
    weekly = {name: _weekly(recs, lo, hi) for name, (lo, hi) in bounds.items()}
    weekly["A+B"] = np.concatenate([weekly["A"], weekly["B"]], axis=1)
    days["A+B"] = days["A"] + days["B"]
    report: dict = {"combos": [f"现行一组{m}，慢启动{s}" for m, s in COMBOS], "days": days}
    scores = {}
    for name in ("dev", "A", "B", "A+B"):
        s = scores[name] = _scores(weekly[name].sum(1), days[name])
        report[name] = {k: np.asarray(v).tolist() for k, v in s.items()}
        print(f"\n== {name}（{days[name]:.0f} 天）==")
        for c, label in enumerate(report["combos"]):
            print(f"  {label:22s} {s['per_day'][c]:5.2f}/天 T {s['T'][c]:.3f} 短期 {s['short'][c]:.3f} "
                  f"B {s['B'][c]:.3f} B分出胜负 {s['B_resolved'][c]:.3f} ret1440 {s['ret1440'][c] * 100:+.1f}% "
                  f"真启动/天 {s['true_per_day'][c]:.2f}")
    dev = scores["dev"]
    pick = _pick(dev)
    report["pick"] = pick
    print(f"\n选中：{report['combos'][pick]}（选参期可选：{np.flatnonzero(_eligible(dev)).tolist()}）")
    pbo = _cscv(weekly["dev"], 7.0)
    report["pbo"] = pbo
    ab, a, b = scores["A+B"], scores["A"], scores["B"]
    # 按周自助法：样本外 A、B 的周一起重抽，两者用同一组权重。
    hold = weekly["A+B"]
    rng = np.random.default_rng(20261130)
    n = hold.shape[1]
    diffs = []
    for _ in range(BOOTSTRAP):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        x = np.einsum("cwk,w->ck", hold, w)
        t_ = x[:, COLS.index("t_hit")] / x[:, COLS.index("t_n")]
        diffs.append(t_[pick] - t_[CURRENT])
    p_boot = float(np.mean(np.array(diffs) <= 0))
    checks = {
        "1 PBO < 0.5": pbo < 0.5,
        "2 A+B 的 T 更高且自助法 p < 0.05": bool(ab["T"][pick] > ab["T"][CURRENT] and p_boot < 0.05),
        "2 A、B 各自 T 不低于现行": bool(a["T"][pick] >= a["T"][CURRENT] and b["T"][pick] >= b["T"][CURRENT]),
        "3 短期准、B 不低于现行 − 0.01": bool(ab["short"][pick] >= ab["short"][CURRENT] - SLACK
                                         and ab["B"][pick] >= ab["B"][CURRENT] - SLACK),
        "4 样本外 B 每天 ≥ 1 条": bool(b["per_day"][pick] >= 1),
    }
    report.update({"p_boot": p_boot, "checks": checks, "passed": all(checks.values())})
    print(f"PBO {pbo:.2f}，自助法 P(ΔT ≤ 0) = {p_boot:.3f}")
    for k, v in checks.items():
        print(f"  {k}: {'✓' if v else '✗'}")
    print("通过" if report["passed"] else "不通过")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evaluate.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def cmd_ceiling(args) -> None:
    """方向能预测到什么程度：现行两组的全部提醒合在一起，36 个特征，按年份滚动（只用之前的年份训练、预测这一年）。"""
    import lightgbm as lgb

    recs = [load(name) for name in ("main", "slow")]
    t = np.concatenate([r["t"] for r in recs])
    x = np.concatenate([r["f"] for r in recs])
    hits = np.concatenate([r["hits"] for r in recs])
    paths = np.concatenate([r["paths"] for r in recs])
    group = np.concatenate([np.full(len(r["t"]), g) for g, r in enumerate(recs)])
    x = np.column_stack([x, group])
    year = np.array([datetime.fromtimestamp(EPOCH + int(m) * 60, UTC).year for m in t])
    b = hits[:, HIT_NAMES.index("u10d10h24")]
    resolved = (paths[:, 1] >= 0.10) | (paths[:, 2] <= -0.10)
    labels = {
        "先涨 10% 还是先跌 10%（分出胜负的）": np.where(resolved & (b >= 0), b, -1),
        "4 小时后收盘高于提醒价": np.where(np.isfinite(paths[:, 3]), (paths[:, 3] > 0).astype(int), -1),
        "24 小时后收盘高于提醒价": np.where(np.isfinite(paths[:, 4]), (paths[:, 4] > 0).astype(int), -1),
        "T 先涨 20% 没先跌 10%": hits[:, HIT_NAMES.index("u20d10h24")].astype(int),
    }
    for name, y in labels.items():
        print(f"\n== {name} ==")
        for test_year in range(2023, 2027):
            train = (year < test_year) & (y >= 0)
            test = (year == test_year) & (y >= 0)
            model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
            model.fit(x[train], y[train])
            p = model.predict_proba(x[test])[:, 1]
            yt = y[test]
            top = p >= np.quantile(p, 0.8)
            print(f"  {test_year}（训练 {train.sum()} 条，预测 {test.sum()} 条）AUC {_auc(p, yt):.3f}，"
                  f"全部 {yt.mean():.3f}，模型最看好的 20% {yt[top].mean():.3f}，最不看好的 20% "
                  f"{yt[p <= np.quantile(p, 0.2)].mean():.3f}")


def cmd_verify(args) -> None:
    """用真实检测器（DormantDetector.add_candle，config/default 的 dormant 段）在提醒最多的合约上跑同一份 K 线，
    与研究脚本「第 1 波不报」时剩下的提醒（两组的第 2 波起）逐条对拍。只比连续有数据、且已过预热的区间。"""
    from price_alert.common.models import Candle
    from price_alert.config import load_config
    from price_alert.detectors.dormant.detector import DormantDetector

    rules = load_config(REPO / "config" / "default").dormant.rules()
    assert all(rule.silent_first_wave for rule in rules)
    symbols = json.loads((OUT / "symbols.json").read_text(encoding="utf-8"))
    recs = {name: load(name) for name in ("main", "slow")}
    expected: dict[str, set] = {}
    for name, rec in recs.items():
        keep = rec["wave"] >= 2
        for sym, t in zip(rec["sym"][keep], rec["t"][keep], strict=True):
            expected.setdefault(symbols[sym], set()).add((name, EPOCH + int(t) * 60 + 60))
    since = int(datetime.fromisoformat(args.since).replace(tzinfo=UTC).timestamp())
    top = sorted(expected, key=lambda s: -sum(t >= since for _, t in expected[s]))[: args.symbols]
    contracts = load_contracts()
    total = mismatched = 0
    for symbol in top:
        series = load_series(symbol, _multiplier(contracts[symbol]))
        covered = series.covered.copy()
        covered[: _last_jump(series.close)] = False
        covered[: max(0, (since - series.t0) // 60)] = False
        got: set = set()
        judged: list[tuple[int, int]] = []
        # 每段连续有数据的区间单独建一个检测器：研究里没数据的分钟不判定，检测器则会补平线。
        edges = np.flatnonzero(np.diff(np.concatenate([[0], covered.astype(np.int8), [0]])))
        for lo, hi in zip(edges[::2], edges[1::2], strict=True):
            warm = max(rule.history_minutes for rule in rules) + 1
            if hi - lo <= warm:
                continue
            detector = DormantDetector(rules)
            candles = [Candle(datetime.fromtimestamp(series.t0 + 60 * i, UTC), float(series.open[i]),
                              float(series.high[i]), float(series.low[i]), float(series.close[i]),
                              float(series.quote[i])) for i in range(lo, hi)]
            detector.add_symbol(symbol, candles[:warm], 0.0, quanto_multiplier=1.0)
            for candle in candles[warm:]:
                for alert in detector.add_candle(symbol, candle):
                    got.add((alert.group.value, int(alert.timestamp.timestamp())))
            # 预热之后再留一天：研究的冷却状态跨过缺口延续，检测器从空白开始，前一天内可能不同。
            judged.append((series.t0 + 60 * (lo + warm + DAY), series.t0 + 60 * hi))

        def inside(item, spans=judged):
            return any(a <= item[1] < b for a, b in spans)

        want = {item for item in expected[symbol] if inside(item)}
        got = {item for item in got if inside(item)}
        total += len(want)
        mismatched += len(want ^ got)
        print(f"{symbol}: 研究 {len(want)} 条，检测器 {len(got)} 条，不一致 {len(want ^ got)}", flush=True)
        for item in sorted(want ^ got, key=lambda x: x[1])[:5]:
            print(f"    {'只有研究' if item in want else '只有检测器'} {item[0]} "
                  f"{datetime.fromtimestamp(item[1], UTC):%Y-%m-%d %H:%M}")
    print(f"合计 {total} 条，不一致 {mismatched} 条")


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = y == 1
    n1 = pos.sum()
    n0 = len(y) - n1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=14)
    p = sub.add_parser("explore")
    p.add_argument("--label", default="u20d10h24", choices=HIT_NAMES)
    sub.add_parser("confirm")
    sub.add_parser("evaluate")
    sub.add_parser("ceiling")
    p = sub.add_parser("verify")
    p.add_argument("--symbols", type=int, default=8)
    p.add_argument("--since", default="2025-07-01", help="只对拍这一天（UTC）之后，逐分钟跑真实检测器很慢")
    args = parser.parse_args()
    {"extract": cmd_extract, "explore": cmd_explore, "confirm": cmd_confirm,
     "evaluate": cmd_evaluate, "verify": cmd_verify,
     "ceiling": cmd_ceiling}[args.cmd](args)


if __name__ == "__main__":
    main()
