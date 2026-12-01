"""冷门启动：提醒之后有大行情（不分方向），口径、判据与结果见 dormant_big.md（跑数前写定）。

两组各自的候选参数（涨幅门槛、涨前波动上下限、第 1 波报不报）逐合约按检测器的状态机重放：现行一组沿用 dormant_loosen 的
逐分钟判定（冷却 60 分钟、冷却内条件仍满足且再涨 3% 报第 N 波），慢启动沿用 dormant_slow 的 W60 抽取与 dormant_waves 的
跟踪补报（冷却 120 分钟、再涨 5%/240 分钟）。两组状态互不影响，分别计数后相加即为组合。

用法（仓库根目录，$P 见 README.md）：
  & $P research/launch_trade/dormant_big.py run        # 逐合约重放全部候选，存每周计数
  & $P research/launch_trade/dormant_big.py evaluate   # 选参、PBO、样本外检验
  & $P research/launch_trade/dormant_big.py verify     # config/default 与研究的提醒逐条对拍
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime

import numpy as np
from dormant_calm import _features
from dormant_quality import B_START, DEV_FROM, DEV_TO
from dormant_slow import (
    B3_ACTIVE,
    B3_BODY,
    B3_COOLDOWN,
    B3_JUMP,
    B3_LAST,
    B3_LATE,
    B3_MULTIPLE,
    B3_QUOTE,
    B3_STEP,
    B3_W,
    CALM,
    COOLDOWN,
    FEATURES,
    GATE,
    _cumsum,
    _extract,
)
from dormant_solo import PRE
from dormant_waves import _run
from launch_alerts import BOOTSTRAP, CSCV_BLOCKS
from launch_grid import EPOCH, _multiplier, _rolling_extreme
from load_data import load_contracts
from numba import njit
from paths import RESULTS

OUT = RESULTS / "dormant_big"
DAY = 1440
WEEK = 7 * 86400
WEEK0 = int(datetime(2019, 12, 26, tzinfo=UTC).timestamp()) // WEEK  # 2020-01 之前的那一周
N_WEEKS = 370
SLOW_W = 60
SLOW_FIXED = {"quote": 1e4, "active": 48.0, "jump": 3.0, "er": 0.3, "ratio": 3.0, "late": 0.4, "retrace": 0.3}
UPPER = ("jump", "retrace")
FOLLOW_STEP = 5.0
FOLLOW_MINUTES = 240
COLS = ("alerts", "n", "big", "big10", "dead", "t")
MIN_SHARE = 0.3

MAIN_CHANGES = (8.0, 10.0, 12.0)
MAIN_CAPS = (0.5, math.inf)
SLOW_CHANGES = (6.0, 8.0, 10.0)
SLOW_CAPS = (0.2, math.inf)
FLOORS = (0.0, 0.1, 0.2, 0.3)
SILENTS = (False, True)


def main_configs() -> list[tuple[float, float, float, bool]]:
    return list(itertools.product(MAIN_CHANGES, MAIN_CAPS, FLOORS, SILENTS))


def slow_configs() -> list[tuple[float, float, float, bool]]:
    return [(c, cap, floor, s) for c, cap, floor, s in itertools.product(SLOW_CHANGES, SLOW_CAPS, FLOORS, SILENTS)
            if floor < cap]


# ---------------------------------------------------------------- 重放


@njit(cache=True)
def _main_base(open_, high, low, close, quote, cum_quote, cum_active, cum_uncovered, cum_tr, jump_max, min_change):
    """现行一组除涨幅门槛与涨前波动上下限之外的条件都满足、涨幅 ≥ min_change 的分钟，及其涨幅、涨前波动。"""
    n = len(close)
    window = B3_W
    half = (window + 1) // 2
    out_t = []
    out_c = []
    out_v = []
    for t in range(window + PRE, n):
        s = t - window
        first = s + 1 - PRE
        if cum_uncovered[t + 1] - cum_uncovered[first - 1] != 0:
            continue
        if cum_quote[s + 1] - cum_quote[first] > GATE:
            continue
        q = cum_quote[t + 1] - cum_quote[s + 1]
        if q < B3_QUOTE:
            continue
        change = (close[t] / close[s] - 1) * 100
        if change < min_change or jump_max[t] > B3_JUMP:
            continue
        if cum_active[t + 1] - cum_active[s + 1] < B3_ACTIVE or quote[t] < B3_LAST:
            continue
        if (cum_quote[t + 1] - cum_quote[t + 1 - half]) / q < B3_LATE:
            continue
        vol = (cum_tr[s + 1] - cum_tr[s + 1 - CALM]) / CALM
        if vol > 0 and change / vol < B3_MULTIPLE:
            continue
        body = 0.0
        span = 0.0
        for j in range(s + 1, t + 1):
            body += abs(close[j] - open_[j])
            span += high[j] - low[j]
        if span <= 0 or body / span < B3_BODY:
            continue
        out_t.append(t)
        out_c.append(change)
        out_v.append(vol)
    return np.array(out_t, np.int64), np.array(out_c), np.array(out_v)


@njit(cache=True)
def _main_run(close, idx, change, vol, min_change, cap, floor):
    """现行一组的冷却与第 N 波（与 dormant_loosen._main_alerts 相同），返回提醒下标与波次。"""
    out_t = []
    out_w = []
    last_t = -1
    last_p = 0.0
    wave = 0
    for k in range(len(idx)):
        if change[k] < min_change or vol[k] > cap or vol[k] < floor:
            continue
        t = idx[k]
        if last_t >= 0 and t - last_t < B3_COOLDOWN and close[t] < last_p * (1 + B3_STEP / 100):
            continue
        wave = 1 if (last_t < 0 or t - last_t >= B3_COOLDOWN) else wave + 1
        last_t = t
        last_p = close[t]
        out_t.append(t)
        out_w.append(wave)
    return np.array(out_t, np.int64), np.array(out_w, np.int64)


@njit(cache=True)
def _labels(high, low, close, cum_uncovered, index):
    """每条提醒：24 小时内最大涨幅与最大跌幅够不够 20% / 10%、振幅是否 < 5%、先涨 20% 没先跌 10%；数据不全为 -1。"""
    out = np.full((len(index), 4), -1, np.int8)
    n = len(close)
    for k in range(len(index)):
        t = index[k]
        if t + DAY >= n or cum_uncovered[t + DAY + 1] - cum_uncovered[t] != 0:
            continue
        p = close[t]
        hi = 0.0
        lo = np.inf
        t_res = -1
        for j in range(1, DAY + 1):
            hi = max(hi, high[t + j])
            lo = min(lo, low[t + j])
            if t_res < 0:
                reach, stop = high[t + j] >= p * 1.2, low[t + j] <= p * 0.9
                if reach or stop:
                    t_res = 1 if (reach and not stop) else 0
        up, down = hi / p - 1, lo / p - 1
        out[k, 0] = 1 if (up >= 0.2 or down <= -0.2) else 0
        out[k, 1] = 1 if (up >= 0.1 or down <= -0.1) else 0
        out[k, 2] = 1 if (hi / lo - 1 < 0.05) else 0
        out[k, 3] = max(t_res, 0)
    return out


def _period(minute: np.ndarray) -> np.ndarray:
    return np.where((minute >= DEV_FROM) & (minute < DEV_TO), 0, np.where(minute < DEV_FROM, 1, 2))


def _count(out: np.ndarray, c: int, minute: np.ndarray, lab: np.ndarray) -> None:
    week = (EPOCH // 60 + minute) * 60 // WEEK - WEEK0
    period = _period(minute)
    ok = lab[:, 0] >= 0
    cols = [np.ones(len(minute)), ok, ok & (lab[:, 0] == 1), ok & (lab[:, 1] == 1), ok & (lab[:, 2] == 1),
            ok & (lab[:, 3] == 1)]
    for j, values in enumerate(cols):
        np.add.at(out[c, :, :, j], (week, period), values.astype(np.float64))


def _symbol(args: tuple[str, float]) -> tuple[np.ndarray, np.ndarray, int] | None:
    symbol, multiplier = args
    prepared = _features(symbol, multiplier)
    if prepared is None:
        return None
    series, cum_quote, cum_active, cum_uncovered, cum_tr, minute_change = prepared
    open_, high, low, close, quote = series.open, series.high, series.low, series.close, series.quote
    base = series.t0 // 60 - EPOCH // 60
    covered = (cum_uncovered[1:] - cum_uncovered[:-1]) == 0
    mains, slows = main_configs(), slow_configs()
    main_out = np.zeros((len(mains), N_WEEKS, 3, len(COLS)))
    slow_out = np.zeros((len(slows), N_WEEKS, 3, len(COLS)))

    idx, change, vol = _main_base(open_, high, low, close, quote, cum_quote, cum_active, cum_uncovered, cum_tr,
                                  _rolling_extreme(minute_change, B3_W, True), min(MAIN_CHANGES))
    for c, (min_change, cap, floor, silent) in enumerate(mains):
        t, wave = _main_run(close, idx, change, vol, min_change, cap, floor)
        if silent:
            t = t[wave >= 2]
        _count(main_out, c, t + base, _labels(high, low, close, cum_uncovered, t))

    ok = covered & np.concatenate([[False], covered[:-1]])
    cum_move = _cumsum(np.nan_to_num(np.where(ok, np.abs(np.diff(close, prepend=close[0])), 0.0)))
    cum_body = _cumsum(np.nan_to_num(np.abs(close - open_)))
    cum_span = _cumsum(np.nan_to_num(high - low))
    sidx, f = _extract(open_, high, low, close, cum_quote, cum_active, cum_uncovered, cum_tr, cum_move, cum_body,
                       cum_span, _rolling_extreme(minute_change, SLOW_W, True), _rolling_extreme(high, SLOW_W, True),
                       SLOW_W)
    passed = np.ones(len(sidx), np.bool_)
    for name, value in SLOW_FIXED.items():
        column = f[:, FEATURES.index(name)]
        passed &= column <= value if name in UPPER else column >= value
    s_change, s_vol = f[:, FEATURES.index("change")], f[:, FEATURES.index("vol")]
    for c, (min_change, cap, floor, silent) in enumerate(slows):
        cond = np.zeros(len(close), np.bool_)
        cond[sidx[passed & (s_change >= min_change) & (s_vol <= cap) & (s_vol >= floor)]] = True
        t, wave = _run(close, cond, covered, 0, FOLLOW_STEP, FOLLOW_MINUTES, COOLDOWN)
        if silent:
            t = t[wave >= 2]
        _count(slow_out, c, t + base, _labels(high, low, close, cum_uncovered, t))
    return main_out, slow_out, int(len(close) - 1 + base)


def cmd_run(args) -> None:
    contracts = load_contracts()
    jobs = [(s, _multiplier(contracts[s])) for s in sorted(contracts) if _multiplier(contracts[s])]
    if args.limit:
        jobs = jobs[: args.limit]
    main_total = slow_total = None
    last = 0
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for done, result in enumerate(executor.map(_symbol, jobs, chunksize=2), 1):
            if result is not None:
                m, s, end = result
                main_total = m if main_total is None else main_total + m
                slow_total = s if slow_total is None else slow_total + s
                last = max(last, end)
            if done % 100 == 0:
                print(f"{done}/{len(jobs)} {time.time() - started:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "weekly.npz", main=main_total, slow=slow_total, last=last)
    print(f"完成 {time.time() - started:.0f}s")


# ---------------------------------------------------------------- 选参与检验


def _scores(x: np.ndarray, days: float) -> dict:
    r = {name: x[..., i] for i, name in enumerate(COLS)}

    def div(a, b):
        return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=np.asarray(b) > 0)

    return {"per_day": r["alerts"] / days, "G": div(r["big"], r["n"]), "G10": div(r["big10"], r["n"]),
            "dead": div(r["dead"], r["n"]), "T": div(r["t"], r["n"]), "big_per_day": r["big"] / days}


def _combine(main: np.ndarray, slow: np.ndarray) -> np.ndarray:
    """main（主组, ..., 列）与 slow（慢组, ..., 列）相加成（主组 × (慢组 + 关闭), ..., 列）。"""
    off = np.zeros((1, *slow.shape[1:]))
    slow = np.concatenate([slow, off])
    return (main[:, None] + slow[None]).reshape(-1, *main.shape[1:])


def _eligible(s: dict, base: int) -> np.ndarray:
    return (s["per_day"] >= MIN_SHARE * s["per_day"][base]) & np.isfinite(s["G"])


def _pick(s: dict, base: int) -> int:
    return int(np.argmax(np.where(_eligible(s, base), s["G"], -np.inf)))


def _cscv(main: np.ndarray, slow: np.ndarray, base: int) -> float:
    """main/slow：（组，周，列），只含选参期的周。"""
    blocks = np.array_split(np.arange(main.shape[1]), CSCV_BLOCKS)
    m_sums = np.array([main[:, b].sum(1) for b in blocks])
    s_sums = np.array([slow[:, b].sum(1) for b in blocks])
    lengths = np.array([len(b) for b in blocks])
    logits = []
    for chosen in itertools.combinations(range(CSCV_BLOCKS), CSCV_BLOCKS // 2):
        mask = np.zeros(CSCV_BLOCKS, np.bool_)
        mask[list(chosen)] = True
        s_in = _scores(_combine(m_sums[mask].sum(0), s_sums[mask].sum(0)), lengths[mask].sum() * 7.0)
        s_out = _scores(_combine(m_sums[~mask].sum(0), s_sums[~mask].sum(0)), lengths[~mask].sum() * 7.0)
        best = _pick(s_in, base)
        score = np.where(_eligible(s_out, base), s_out["G"], -np.inf)
        rank = (np.sum(score < score[best]) + 0.5 * (np.sum(score == score[best]) - 1) + 1) / (len(score) + 1)
        logits.append(math.log(rank / (1 - rank)))
    return float(np.mean(np.array(logits) <= 0))


def _describe(k: int) -> dict:
    mains, slows = main_configs(), slow_configs()
    m, s = divmod(k, len(slows) + 1)

    def side(cfg):
        change, cap, floor, silent = cfg
        return {"change": change, "vol_cap": None if math.isinf(cap) else cap, "vol_floor": floor, "silent": silent}

    return {"main": side(mains[m]), "slow": None if s == len(slows) else side(slows[s])}


def cmd_evaluate(args) -> None:
    with np.load(OUT / "weekly.npz") as data:
        main, slow, last = data["main"], data["slow"], int(data["last"])
    mains, slows = main_configs(), slow_configs()
    base = mains.index((8.0, 0.5, 0.0, False)) * (len(slows) + 1) + slows.index((6.0, 0.2, 0.0, False))
    fd = mains.index((8.0, 0.5, 0.0, True)) * (len(slows) + 1) + slows.index((6.0, 0.2, 0.0, True))
    a_from = int((datetime(2020, 1, 1, tzinfo=UTC).timestamp() - EPOCH) // 60)
    days = {"dev": (DEV_TO - DEV_FROM) / DAY, "A": (DEV_FROM - a_from) / DAY,
            "B": 9 + (EPOCH + last * 60 - B_START.timestamp()) / 86400}
    days["A+B"] = days["A"] + days["B"]
    per = {"dev": [0], "A": [1], "B": [2], "A+B": [1, 2]}
    scores = {name: _scores(_combine(main[:, :, p].sum((1, 2)), slow[:, :, p].sum((1, 2))), days[name])
              for name, p in per.items()}
    dev = scores["dev"]
    pick = _pick(dev, base)
    dev_weeks = main[:, :, 0].sum(0)[:, 0] + slow[:, :, 0].sum(0)[:, 0] > 0
    pbo = _cscv(main[:, dev_weeks, 0], slow[:, dev_weeks, 0], base)
    hold_m = main[:, :, 1] + main[:, :, 2]
    hold_s = slow[:, :, 1] + slow[:, :, 2]
    weeks = hold_m.sum((0, 2)) + hold_s.sum((0, 2)) > 0
    m_idx, s_idx = divmod(pick, len(slows) + 1)
    mb, sb = divmod(base, len(slows) + 1)
    off = np.zeros((hold_s.shape[1], len(COLS)))

    def series(m, s):
        return hold_m[m] + (off if s == len(slows) else hold_s[s])

    pair = np.stack([series(mb, sb), series(m_idx, s_idx)])[:, weeks]
    rng = np.random.default_rng(20261201)
    diffs = []
    for _ in range(BOOTSTRAP):
        w = np.bincount(rng.integers(0, pair.shape[1], pair.shape[1]), minlength=pair.shape[1]).astype(np.float64)
        x = np.einsum("cwk,w->ck", pair, w)
        g = x[:, COLS.index("big")] / x[:, COLS.index("n")]
        diffs.append(g[1] - g[0])
    p_boot = float(np.mean(np.array(diffs) <= 0))
    ab, a, b = scores["A+B"], scores["A"], scores["B"]
    checks = {
        "1 PBO < 0.5": pbo < 0.5,
        "2 A+B 的 G 更高且自助法 p < 0.05": bool(ab["G"][pick] > ab["G"][base] and p_boot < 0.05),
        "2 A、B 各自 G 不低于基准": bool(a["G"][pick] >= a["G"][base] and b["G"][pick] >= b["G"][base]),
        "3 A+B 的 G10 不低于基准 − 0.01": bool(ab["G10"][pick] >= ab["G10"][base] - 0.01),
        "4 样本外 B 每天 ≥ 1 条": bool(b["per_day"][pick] >= 1),
    }
    report = {"pick": _describe(pick), "eligible": int(_eligible(dev, base).sum()), "pbo": pbo, "p_boot": p_boot,
              "checks": checks, "passed": all(checks.values()), "days": days}
    rows = (("基准（fd04a40 之前）", base), ("fd04a40", fd), ("选中", pick))
    for name, s in scores.items():
        report[name] = {tag: {k: float(v[i]) for k, v in s.items()} for tag, i in rows}
    order = np.argsort(-np.where(_eligible(dev, base), dev["G"], -np.inf))[:10]
    report["top10"] = [{**_describe(int(i)), "dev_G": float(dev["G"][i]), "dev_per_day": float(dev["per_day"][i])}
                       for i in order]
    (OUT / "evaluate.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"选参期满足限制的 {report['eligible']} 组；选中 {report['pick']}")
    for name, s in scores.items():
        print(f"== {name}（{days[name]:.0f} 天）")
        for tag, i in rows:
            print(f"  {tag:14s} {s['per_day'][i]:5.2f}/天 G {s['G'][i]:.3f} G10 {s['G10'][i]:.3f} "
                  f"死提醒 {s['dead'][i]:.3f} T {s['T'][i]:.3f} 大行情/天 {s['big_per_day'][i]:.2f}")
    print(f"PBO {pbo:.2f}，自助法 P(ΔG ≤ 0) = {p_boot:.3f}")
    for k, v in checks.items():
        print(f"  {k}: {'✓' if v else '✗'}")
    print("通过" if report["passed"] else "不通过")
    print("选参期前 10：")
    for row in report["top10"]:
        print(f"  {row}")


# ---------------------------------------------------------------- 对拍

PICK_MAIN = (10.0, math.inf, 0.3, False)
PICK_SLOW = (10.0, math.inf, 0.0, True)


def _research_alerts(symbol: str, multiplier: float) -> set:
    """选中方案在研究口径下的提醒：（组, 距 EPOCH 的分钟，K 线开盘）。"""
    prepared = _features(symbol, multiplier)
    if prepared is None:
        return set()
    series, cum_quote, cum_active, cum_uncovered, cum_tr, minute_change = prepared
    open_, high, low, close, quote = series.open, series.high, series.low, series.close, series.quote
    base = series.t0 // 60 - EPOCH // 60
    covered = (cum_uncovered[1:] - cum_uncovered[:-1]) == 0
    idx, change, vol = _main_base(open_, high, low, close, quote, cum_quote, cum_active, cum_uncovered, cum_tr,
                                  _rolling_extreme(minute_change, B3_W, True), min(MAIN_CHANGES))
    t, _ = _main_run(close, idx, change, vol, *PICK_MAIN[:3])
    out = {("main", int(x + base)) for x in t}
    ok = covered & np.concatenate([[False], covered[:-1]])
    cum_move = _cumsum(np.nan_to_num(np.where(ok, np.abs(np.diff(close, prepend=close[0])), 0.0)))
    sidx, f = _extract(open_, high, low, close, cum_quote, cum_active, cum_uncovered, cum_tr, cum_move,
                       _cumsum(np.nan_to_num(np.abs(close - open_))), _cumsum(np.nan_to_num(high - low)),
                       _rolling_extreme(minute_change, SLOW_W, True), _rolling_extreme(high, SLOW_W, True), SLOW_W)
    passed = np.ones(len(sidx), np.bool_)
    for name, value in SLOW_FIXED.items():
        column = f[:, FEATURES.index(name)]
        passed &= column <= value if name in UPPER else column >= value
    change_s, vol_s = f[:, FEATURES.index("change")], f[:, FEATURES.index("vol")]
    cond = np.zeros(len(close), np.bool_)
    cond[sidx[passed & (change_s >= PICK_SLOW[0]) & (vol_s >= PICK_SLOW[2])]] = True
    t, wave = _run(close, cond, covered, 0, FOLLOW_STEP, FOLLOW_MINUTES, COOLDOWN)
    out |= {("slow", int(x + base)) for x in t[wave >= 2]}
    return out


def cmd_verify(args) -> None:
    from launch_grid import _last_jump
    from load_data import load_series
    from paths import REPO

    from price_alert.common.models import Candle
    from price_alert.config import load_config
    from price_alert.detectors.dormant.detector import DormantDetector

    rules = load_config(REPO / "config" / "default").dormant.rules()
    contracts = load_contracts()
    since = int((datetime.fromisoformat(args.since).replace(tzinfo=UTC).timestamp() - EPOCH) // 60)
    # 按研究口径的提醒数挑合约：先粗算全部合约（只取 since 之后），再取最多的几个逐分钟跑真实检测器。
    counts = {}
    with ProcessPoolExecutor(max_workers=7) as executor:
        symbols = [s for s in sorted(contracts) if _multiplier(contracts[s])]
        results = executor.map(_research_alerts, symbols, [_multiplier(contracts[s]) for s in symbols], chunksize=4)
        for symbol, alerts in zip(symbols, results, strict=True):
            counts[symbol] = sum(t >= since for _, t in alerts)
    total = bad = 0
    for symbol in sorted(counts, key=lambda s: -counts[s])[: args.symbols]:
        want_all = _research_alerts(symbol, _multiplier(contracts[symbol]))
        series = load_series(symbol, _multiplier(contracts[symbol]))
        covered = series.covered.copy()
        covered[: _last_jump(series.close)] = False
        warm = max(rule.history_minutes for rule in rules) + 1
        covered[: max(0, (EPOCH + since * 60 - series.t0) // 60 - warm)] = False
        base = series.t0 // 60 - EPOCH // 60
        got, spans = set(), []
        edges = np.flatnonzero(np.diff(np.concatenate([[0], covered.astype(np.int8), [0]])))
        for lo, hi in zip(edges[::2], edges[1::2], strict=True):
            if hi - lo <= warm:
                continue
            detector = DormantDetector(rules)
            candles = [Candle(datetime.fromtimestamp(series.t0 + 60 * i, UTC), float(series.open[i]),
                              float(series.high[i]), float(series.low[i]), float(series.close[i]),
                              float(series.quote[i])) for i in range(lo, hi)]
            detector.add_symbol(symbol, candles[:warm], 0.0, quanto_multiplier=1.0)
            for candle in candles[warm:]:
                for alert in detector.add_candle(symbol, candle):
                    got.add((alert.group.value, int(alert.timestamp.timestamp()) // 60 - EPOCH // 60 - 1))
            # 预热后再留一天：研究的冷却与跟踪状态跨过缺口延续，检测器从空白开始。
            spans.append((lo + warm + DAY + base, hi + base))

        def inside(item, spans=spans):
            return any(a <= item[1] < b for a, b in spans)

        want = {x for x in want_all if inside(x)}
        got = {x for x in got if inside(x)}
        total += len(want)
        bad += len(want ^ got)
        print(f"{symbol}: 研究 {len(want)} 条，检测器 {len(got)} 条，不一致 {len(want ^ got)}", flush=True)
    print(f"合计 {total} 条，不一致 {bad} 条")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=7)
    sub.add_parser("evaluate")
    p = sub.add_parser("verify")
    p.add_argument("--symbols", type=int, default=6)
    p.add_argument("--since", default="2025-07-01")
    args = parser.parse_args()
    {"run": cmd_run, "evaluate": cmd_evaluate, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    main()
