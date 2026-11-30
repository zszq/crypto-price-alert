"""第九轮（PLAN.md 第九轮）的公共部分：给提醒补上提醒后 15 / 30 / 60 分钟的不分方向动能标签。

rows8 的标签只到入场后 300 秒（逐笔成交），第九轮要看动能持续多久，更长的部分改用下载站 1 分钟 K 线：
1 分钟粒度对 15 分钟以上的幅度足够，重放逐笔成交要再跑几小时。
入场仍是提醒后 5 秒的成交价 e5（与第八轮相同）；入场所在的那一分钟含提醒之前的急动，不计入，
入场到下一个整分钟之间由逐笔的 300 秒标签（mfe / mae）覆盖。
"""

from __future__ import annotations

import numba as nb
import numpy as np
from common import ALL_MONTHS, load_klines
from r8 import OUT, Table

OUT9 = OUT.parent / "r9"
KCACHE = OUT9 / "kline"
HORIZONS = (15, 30, 60)
DELAY = 5.0
EARLY = 300.0  # rows8 逐笔标签覆盖的秒数，「持续」从这之后算


def next_month(month: str) -> str:
    year, mon = int(month[:4]), int(month[4:])
    return f"{year + 1}01" if mon == 12 else f"{year}{mon + 1:02d}"


def klines(stem: str) -> np.ndarray:
    """本月加下月 K 线（月末的提醒要看到下个月前一小时），列为 开盘时间、高、低、收；缓存成 npy。"""
    path = KCACHE / f"{stem}.npy"
    if path.exists():
        return np.load(path)
    sym, month = stem.rsplit("-", 1)
    parts = [load_klines(sym, month), load_klines(sym, next_month(month))]
    k = np.concatenate([p for p in parts if len(p)]) if any(len(p) for p in parts) else np.empty((0, 6))
    out = k[:, [0, 3, 4, 2]] if len(k) else np.empty((0, 4))
    if len(out):
        out = out[np.argsort(out[:, 0], kind="stable")]
        out = out[np.r_[True, np.diff(out[:, 0]) > 0]]
    KCACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


@nb.njit(cache=True)
def _excursions(kt, kh, kl, kc, start, base, end):
    """[start, end) 秒内开盘的整分钟 K 线：相对 base 的最高涨幅、最大跌幅（%，都为正数）、最后一根收盘价。

    最后一根不足（数据没覆盖到 end 之前一分钟）时整行为 NaN，免得月末、下架前的提醒按半截数据算。"""
    n = len(start)
    up = np.full(n, np.nan)
    dn = np.full(n, np.nan)
    close = np.full(n, np.nan)
    for k in range(n):
        b = base[k]
        if not (b > 0):
            continue
        m0 = np.ceil(start[k] / 60.0) * 60.0
        m1 = np.floor(end[k] / 60.0) * 60.0  # 最后一根的开盘时间 < m1，收盘不晚于 end
        if m1 <= m0 or len(kt) == 0 or kt[-1] < m1 - 60.0:
            continue
        i = np.searchsorted(kt, m0)
        hi, lo, last = -1.0, 1e300, np.nan
        while i < len(kt) and kt[i] < m1:
            if kh[i] > hi:
                hi = kh[i]
            if kl[i] < lo:
                lo = kl[i]
            last = kc[i]
            i += 1
        if hi < 0:
            # 整段没有 K 线（下载站缺分钟）：价格没变，按 0 计
            up[k], dn[k], close[k] = 0.0, 0.0, b
            continue
        up[k] = max(0.0, (hi / b - 1.0) * 100.0)
        dn[k] = max(0.0, (1.0 - lo / b) * 100.0)
        close[k] = last
    return up, dn, close


def long_labels(stems: np.ndarray, t: np.ndarray, direction: np.ndarray, e5: np.ndarray, rd: np.ndarray,
                mfe: np.ndarray, mae: np.ndarray) -> dict[str, np.ndarray]:
    """每条提醒的长时标签（不分方向的放在前面，顺提醒方向的只供报告）：

    - amp{H}：入场后 H 分钟内任一方向的最大幅度（%）；
    - disp{H}：第 H 分钟价格离入场价的距离（%，不分方向）；
    - late{H}：从入场后 5 分钟的价格起，到第 H 分钟为止任一方向的最大幅度（%），衡量头 5 分钟之后还有没有动能；
    - fwd{H}：第 H 分钟顺提醒方向的收益（%），区分延续与反转。
    """
    n = len(t)
    out = {f"{k}{h}": np.full(n, np.nan, np.float32) for h in HORIZONS for k in ("amp", "disp", "late", "fwd")}
    start = t + DELAY
    e5 = e5.astype(float)
    p5 = e5 * (1 + direction * rd[:, 5].astype(float) / 100.0)  # rd 第 6 列是 300 秒
    early = np.maximum(mfe[:, 2], mae[:, 2]).astype(float)  # 300 秒内逐笔的最大幅度
    order = np.argsort(stems, kind="stable")
    s_sorted = stems[order]
    cuts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1], True])
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        idx = order[a:b]
        k = klines(str(s_sorted[a]))
        if not len(k):
            continue
        kt, kh, kl, kc = (np.ascontiguousarray(k[:, j]) for j in range(4))
        for h in HORIZONS:
            end = start[idx] + h * 60.0
            up, dn, close = _excursions(kt, kh, kl, kc, start[idx], e5[idx], end)
            amp = np.fmax(np.fmax(up, dn), early[idx])
            out[f"amp{h}"][idx] = np.where(np.isfinite(up), amp, np.nan)
            out[f"disp{h}"][idx] = np.abs(close / e5[idx] - 1) * 100.0
            out[f"fwd{h}"][idx] = direction[idx] * (close / e5[idx] - 1) * 100.0
            lu, ld, _ = _excursions(kt, kh, kl, kc, start[idx] + EARLY, p5[idx], end)
            out[f"late{h}"][idx] = np.fmax(lu, ld)
    return out


def with_long(tab: Table) -> Table:
    if not len(tab):
        return tab
    extra = long_labels(tab["stem"].astype(str), tab["t"].astype(float), tab["dir"].astype(float), tab["e5"],
                        tab["rd"], tab["mfe"], tab["mae"])
    return Table(dict(tab.cols) | extra)


def month_index(month: str) -> int:
    return ALL_MONTHS.index(month)


@nb.njit(cache=True)
def _wilder(high, low, close, period):
    n = len(close)
    atr = np.full(n, np.nan)
    if n <= period:
        return atr
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    s = 0.0
    for i in range(period):
        s += tr[i]
    atr[period - 1] = s / period
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    return atr


def atr_percent_at(stems: np.ndarray, t: np.ndarray, price: np.ndarray, period: int = 14) -> np.ndarray:
    """t 时刻的 ATR 占比（%）：只用 t 所在分钟之前已收盘的 1 分钟 K 线，口径同检测器（下载站 K 线缺分钟时不补平线，略有出入）。"""
    out = np.full(len(t), np.nan)
    order = np.argsort(stems, kind="stable")
    s_sorted = stems[order]
    cuts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1], True])
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        idx = order[a:b]
        k = klines(str(s_sorted[a]))
        if len(k) <= period:
            continue
        atr = _wilder(k[:, 1], k[:, 2], k[:, 3], period)
        j = np.searchsorted(k[:, 0], np.floor(t[idx] / 60) * 60, side="left") - 1  # 所在分钟之前的最后一根
        ok = j >= 0
        vals = np.full(len(idx), np.nan)
        vals[ok] = atr[j[ok]] / price[idx][ok] * 100.0
        out[idx] = vals
    return out
