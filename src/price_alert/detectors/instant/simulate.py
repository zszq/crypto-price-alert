"""合成行情验证瞬时异动配置：每个启用的观察窗口各跑一段平稳后跳变的行情，正常时每个窗口恰好产生一条提醒。"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from price_alert.assembly import build_detector, build_windows
from price_alert.common.models import INTERVAL_SECONDS, Candle, PriceTick
from price_alert.detectors.instant.alerts import InstantAlert
from price_alert.detectors.instant.config import InstantConfig
from price_alert.detectors.instant.streak import StreakAlert
from price_alert.detectors.instant.windows import InstantWindow

SYMBOL = "BTC_USDT"
DEMO_ATR = 2.0
_PRICE = 100.0


def simulate_instant(config: InstantConfig) -> list[InstantAlert | StreakAlert]:
    alerts: list[InstantAlert | StreakAlert] = []
    for window in build_windows(config, cooldown_seconds=0):
        alerts.extend(_simulate_window(config, window))
    return alerts


def _demo_atr(window: InstantWindow) -> float:
    """开了 ATR 占比下限时，ATR 要按急拉之后的价格算够占比（留两成余量）；急拉幅度又随 ATR 变大，所以反解。

    急拉到 100 + 1.1 × max(ATR × 倍数, 最低涨跌幅)，要求 ATR ≥ 占比 × 急拉后的价格。
    """
    if window.min_atr_percent is None:
        return DEMO_ATR
    share = window.min_atr_percent / 100 * 1.2
    slope = share * 1.1 * window.trigger_atr_multiple
    if slope >= 1:
        # ATR 倍数与占比都很高时，涨得越多占比越低，永远够不上；合成行情造不出来，直说而不是静默少一条。
        raise ValueError("min_atr_percent 与 trigger_atr_multiple 同时过高，合成行情无法同时满足")
    return max(DEMO_ATR, share * _PRICE / (1 - slope), share * (_PRICE + 1.1 * window.min_change_percent))


def _build_demo_candles(end: datetime, count: int, interval_seconds: int, atr: float = DEMO_ATR) -> list[Candle]:
    # 每根 K 线高低差恰好为 atr 且收盘不跳空，种子 ATR 因此确定等于 atr。
    half_range = atr / 2
    return [
        Candle(
            end - timedelta(seconds=interval_seconds * (count - index)),
            100.0,
            100.0 + half_range,
            100.0 - half_range,
            100.0,
        )
        for index in range(count)
    ]


def _simulate_window(config: InstantConfig, window: InstantWindow) -> list[InstantAlert | StreakAlert]:
    interval_seconds = INTERVAL_SECONDS[config.candle_interval]
    # 每个窗口用只含它自己的检测器：要验证的是这个窗口的门槛能否被满足，不能让另一个窗口先提醒掩盖问题。
    detector = build_detector(config, windows=[window], streak=False)

    # 让异动恰好从 K 线边界开始：异动秒全部落在同一根未收盘 K 线里，不会被提前计入 ATR 而削弱倍数，
    # 同时之前的平稳 K 线按时收盘，ATR 始终新鲜，结果不随 lookback 等参数变化而失效。
    now = datetime.now(UTC)
    move_start = datetime.fromtimestamp(int(now.timestamp()) // interval_seconds * interval_seconds, tz=UTC)
    flat_start = move_start - timedelta(seconds=window.lookback_seconds + 1)
    history_end = datetime.fromtimestamp(
        int(flat_start.timestamp()) // interval_seconds * interval_seconds,
        tz=UTC,
    )
    atr = _demo_atr(window)
    detector.add_symbol(
        SYMBOL,
        _build_demo_candles(history_end, config.atr_period + 1, interval_seconds, atr),
        1_000_000_000,
    )

    # 每秒成交笔数要足以让一个观察窗口满足 min_window_trades；取偶数，平稳段每秒一高一低成对成交。
    trades_per_second = max(2, math.ceil(window.min_window_trades / window.lookback_seconds))
    trades_per_second += trades_per_second % 2

    def ticks_at(second: datetime, prices: list[float], label: str) -> list[PriceTick]:
        return [
            PriceTick(SYMBOL, price, 1.0, second + timedelta(milliseconds=index), f"{label}-{index}")
            for index, price in enumerate(prices)
        ]

    # 平稳段每秒在种子 ATR 的上下沿各成交一半：每秒均价仍是 100（窗口涨跌为 0），K 线波幅却保持在种子 ATR，
    # ATR 不衰减。全在 100 成交时，ATR 周期短或窗口长（跨几十根 K 线）会把 ATR 衰减到占比门槛以下，模拟就报不出来。
    swing = [100.0 + atr / 2, 100.0 - atr / 2] * (trades_per_second // 2)
    for offset in range(window.lookback_seconds + 1):
        for tick in ticks_at(flat_start + timedelta(seconds=offset), swing, f"flat-{offset}"):
            detector.add_tick(tick)

    # ATR 保持在种子值，位移按它算就能满足 ATR 倍数；_demo_atr 已保证急拉后的占比也够。
    moved_price = 100.0 + max(atr * window.trigger_atr_multiple, window.min_change_percent) * 1.1
    alerts: list[InstantAlert | StreakAlert] = []
    # 多送一秒用于结算最后一个确认桶，与真实行情的完整秒检测保持一致。
    moved = [moved_price] * trades_per_second
    for offset in range(window.confirmation_seconds + 1):
        for tick in ticks_at(move_start + timedelta(seconds=offset), moved, f"demo-{offset}"):
            alerts.extend(detector.add_tick(tick))
    return alerts
