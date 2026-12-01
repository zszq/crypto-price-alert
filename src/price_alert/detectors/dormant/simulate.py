"""合成行情验证冷门启动配置：之前 24 小时少量成交、一字横盘，之后一段拉升，每个启用的参数组恰好产生一条提醒。

第 1 波不报的组，拉升按同样的速度、后半窗口的成交额继续下去，直到报出第 2 波（第 N 波或跟踪补报）。
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from price_alert.assembly import build_dormant_detector
from price_alert.common.models import Candle
from price_alert.detectors.dormant.alerts import DormantAlert
from price_alert.detectors.dormant.config import DormantConfig
from price_alert.detectors.dormant.rule import CALM_MINUTES, PRIOR_MINUTES, DormantRule, late_minutes

SYMBOL = "BTC_USDT"
_PRICE = 100.0


def simulate_dormant(config: DormantConfig) -> list[DormantAlert]:
    # 每组单独用一个只含该组的检测器跑：同一段合成行情可能同时满足两组，合在一起就不是每组恰好一条了。
    return [alert for rule in config.rules() for alert in _simulate_rule(rule)]


def _flat(rule: DormantRule, start: datetime, quote: float, change: float) -> list[Candle]:
    """涨前的横盘：一字不动（倍数无穷大）；设了涨前波动下限时，最后 CALM_MINUTES 分钟在 _PRICE 上下来回跳，
    平均每分钟波幅落在下限与上限（及涨幅 ÷ 倍数门槛）之间，最后一根收在 _PRICE。"""
    count = rule.history_minutes
    floor = rule.min_pre_volatility_percent
    if floor <= 0:
        return [Candle(start + timedelta(minutes=i), _PRICE, _PRICE, _PRICE, _PRICE, quote) for i in range(count)]
    ceiling = rule.max_pre_volatility_percent if rule.max_pre_volatility_percent is not None else math.inf
    if rule.min_calm_multiple > 0:
        ceiling = min(ceiling, change / rule.min_calm_multiple)
    target = min(floor * 1.5, (floor + ceiling) / 2)
    # 来回跳 r：上跳一分钟波幅 r，下跳 r ÷ (1 + r)，平均略低于 r；按平均值反推，使平均正好是 target。
    jump = _zigzag_step(target / 100)
    candles = []
    previous = _PRICE
    for i in range(count):
        high_side = i >= count - CALM_MINUTES and (count - 1 - i) % 2 == 1
        close = _PRICE * (1 + jump) if high_side else _PRICE
        candles.append(Candle(start + timedelta(minutes=i), previous, max(previous, close), min(previous, close),
                              close, quote))
        previous = close
    return candles


def _zigzag_step(average: float) -> float:
    """上下来回跳时平均每分钟波幅为 average（比例）的跳幅 r：(r + r / (1 + r)) / 2 = average。"""
    # r² + (2 − 2a) r − 2a = 0 的正根。
    b = 2 - 2 * average
    return (-b + math.sqrt(b * b + 8 * average)) / 2


def _simulate_rule(rule: DormantRule) -> list[DormantAlert]:
    # 拉升过程中条件可能在最后一分钟之前就满足，之后继续上涨还可能报第 N 波；模拟只验证会报出第一条，报出即停。
    detector = build_dormant_detector([rule])
    now = int(datetime.now(UTC).timestamp())
    launch_start = datetime.fromtimestamp(now - now % 60, tz=UTC) - timedelta(minutes=rule.window_minutes)
    # 横盘段要覆盖判定所需的全部历史，拉升的第一分钟就能判定。
    flat_start = launch_start - timedelta(minutes=rule.history_minutes)
    # 每分钟的成交额按之前 24 小时合计为冷门门槛的一半分摊。
    prior_quote = rule.max_prior_quote / 2 / PRIOR_MINUTES
    # 窗口涨幅取门槛的 1.5 倍（不超过单分钟上限 × 窗口，配置已保证够门槛）。
    change = min(
        rule.min_change_percent * 1.5,
        (rule.min_change_percent + 100) / 2,
        rule.window_minutes * rule.max_minute_change_percent,
    )
    if rule.min_pre_volatility_percent > 0 and rule.min_calm_multiple > 0:
        # 涨前波动不能低于下限，倍数门槛又要求涨幅 ≥ 涨前波动 × 倍数：下限 × 倍数高于上面的涨幅时，
        # 横盘段在下限与涨幅 ÷ 倍数之间没有取值，模拟报不出来；
        # 把涨幅提到下限 × 倍数的 1.5 倍（同样不超单分钟上限 × 窗口）。
        change = max(
            change,
            min(
                rule.min_pre_volatility_percent * rule.min_calm_multiple * 1.5,
                rule.window_minutes * rule.max_minute_change_percent,
            ),
        )
    flat = _flat(rule, flat_start, prior_quote, change)
    detector.add_symbol(SYMBOL, flat, rule.max_prior_quote / 2, quanto_multiplier=1.0)

    # 窗口每分钟都有成交，成交额（同时满足量比）取门槛的 1.5 倍，逐分钟等额上涨、无影线、收在最高价：
    # 效率为 1、回落为 0。单分钟涨幅为总涨幅 ÷ 窗口，配置已保证不超上限。
    window_quote = max(rule.min_window_quote, rule.min_volume_ratio * prior_quote * rule.window_minutes, 1.0) * 1.5
    step = _PRICE * change / 100 / rule.window_minutes
    # 后半窗口每分钟放大 late_scale 倍，使后半成交额占比为门槛的 1.5 倍以上（门槛 < 1 由配置保证）；
    # 最后一分钟成交额也取门槛的 1.5 倍。只加不减，窗口成交额照样满足。
    late = late_minutes(rule.window_minutes)
    early = rule.window_minutes - late
    share = min(rule.min_late_quote_share * 1.5, (rule.min_late_quote_share + 1) / 2)
    late_scale = max(1.0, share * early / (late * (1 - share))) if early else 1.0
    base_quote = window_quote / rule.window_minutes
    late_quote = max(base_quote * late_scale, rule.min_last_minute_quote * 1.5)
    alerts: list[DormantAlert] = []
    # 第 1 波不报时要接着涨：第 N 波在冷却内、跟踪补报在跟踪期内，取两者较长的一段足够涨出步长。
    extra = max(rule.cooldown_minutes, rule.follow_minutes if rule.follow_step_percent is not None else 0)
    for index in range(rule.window_minutes + (extra if rule.silent_first_wave else 0)):
        open_price = _PRICE + step * index
        close_price = open_price + step
        candle = Candle(
            launch_start + timedelta(minutes=index),
            open_price,
            close_price,
            open_price,
            close_price,
            late_quote if index >= early else base_quote,  # 窗口之后的继续拉升都按后半窗口的成交额
        )
        alerts.extend(detector.add_candle(SYMBOL, candle))
        if alerts:
            break
    return alerts
