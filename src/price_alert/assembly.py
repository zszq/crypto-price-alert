"""按配置组装检测器与 REST 客户端。

实时监控、simulate 与 replay 三个入口共用这里的组装逻辑：新增检测参数时只需改这一处，
各入口也因此不必为了拿到检测器而依赖实时编排模块 service。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from price_alert.common.models import INTERVAL_SECONDS
from price_alert.config import AppConfig
from price_alert.detection import MonitoredDetector
from price_alert.detectors.dormant.detector import DormantDetector, DormantEvaluation
from price_alert.detectors.dormant.rule import DormantRule
from price_alert.detectors.instant.alerts import NAME as INSTANT_NAME
from price_alert.detectors.instant.config import InstantConfig
from price_alert.detectors.instant.detector import InstantDetector
from price_alert.detectors.instant.streak import StreakRule
from price_alert.detectors.instant.windows import InstantWindow, WindowEvaluation
from price_alert.detectors.launch.alerts import LABELS as LAUNCH_LABELS
from price_alert.detectors.launch.detector import LaunchDetector, LaunchEvaluation
from price_alert.detectors.launch.rule import LaunchRule
from price_alert.detectors.trend.config import TrendConfig
from price_alert.detectors.trend.detector import TrendDetector, TrendEvaluation
from price_alert.detectors.trend.pattern import TrendRule
from price_alert.exchange.gate import GateRestClient, RateLimiter
from price_alert.exchange.universe import VolumeRange


def build_windows(instant: InstantConfig, cooldown_seconds: int | None = None) -> list[InstantWindow]:
    """按配置生成启用的观察窗口，从短到长：同一秒几个窗口都提醒时，更紧迫的短窗口提醒排在前面，
    共用冷却下同一秒同方向只报排在最前的，与研究报告第二十五节的回测同一顺序。

    cooldown_seconds 覆盖全部窗口的冷却，供 simulate 这类不需要冷却的场景使用。
    """
    return [
        InstantWindow(
            name=name,
            lookback_seconds=window.lookback_seconds,
            trigger_atr_multiple=window.trigger_atr_multiple,
            min_change_percent=window.min_change_percent,
            confirmation_seconds=window.confirmation_seconds,
            min_window_trades=window.min_window_trades,
            cooldown_seconds=window.cooldown_seconds if cooldown_seconds is None else cooldown_seconds,
            min_atr_percent=window.min_atr_percent,
            cooldown_per_direction=window.cooldown_per_direction,
        )
        for name, window in instant.windows()
    ]


def build_detector(
    instant: InstantConfig,
    cooldown_seconds: int | None = None,
    *,
    windows: Sequence[InstantWindow] | None = None,
    observer: Callable[[WindowEvaluation], None] | None = None,
    streak: bool = True,
) -> InstantDetector:
    """按瞬时异动的参数组装；连续提醒只串短窗口的提醒，短窗口关闭时没有。

    streak=False 不追加连续提醒，供 simulate 这类只验证单个窗口门槛的场景使用；
    给了 cooldown_seconds 时也不用共用冷却（simulate 关掉冷却，共用冷却同样不该拦）。
    """
    shared = instant.shared_cooldown_seconds if cooldown_seconds is None else None
    rule: StreakRule | None = None
    short = instant.short_window
    if streak and short.enabled and short.streak.enabled:
        # 相邻两条同向提醒至少隔一个冷却：共用冷却比短窗口自己的冷却长时，间隔按长的算，连续提醒才不会失效。
        gap = max(short.cooldown_seconds, shared or 0) + short.streak.gap_tolerance_seconds
        rule = StreakRule(short.streak.min_alerts, gap)
    return InstantDetector(
        atr_period=instant.atr_period,
        candle_interval_seconds=INTERVAL_SECONDS[instant.candle_interval],
        max_atr_age_seconds=instant.max_atr_age_seconds,
        windows=build_windows(instant, cooldown_seconds) if windows is None else windows,
        observer=observer,
        streak=rule,
        shared_cooldown_seconds=shared,
    )


def build_trend_detector(
    config: TrendConfig,
    *,
    rules: Sequence[TrendRule] | None = None,
    observer: Callable[[TrendEvaluation], None] | None = None,
) -> TrendDetector:
    # rules 覆盖配置中启用的周期，供 simulate 逐个周期单独验证。
    return TrendDetector(config.rules() if rules is None else rules, observer, alert_continuing=config.alert_continuing)


def build_launch_detector(
    rule: LaunchRule,
    *,
    observer: Callable[[LaunchEvaluation], None] | None = None,
) -> LaunchDetector:
    # 一个检测器只判定一个方向；规则由 LaunchSideConfig.to_rule 生成，simulate 可以先调整冷却再传进来。
    return LaunchDetector(rule, observer)


def build_dormant_detector(
    rules: Sequence[DormantRule],
    *,
    observer: Callable[[DormantEvaluation], None] | None = None,
) -> DormantDetector:
    # 现行一组与慢启动一组共用一个检测器（同一份 K 线），规则由 DormantConfig.rules 生成。
    return DormantDetector(rules, observer)


def build_detectors(config: AppConfig) -> list[MonitoredDetector]:
    """实时监控运行的全部检测器，顺序固定为瞬时异动、放量上涨、放量下跌、趋势、冷门启动；
    关闭的检测器不创建，不多订阅、不多拉 K 线。"""
    detectors: list[MonitoredDetector] = []
    instant = config.instant
    if instant.enabled:
        detectors.append(
            MonitoredDetector(
                INSTANT_NAME,
                build_detector(instant),
                instant.candle_interval,
                instant.warmup_candles,
                VolumeRange(instant.min_volume_24h_quote),
            )
        )
    # 放量上涨与放量下跌是两个检测器：各自的门槛、K 线保留长度与合约池（服务按各自的成交额范围增删合约）。
    for direction, side in config.launch.sides():
        launch = build_launch_detector(side.to_rule(direction))
        volume = VolumeRange(side.min_volume_24h_quote, side.max_volume_24h_quote)
        detectors.append(
            MonitoredDetector(LAUNCH_LABELS[direction], launch, launch.warmup_interval, launch.warmup_candles, volume)
        )
    if config.trend.enabled:
        trend = build_trend_detector(config.trend)
        volume = VolumeRange(config.trend.min_volume_24h_quote, config.trend.max_volume_24h_quote)
        detectors.append(MonitoredDetector("K 线趋势", trend, trend.warmup_interval, trend.warmup_candles, volume))
    if config.dormant.enabled:
        dormant = build_dormant_detector(config.dormant.rules())
        volume = VolumeRange(config.dormant.min_volume_24h_quote, config.dormant.max_volume_24h_quote)
        detectors.append(
            MonitoredDetector("冷门启动", dormant, dormant.warmup_interval, dormant.warmup_candles, volume)
        )
    return detectors


def build_rest_client(config: AppConfig) -> GateRestClient:
    # 所有入口共用同一份限速与重试口径，命令行查询也不会绕过令牌桶打满交易所限频。
    gate = config.gate
    return GateRestClient(
        gate.rest_url,
        gate.settle,
        gate.rest_timeout_seconds,
        gate.rest_retries,
        RateLimiter(gate.rest_rate_limit_per_second, gate.rest_rate_limit_burst),
    )
