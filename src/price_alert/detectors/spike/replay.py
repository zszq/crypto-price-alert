"""瞬时异动（含超短提醒的窗口）、短时异动的历史成交回放（cli instant-replay / replay）。

用与实时监控完全相同的检测器逐秒重放一段行情，解释它为什么提醒或没有提醒。

分四步，便于单独测试：plan_replay 只做时间推算，price_alert.detectors.replay.fetch_replay_data 只负责联网取数，
run_replay 离线驱动检测器，render_replay 把结果排成文本。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from price_alert.assembly import build_detector, build_windows
from price_alert.common.formatting import BEIJING_TIME, beijing_time, format_price
from price_alert.common.models import INTERVAL_SECONDS, PriceTick
from price_alert.detectors.replay import ReplayData, ReplayPlan, second_of
from price_alert.detectors.spike.alerts import NAMES, PriceAlert
from price_alert.detectors.spike.config import AtrSpikeConfig
from price_alert.detectors.spike.detector import BASELINE_TOLERANCE_SECONDS
from price_alert.detectors.spike.streak import StreakAlert, StreakRule, describe_streak_rule
from price_alert.detectors.spike.windows import (
    OUTCOME_LABELS,
    Outcome,
    SpikeKind,
    SpikeWindow,
    WindowEvaluation,
    WindowName,
    describe_rule,
    window_label,
)
from price_alert.notify.notifier import format_alert

# 这些结果说明窗口已经进入或越过门槛判定，默认输出只列它们，其余秒只计入统计。
_NOTABLE_OUTCOMES = frozenset(
    {
        Outcome.CONFIRMING,
        Outcome.CARRIED,
        Outcome.MOVE_FADED,
        Outcome.LOW_VOLATILITY,
        Outcome.PRIOR_TREND,
        Outcome.NO_TRADE_BURST,
        Outcome.COOLDOWN,
        Outcome.AFTER_SHORT,
        Outcome.ALERT,
    }
)


@dataclass(frozen=True, slots=True)
class ReplayResult:
    plan: ReplayPlan
    windows: tuple[SpikeWindow, ...]
    evaluations: list[WindowEvaluation]
    alerts: list[PriceAlert | StreakAlert]
    trades_fed: int
    warmup_candles: int
    price_decimals: int | None = None
    streak_rule: StreakRule | None = None
    # 区间内最后一个有成交的秒，没有后续成交来结算、因而缺少判定时才有值。
    unsettled_second: datetime | None = None
    # 回放的是哪一种提醒（瞬时异动 / 短时异动，含超短提醒的窗口时两种都列），输出标题用。
    name: str = ""

    @property
    def mixed(self) -> bool:
        """窗口有不止一种（瞬时异动与超短提醒）：两个「短窗口」要带上种类才分得清。"""
        return len({window.kind for window in self.windows}) > 1


def plan_replay(symbol: str, start: datetime, end: datetime, spike: AtrSpikeConfig) -> ReplayPlan:
    if end <= start:
        raise ValueError("结束时间必须晚于开始时间")
    interval = INTERVAL_SECONDS[spike.candle_interval]
    # 开了附加条件的窗口还要窗口之前的成交（前置走势、1 小时成交暴增），喂入起点按更早的那个留。
    max_lookback = max(max(window.lookback_seconds, window.history_seconds) for window in build_windows(spike))
    earliest = int(start.timestamp()) - max_lookback - BASELINE_TOLERANCE_SECONDS
    feed_start = datetime.fromtimestamp(earliest // interval * interval, tz=BEIJING_TIME)
    warmup_start = feed_start - timedelta(seconds=interval * spike.warmup_candles)
    return ReplayPlan(symbol, start, end, feed_start, warmup_start)


def run_replay(spike: AtrSpikeConfig, plan: ReplayPlan, data: ReplayData) -> ReplayResult:
    """离线驱动检测器；冷却从空白开始，与实时进程当时的冷却状态可能不同。"""
    evaluations: list[WindowEvaluation] = []
    detector = build_detector(spike, observer=evaluations.append)
    # 只用 feed_start 之前已收盘的 K 线：之后的行情全部由成交重建，才与实时监控的 ATR 口径一致。
    seed = [candle for candle in data.candles if candle.timestamp < plan.feed_start]
    # 历史 24h 成交额无从得知，回放也不依赖它，填 0 即可。
    detector.add_symbol(plan.symbol, seed, 0.0, price_decimals=data.price_decimals)

    alerts: list[PriceAlert | StreakAlert] = []
    fed = 0
    last_tick: PriceTick | None = None
    for tick in data.trades:
        if tick.symbol.upper() != plan.symbol or tick.timestamp < plan.feed_start:
            continue
        fed += 1
        last_tick = tick
        alerts.extend(detector.add_tick(tick))

    def in_range(second: datetime) -> bool:
        return plan.start <= second <= plan.end

    # 最后一笔成交所在的秒要等下一笔成交才会结算：它落在区间内说明这一秒没有判定，要标出来，
    # 不能让结果看起来像“没有提醒”。
    unsettled = second_of(last_tick) if last_tick is not None else None

    # 提醒与 ALERT 判定一一对应且顺序相同；按判定所属的秒筛选，而不是按结算它的成交时间，
    # 否则区间两端会多算或漏算。
    fired = iter(item for item in evaluations if item.outcome is Outcome.ALERT)
    kept: list[PriceAlert | StreakAlert] = []
    keep = False
    for alert in alerts:
        # 连续提醒没有自己的判定，紧跟在触发它的短窗口提醒之后，随那条提醒一起取舍。
        if isinstance(alert, PriceAlert):
            keep = in_range(next(fired).second)
        if keep:
            kept.append(alert)
    return ReplayResult(
        plan=plan,
        windows=detector.windows,
        evaluations=[item for item in evaluations if in_range(item.second)],
        alerts=kept,
        trades_fed=fed,
        warmup_candles=len(seed),
        price_decimals=data.price_decimals,
        unsettled_second=unsettled if unsettled is not None and in_range(unsettled) else None,
        streak_rule=detector.streak_rule,
        name="、".join(dict.fromkeys(NAMES[window.kind] for window in detector.windows)),
    )


def _closeness(evaluation: WindowEvaluation, window: SpikeWindow) -> float:
    # 两道门槛是“且”的关系，离触发有多近取决于较弱的那一道，所以取两者达标比例的较小值。
    if evaluation.change_percent is None or evaluation.move_atr is None:
        return 0.0
    return min(
        abs(evaluation.change_percent) / window.min_change_percent,
        evaluation.move_atr / window.trigger_atr_multiple,
    )


def _is_notable(evaluation: WindowEvaluation, window: SpikeWindow) -> bool:
    if evaluation.outcome in _NOTABLE_OUTCOMES:
        return True
    # 笔数检查排在门槛之前，笔数不足但涨跌已达标的秒要单独捞出来，才看得到“差在笔数”。
    return evaluation.outcome is Outcome.FEW_TRADES and _closeness(evaluation, window) >= 1.0


def _key(evaluation: WindowEvaluation) -> tuple[SpikeKind, WindowName]:
    return (evaluation.kind, evaluation.window)


def _format_row(evaluation: WindowEvaluation, window: SpikeWindow, decimals: int | None, mixed: bool = False) -> str:
    parts = [beijing_time(evaluation.second, "%H:%M:%S"), window_label(window, mixed)]
    parts.append(format_price(evaluation.price, decimals) + ("（补齐）" if evaluation.carried else ""))
    if evaluation.change_percent is not None and evaluation.baseline_price is not None:
        assert evaluation.move_atr is not None
        parts.append(f"基准 {format_price(evaluation.baseline_price, decimals)}")
        parts.append(f"{evaluation.change_percent:+.2f}%")
        parts.append(f"{evaluation.move_atr:.2f} ATR")
        parts.append(f"{evaluation.trade_count} 笔")
    if evaluation.confirmed_seconds:
        parts.append(f"确认 {evaluation.confirmed_seconds}/{window.confirmation_seconds}")
    if evaluation.outcome in (Outcome.PRIOR_TREND, Outcome.NO_TRADE_BURST, Outcome.ALERT):
        if window.min_prior_move_percent is not None:
            prior = evaluation.prior_change_percent
            parts.append("此前走势 " + ("历史不足" if prior is None else f"{prior:+.2f}%"))
        if window.min_trade_burst_ratio is not None:
            burst = evaluation.trade_burst_ratio
            parts.append("成交笔数 " + ("不足 1 小时历史" if burst is None else f"{burst:.1f} 倍"))
    if window.min_atr_percent is not None and evaluation.atr is not None and evaluation.outcome in (
        Outcome.LOW_VOLATILITY, Outcome.PRIOR_TREND, Outcome.NO_TRADE_BURST, Outcome.ALERT
    ):
        parts.append(f"ATR 占价格 {evaluation.atr / evaluation.price * 100:.2f}%")
    parts.append(OUTCOME_LABELS[evaluation.outcome])
    return " | ".join(parts)


def _window_summary(
    window: SpikeWindow,
    evaluations: Sequence[WindowEvaluation],
    decimals: int | None,
    mixed: bool = False,
) -> list[str]:
    label = window_label(window, mixed)
    if not evaluations:
        return [f"{label}：区间内没有可评估的秒（没有成交）"]
    counts = Counter(item.outcome for item in evaluations)
    distribution = "、".join(
        f"{OUTCOME_LABELS[outcome]} {counts[outcome]} 秒" for outcome in Outcome if counts[outcome]
    )
    lines = [f"{label}：{distribution}"]
    measured = [item for item in evaluations if item.change_percent is not None]
    if not measured:
        return lines
    closest = max(measured, key=lambda item: _closeness(item, window))
    assert closest.change_percent is not None and closest.move_atr is not None
    assert closest.baseline_price is not None
    lines.append(
        f"  最接近触发：{beijing_time(closest.second, '%H:%M:%S')} "
        f"{format_price(closest.baseline_price, decimals)} → {format_price(closest.price, decimals)}，"
        f"{closest.change_percent:+.2f}%（门槛 {window.min_change_percent:g}%），"
        f"{closest.move_atr:.2f} ATR（门槛 {window.trigger_atr_multiple:g}），"
        f"窗口 {closest.trade_count} 笔（门槛 {window.min_window_trades}），"
        f"达标程度 {_closeness(closest, window):.0%}"
    )
    return lines


def render_replay(result: ReplayResult, show_all: bool = False) -> list[str]:
    plan = result.plan
    decimals = result.price_decimals
    lines = [
        f"{result.name}回放 {plan.symbol}：{beijing_time(plan.start)} ～ {beijing_time(plan.end)}（北京时间）",
        f"数据：预热 K 线 {result.warmup_candles} 根，成交 {result.trades_fed:,} 笔"
        f"（自 {beijing_time(plan.feed_start, '%H:%M:%S')} 起喂入，为最长窗口预留历史）",
        *(describe_rule(window, result.mixed) for window in result.windows),
        *([describe_streak_rule(result.streak_rule)] if result.streak_rule is not None else []),
        "说明：回放从空白冷却开始，也不含断线；实时进程当时若未运行、断线或处于冷却，结果会与回放不同。",
        "",
    ]
    if result.alerts:
        lines.append(f"提醒 {len(result.alerts)} 条：")
        lines.extend(f"  {format_alert(alert)}" for alert in result.alerts)
    else:
        lines.append("区间内没有提醒。")
    if result.unsettled_second is not None:
        # 紧跟在提醒结论之后，避免“没有提醒”被当成完整结论。
        lines.append(
            f"注意：结果不完整。最后一笔成交在 {beijing_time(result.unsettled_second, '%H:%M:%S')}，"
            "之后取不到用于结算的成交，这一秒没有判定；它若恰好完成确认，提醒会被漏掉。"
        )
    lines.append("")

    by_window: dict[tuple[SpikeKind, WindowName], list[WindowEvaluation]] = {
        window.key: [] for window in result.windows
    }
    for evaluation in result.evaluations:
        by_window[_key(evaluation)].append(evaluation)
    lines.append("各窗口判定统计：")
    for window in result.windows:
        lines.extend(
            f"  {line}" for line in _window_summary(window, by_window[window.key], decimals, result.mixed)
        )
    lines.append("")

    windows = {window.key: window for window in result.windows}
    rows = [item for item in result.evaluations if show_all or _is_notable(item, windows[_key(item)])]
    if show_all:
        lines.append("逐秒判定：")
    elif rows:
        lines.append("门槛达标的秒（加 --all 查看每一秒）：")
    else:
        lines.append("没有任何一秒同时达到涨跌幅与 ATR 门槛（加 --all 查看每一秒）。")
    lines.extend(f"  {_format_row(item, windows[_key(item)], decimals, result.mixed)}" for item in rows)
    return lines

