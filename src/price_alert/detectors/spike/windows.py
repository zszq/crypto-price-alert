"""观察窗口规则与逐秒判定记录。

检测器、服务组装和回放共用这一套词汇：窗口规则描述“多长时间内涨跌多少才算异动”，
判定记录描述“某一秒在某个窗口上走到了哪一步”，回放据此解释为什么提醒或没有提醒。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal

from price_alert.common.formatting import describe_window

WindowName = Literal["short", "long"]

WINDOW_LABELS: dict[WindowName, str] = {"short": "短窗口", "long": "长窗口"}

# 同一套判定按三组参数跑成三种提醒：瞬时异动（instant，急拉急砸都报）、
# 超短提醒（ultra，1 分钟与 3 分钟窗口补抓慢一些的大幅单边行情，与瞬时异动在同一个检测器里）
# 与短时异动（spike，只报逆势、成交涌入的急动）。种类跟着窗口走：一个检测器里可以有不同种类的窗口，
# 提醒的标签、音效与 JSONL 的 kind 都按触发它的窗口定。
SpikeKind = Literal["instant", "ultra", "spike"]
NAMES: dict[SpikeKind, str] = {"instant": "瞬时异动", "ultra": "超短提醒", "spike": "短时异动"}
# 提醒标签的前缀，接「急涨」「急跌」。
PREFIXES: dict[SpikeKind, str] = {"instant": "瞬时", "ultra": "超短", "spike": "短时"}

# 成交笔数暴增：最近 BURST_SECONDS 秒的成交笔数与最近 BURST_BASE_SECONDS 秒的每分钟平均相比。
# 两个长度固定、不开放成配置：倍数门槛是按 1 分钟对 1 小时定的，换了长度门槛就失去含义。
BURST_SECONDS = 60
BURST_BASE_SECONDS = 3600
# 全部成交都落在最近 1 分钟时倍数最大，等于两个长度之比；门槛不小于它就永远不会提醒。
MAX_BURST_RATIO = BURST_BASE_SECONDS / BURST_SECONDS


@dataclass(frozen=True, slots=True)
class SpikeWindow:
    """一个观察窗口及其独立门槛；多个窗口共享秒级数据与 ATR，任意一个满足即可提醒。"""

    name: WindowName
    lookback_seconds: int
    trigger_atr_multiple: float
    min_change_percent: float
    confirmation_seconds: int
    min_window_trades: int
    cooldown_seconds: int
    # 前置走势：窗口开始前 prior_seconds 秒到窗口基准价，逆着急动方向至少走了 min_prior_move_percent；None 不判。
    # 急动之后多半回吐，只有逆势的急动（急跌一段后的急拉）更常沿提醒方向继续走。
    prior_seconds: int = 300
    min_prior_move_percent: float | None = None
    # 最近 1 分钟成交笔数 ÷ 最近 1 小时每分钟平均笔数的下限；None 不判。
    min_trade_burst_ratio: float | None = None
    # 判定所用 ATR ÷ 这一秒价格的下限（%）；None 不判。提醒后半小时的波动几乎由合约自己最近的波动决定，
    # 平时不怎么动的合约偶尔急动一下，之后多半又静下来。
    min_atr_percent: float | None = None
    # 只用于长窗口：短窗口同方向提醒后、本窗口冷却时长内，这一秒价格须比那条提醒顺方向再走远这么多（%）才报；None 不拦。
    # 同一段行情短窗口已经报过，长窗口再报一次没有新信息；又走了一大段则是新的一段，照报。
    after_short_step_percent: float | None = None
    # 冷却按方向分开算：急涨后的冷却不挡急跌，反之亦然。
    # 冷却一长，不分方向会把反方向那段新行情的第一条挡掉（研究第十六轮）。
    cooldown_per_direction: bool = False
    # 这个窗口报出的是哪一种提醒；同一个检测器里窗口按（种类, 名称）区分。
    kind: SpikeKind = "spike"

    @property
    def key(self) -> tuple[SpikeKind, WindowName]:
        return (self.kind, self.name)

    def __post_init__(self) -> None:
        # 检测器直接信任这些值做时间运算，非法组合在构造时拦下，比运行中静默不提醒更容易发现。
        if self.lookback_seconds <= 0:
            raise ValueError("lookback_seconds 必须大于 0")
        if not 1 <= self.confirmation_seconds <= self.lookback_seconds:
            raise ValueError("confirmation_seconds 必须在 1 到 lookback_seconds 之间")
        if self.trigger_atr_multiple <= 0 or self.min_change_percent <= 0:
            raise ValueError("触发门槛必须大于 0")
        if self.min_window_trades < 1 or self.cooldown_seconds < 0:
            raise ValueError("min_window_trades 至少为 1，cooldown_seconds 不能为负")
        if self.prior_seconds <= 0 or (self.min_prior_move_percent is not None and self.min_prior_move_percent < 0):
            raise ValueError("prior_seconds 必须大于 0，min_prior_move_percent 不能为负")
        if self.min_trade_burst_ratio is not None and not 0 < self.min_trade_burst_ratio < MAX_BURST_RATIO:
            raise ValueError(f"min_trade_burst_ratio 必须在 0 到 {MAX_BURST_RATIO:g} 之间")
        if self.min_atr_percent is not None and self.min_atr_percent <= 0:
            raise ValueError("min_atr_percent 必须大于 0")
        if self.after_short_step_percent is not None and (self.name != "long" or self.after_short_step_percent <= 0):
            raise ValueError("after_short_step_percent 只能用于长窗口，且必须大于 0")

    @property
    def history_seconds(self) -> int:
        """两个附加条件要回看的成交历史（秒）；都不判时为 0，检测器不必另记逐秒历史。"""
        needed = 0
        if self.min_prior_move_percent is not None:
            needed = self.lookback_seconds + self.prior_seconds
        if self.min_trade_burst_ratio is not None:
            needed = max(needed, BURST_BASE_SECONDS)
        return needed

    def volatile_enough(self, atr: float, price: float) -> bool:
        return self.min_atr_percent is None or atr / price * 100.0 >= self.min_atr_percent

    def exceeds_thresholds(self, price_move: float, baseline_price: float, atr: float) -> bool:
        # 两道门槛必须同时满足：百分比保证肉眼可感知，ATR 倍数适配不同市场波动率。
        # 判定与空档后的复核共用这一份规则，避免两处阈值逐渐走偏。
        return (
            abs(price_move / baseline_price * 100.0) >= self.min_change_percent
            and abs(price_move) / atr >= self.trigger_atr_multiple
        )


def window_label(window: SpikeWindow, with_kind: bool = False) -> str:
    """窗口在输出里的名字；一个检测器里有不止一种窗口时（瞬时异动与超短提醒）带上种类，否则两个「短窗口」分不清。"""
    label = WINDOW_LABELS[window.name]
    return f"{NAMES[window.kind]}·{label}" if with_kind else label


def describe_rule(window: SpikeWindow, with_kind: bool = False) -> str:
    extra = ""
    if window.min_prior_move_percent is not None:
        extra += f"，此前 {describe_window(window.prior_seconds)}逆向 ≥ {window.min_prior_move_percent:g}%"
    if window.min_trade_burst_ratio is not None:
        extra += f"，最近 1 分钟成交笔数 ≥ 1 小时均值 × {window.min_trade_burst_ratio:g}"
    if window.min_atr_percent is not None:
        extra += f"，ATR ≥ 价格的 {window.min_atr_percent:g}%"
    if window.after_short_step_percent is not None:
        extra += (f"，短窗口同向提醒后 {window.cooldown_seconds} 秒内须比它再走远 "
                  f"{window.after_short_step_percent:g}%")
    return (
        f"{window_label(window, with_kind)}：{describe_window(window.lookback_seconds)}内涨跌 ≥ "
        f"{window.min_change_percent:g}% 且 ≥ {window.trigger_atr_multiple:g} ATR，"
        f"窗口成交 ≥ {window.min_window_trades} 笔，连续 {window.confirmation_seconds} 秒{extra}，"
        f"冷却 {window.cooldown_seconds} 秒{'（急涨、急跌分开算）' if window.cooldown_per_direction else ''}"
    )


class Outcome(StrEnum):
    """一秒在一个窗口上的判定结果，按判定流程的先后排列。"""

    ATR_UNAVAILABLE = "atr_unavailable"
    ATR_EXPIRED = "atr_expired"
    NO_BASELINE = "no_baseline"
    FEW_TRADES = "few_trades"
    BELOW_THRESHOLD = "below_threshold"
    CONFIRMING = "confirming"
    CARRIED = "carried"
    MOVE_FADED = "move_faded"
    LOW_VOLATILITY = "low_volatility"
    PRIOR_TREND = "prior_trend"
    NO_TRADE_BURST = "no_trade_burst"
    COOLDOWN = "cooldown"
    AFTER_SHORT = "after_short"
    ALERT = "alert"


OUTCOME_LABELS: dict[Outcome, str] = {
    Outcome.ATR_UNAVAILABLE: "ATR 未就绪或断线待回补",
    Outcome.ATR_EXPIRED: "ATR 已过期",
    Outcome.NO_BASELINE: "缺少基准价（数据不足或空档过长）",
    Outcome.FEW_TRADES: "窗口成交笔数不足",
    Outcome.BELOW_THRESHOLD: "未达涨跌幅或 ATR 门槛",
    Outcome.CONFIRMING: "达标，连续确认中",
    Outcome.CARRIED: "确认已满但为无成交补齐秒",
    Outcome.MOVE_FADED: "空档后复核：异动已消退",
    Outcome.LOW_VOLATILITY: "合约平时波动不够（ATR 占价格比例不足）",
    Outcome.PRIOR_TREND: "此前逆向走势不够（或历史不足）",
    Outcome.NO_TRADE_BURST: "成交笔数未暴增（或不足 1 小时历史）",
    Outcome.COOLDOWN: "冷却中",
    Outcome.AFTER_SHORT: "短窗口刚同向报过，价格还没再走远",
    Outcome.ALERT: "提醒",
}


@dataclass(frozen=True, slots=True)
class WindowEvaluation:
    """一秒在一个窗口上的完整判定上下文；门槛前的步骤失败时，后续字段为 None。"""

    symbol: str
    window: WindowName
    second: datetime
    outcome: Outcome
    price: float
    carried: bool
    atr: float | None = None
    baseline_price: float | None = None
    change_percent: float | None = None
    move_atr: float | None = None
    trade_count: int | None = None
    confirmed_seconds: int = 0
    # 两个附加条件的取值，只在判到这一步时计算：前置走势为带符号的实际涨跌幅（急涨之前是负的）。
    prior_change_percent: float | None = None
    trade_burst_ratio: float | None = None
    # 窗口的种类，与 window 一起确定是哪个窗口（瞬时异动与超短提醒的窗口都叫 short / long）。
    kind: SpikeKind = "spike"
