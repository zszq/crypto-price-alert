"""瞬时异动（instant 段）与短时异动（spike 段）的配置：合约池门槛、共用的 K 线/ATR 参数与各观察窗口。
瞬时异动有短、中、长三个可各自开关的窗口，另有连续提醒与各窗口共用的冷却；短时异动是短窗口加可关闭的长窗口。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from price_alert.common.models import INTERVAL_SECONDS
from price_alert.detectors.spike.windows import MAX_BURST_RATIO, WindowName


class WindowConfig(BaseModel):
    """观察窗口的公共字段与校验；短、长窗口结构相同，只在默认值、取值范围和冷却规则上不同。"""

    model_config = ConfigDict(extra="forbid")

    lookback_seconds: int
    trigger_atr_multiple: float
    min_change_percent: float
    confirmation_seconds: int
    min_window_trades: int
    cooldown_seconds: int
    # 两个附加条件：只有逆势、成交突然涌入的急动才更常沿提醒方向延续；瞬时异动代码默认不判，短时异动默认开。
    prior_seconds: int = Field(default=300, ge=60, le=3600)
    min_prior_move_percent: float | None = Field(default=None, ge=0, le=100)
    min_trade_burst_ratio: float | None = Field(default=None, gt=0, lt=MAX_BURST_RATIO)
    # ATR 占价格比例的下限（%）：只报平时就在动的合约，代码默认不判。
    min_atr_percent: float | None = Field(default=None, gt=0, le=100)
    # 冷却按方向分开算（急涨后的冷却不挡急跌）；代码默认不分，保持原有行为。
    # 研究第十六轮：冷却拉长时不分方向会漏掉反方向的新行情。
    cooldown_per_direction: bool = False

    @model_validator(mode="after")
    def validate_confirmation(self) -> WindowConfig:
        if self.confirmation_seconds > self.lookback_seconds:
            # 确认期长于观察窗口时，基准价会追上已经完成的跳变，持续性的异动反而永远无法确认。
            raise ValueError("confirmation_seconds 不能大于 lookback_seconds")
        return self


def _cooldown_follows_lookback(window: WindowConfig) -> None:
    """长窗口的冷却：未填写时等于窗口长度，填了也不能更短——冷却一旦短于窗口，同一段行情会在窗口滑过期间被反复报出。"""
    if "cooldown_seconds" not in window.model_fields_set:
        window.cooldown_seconds = window.lookback_seconds
    if window.cooldown_seconds < window.lookback_seconds:
        raise ValueError("cooldown_seconds 不能小于 lookback_seconds，否则同一段行情会被重复提醒")


class SpikeShortWindowConfig(WindowConfig):
    """短时异动的短窗口：窗口很短、确认很快，靠两个附加条件筛掉多半会回吐的急动；始终启用。"""

    lookback_seconds: int = Field(default=10, ge=5, le=3600)
    trigger_atr_multiple: float = Field(default=1.0, gt=0, le=20)
    min_change_percent: float = Field(default=1.0, gt=0, le=100)
    confirmation_seconds: int = Field(default=1, ge=1, le=10)
    min_window_trades: int = Field(default=15, ge=1)
    cooldown_seconds: int = Field(default=30, ge=0, le=86400)
    min_prior_move_percent: float | None = Field(default=2.0, ge=0, le=100)
    min_trade_burst_ratio: float | None = Field(default=4.0, gt=0, lt=MAX_BURST_RATIO)


class SpikeLongWindowConfig(WindowConfig):
    """短时异动较长的第二窗口：捕捉短窗口看不出的慢速单边行情，加与短窗口相同的两个附加条件；可关闭。"""

    enabled: bool = True
    # 下限不按分钟设：短窗口只有几秒时，几十秒的第二窗口也有用；必须长于短窗口由 SpikeConfig 校验。
    lookback_seconds: int = Field(default=180, ge=10, le=3600)
    trigger_atr_multiple: float = Field(default=1.8, gt=0, le=20)
    min_change_percent: float = Field(default=1.6, gt=0, le=100)
    confirmation_seconds: int = Field(default=3, ge=1, le=10)
    min_window_trades: int = Field(default=30, ge=1)
    cooldown_seconds: int = Field(default=180, ge=10, le=86400)
    min_prior_move_percent: float | None = Field(default=2.0, ge=0, le=100)
    min_trade_burst_ratio: float | None = Field(default=4.0, gt=0, lt=MAX_BURST_RATIO)

    @model_validator(mode="after")
    def validate_cooldown(self) -> SpikeLongWindowConfig:
        _cooldown_follows_lookback(self)
        return self


class StreakConfig(BaseModel):
    """瞬时异动短窗口同方向提醒连成串时追加的连续提醒（instant.short_window.streak）。"""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # 同向连发 3 条才像持续的单边行情，2 条常常只是一次插针的余波。
    min_alerts: int = Field(default=3, ge=2, le=10)
    # 相邻同向提醒至少隔一个短窗口冷却，这里只配冷却之外的容差（重新确认、短暂停顿）；按冷却加容差，
    # 调短窗口冷却时连续提醒不会失效。
    gap_tolerance_seconds: int = Field(default=30, ge=1, le=3600)


class InstantWindowConfig(WindowConfig):
    """瞬时异动的观察窗口：短、中、长三个结构相同，只在默认值上不同，各自可关。

    代码默认值就是研究选定的三组（研究报告第十六、十一、十轮），都只报平时就在动的合约（ATR 占比下限），
    冷却按方向分开（第十六轮：冷却一长，不分方向会挡掉反方向那段新行情的第一条）。
    """

    enabled: bool = True
    cooldown_per_direction: bool = True


class InstantShortWindowConfig(InstantWindowConfig):
    """短窗口：30 秒内走出 3% 的急拉急砸（研究第十四、十六轮）。冷却 180 秒，比窗口长，同一段行情只报一次。"""

    lookback_seconds: int = Field(default=30, ge=5, le=3600)
    trigger_atr_multiple: float = Field(default=1.0, gt=0, le=20)
    min_change_percent: float = Field(default=3.0, gt=0, le=100)
    confirmation_seconds: int = Field(default=1, ge=1, le=10)
    min_window_trades: int = Field(default=15, ge=1)
    cooldown_seconds: int = Field(default=180, ge=0, le=86400)
    min_atr_percent: float | None = Field(default=1.3, gt=0, le=100)
    # 连续提醒只串短窗口：中、长窗口冷却不短于窗口长度，本身就在描述持续行情；放在短窗口下，关掉短窗口时一起没了。
    streak: StreakConfig = Field(default_factory=StreakConfig)


class InstantMediumWindowConfig(InstantWindowConfig):
    """中窗口：1 分钟内走出 4% 以上的急动（研究第十一轮），同一段行情常比长窗口早约 1 分钟报出。"""

    lookback_seconds: int = Field(default=60, ge=5, le=3600)
    trigger_atr_multiple: float = Field(default=1.0, gt=0, le=20)
    min_change_percent: float = Field(default=4.0, gt=0, le=100)
    confirmation_seconds: int = Field(default=2, ge=1, le=10)
    min_window_trades: int = Field(default=30, ge=1)
    cooldown_seconds: int = Field(default=60, ge=0, le=86400)
    min_atr_percent: float | None = Field(default=1.6, gt=0, le=100)


class InstantLongWindowConfig(InstantWindowConfig):
    """长窗口：3 分钟里慢慢走出来的大幅单边行情，只报平时波动更大的合约（研究第十轮）。冷却不填写时等于窗口长度。"""

    lookback_seconds: int = Field(default=180, ge=10, le=3600)
    trigger_atr_multiple: float = Field(default=1.8, gt=0, le=20)
    # ATR 占比 ≥ 2% 且位移 ≥ 1.8 ATR 时涨跌幅已至少约 3.6%，这一项在默认组合里实际不起作用，按选参结果保留。
    min_change_percent: float = Field(default=2.0, gt=0, le=100)
    confirmation_seconds: int = Field(default=1, ge=1, le=10)
    min_window_trades: int = Field(default=30, ge=1)
    cooldown_seconds: int = Field(default=180, ge=10, le=86400)
    min_atr_percent: float | None = Field(default=2.0, gt=0, le=100)

    @model_validator(mode="after")
    def validate_cooldown(self) -> InstantLongWindowConfig:
        _cooldown_follows_lookback(self)
        return self


class AtrSpikeConfig(BaseModel):
    """瞬时异动与短时异动共用的部分：合约池门槛与各窗口共用的 K 线/ATR 参数；窗口由子类声明，windows() 列出启用的。"""

    model_config = ConfigDict(extra="forbid")

    # 只跑放量启动（例如给交易单独开一个实例）时关掉，不必为用不到的合约订阅成交、预热 K 线。
    enabled: bool = True
    # 合约池门槛与其他检测器一样放在本段：它只决定本检测器监控哪些合约，与交易所连接无关。
    min_volume_24h_quote: float = Field(default=10_000_000, gt=0)
    candle_interval: Literal["1m", "5m", "15m"] = "1m"
    atr_period: int = Field(default=14, ge=2, le=200)
    warmup_candles: int = Field(default=50, ge=15, le=500)
    max_atr_age_seconds: int = Field(default=180, ge=30, le=3600)

    def windows(self) -> list[tuple[WindowName, WindowConfig]]:
        """启用的观察窗口，按窗口从短到长：同一秒几个窗口都提醒时，更紧迫的短窗口排在前面。
        各窗口共用 K 线、ATR 与秒级数据，门槛、确认与冷却按窗口独立配置。"""
        raise NotImplementedError

    @model_validator(mode="after")
    def validate_warmup_and_freshness(self) -> AtrSpikeConfig:
        if self.warmup_candles <= self.atr_period:
            raise ValueError("warmup_candles 必须大于 atr_period，以便排除尚未收盘的 K 线")
        interval_seconds = INTERVAL_SECONDS[self.candle_interval]
        if "max_atr_age_seconds" not in self.model_fields_set:
            # 未显式配置时跟随 K 线周期，只改 candle_interval 就不会因固定默认值过小而校验失败。
            self.max_atr_age_seconds = interval_seconds * 3
        if self.max_atr_age_seconds < interval_seconds * 2:
            raise ValueError("max_atr_age_seconds 不能小于两个 K 线周期")
        windows = self.windows()
        for (shorter, a), (longer, b) in zip(windows, windows[1:], strict=False):
            if b.lookback_seconds <= a.lookback_seconds:
                # 后一个窗口不比前一个长时，它能看到的行情前一个都已覆盖，只会多出一套重复门槛。
                raise ValueError(f"{longer}_window.lookback_seconds 必须大于 {shorter}_window.lookback_seconds")
        return self


class InstantConfig(AtrSpikeConfig):
    """瞬时异动（instant 段）：急拉急砸都报，短（30 秒）、中（1 分钟）、长（3 分钟）三个窗口各自可关；
    短窗口同向连发时追加连续提醒（short_window.streak）。代码默认值就是研究选定的方案（研究报告第二十五节）。"""

    # 研究按 500 万的池选的参数：池再大，小合约的急动大多走不远。
    min_volume_24h_quote: float = Field(default=5_000_000, gt=0)
    short_window: InstantShortWindowConfig = Field(default_factory=InstantShortWindowConfig)
    medium_window: InstantMediumWindowConfig = Field(default_factory=InstantMediumWindowConfig)
    long_window: InstantLongWindowConfig = Field(default_factory=InstantLongWindowConfig)
    # 任何一个窗口报出后，同合约同方向这么多秒内所有窗口都不报；null 不共享，各窗口只看自己的冷却。
    # 三个窗口报的常是同一段行情：共用 180 秒后条数少约 42%、抓到的行情不变（研究报告第二十五节）。按方向分开。
    shared_cooldown_seconds: int | None = Field(default=180, ge=1, le=86400)

    def windows(self) -> list[tuple[WindowName, WindowConfig]]:
        configured: list[tuple[WindowName, InstantWindowConfig]] = [
            ("short", self.short_window), ("medium", self.medium_window), ("long", self.long_window)
        ]
        return [(name, window) for name, window in configured if window.enabled]

    @model_validator(mode="after")
    def validate_some_window(self) -> InstantConfig:
        if self.enabled and not self.windows():
            # 三个窗口都关等于整个关掉，用 enabled: false 表达，免得启动后什么都不报还以为在监控。
            raise ValueError("instant 启用时至少要开一个窗口；不需要瞬时异动请设 enabled: false")
        return self


class SpikeConfig(AtrSpikeConfig):
    """短时异动（spike 段）：只报此前逆向走过一段、成交突然涌入的急动，提醒后更常沿提醒方向继续走。"""

    short_window: SpikeShortWindowConfig = Field(default_factory=SpikeShortWindowConfig)
    long_window: SpikeLongWindowConfig = Field(default_factory=SpikeLongWindowConfig)

    def windows(self) -> list[tuple[WindowName, WindowConfig]]:
        return [("short", self.short_window), *([("long", self.long_window)] if self.long_window.enabled else [])]
