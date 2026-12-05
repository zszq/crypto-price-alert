"""瞬时异动（instant 段）与短时异动（spike 段）的配置：合约池门槛、共用的 K 线/ATR 参数、短/长观察窗口。
两者结构相同，只在代码默认值上不同；瞬时异动另有连续提醒，以及与它在同一个检测器里的超短提醒窗口（instant.ultra）
和各窗口共用的冷却。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from price_alert.common.models import INTERVAL_SECONDS
from price_alert.detectors.spike.windows import MAX_BURST_RATIO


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


class ShortWindowConfig(WindowConfig):
    """瞬时异动的主观察窗口，捕捉秒级急拉急砸，始终启用。"""

    lookback_seconds: int = Field(default=30, ge=5, le=3600)
    trigger_atr_multiple: float = Field(default=1.5, gt=0, le=20)
    min_change_percent: float = Field(default=1.0, gt=0, le=100)
    confirmation_seconds: int = Field(default=3, ge=1, le=10)
    min_window_trades: int = Field(default=10, ge=1)
    cooldown_seconds: int = Field(default=30, ge=0, le=86400)


class LongWindowConfig(WindowConfig):
    """瞬时异动较长的第二观察窗口，捕捉短窗口看不出的慢速单边行情；可关闭。"""

    enabled: bool = True
    # 短窗口只有几秒时，几十秒的第二窗口（门槛更高、只报已走出一大段的急动）也有用，所以下限不按分钟设；
    # 必须长于短窗口由 AtrSpikeConfig 校验。
    lookback_seconds: int = Field(default=180, ge=10, le=3600)
    trigger_atr_multiple: float = Field(default=2.0, gt=0, le=20)
    min_change_percent: float = Field(default=2.0, gt=0, le=100)
    confirmation_seconds: int = Field(default=3, ge=1, le=10)
    min_window_trades: int = Field(default=30, ge=1)
    # 未填写时等于 lookback_seconds：冷却一旦短于观察窗口，同一段行情会在窗口滑过期间被反复报出。
    cooldown_seconds: int = Field(default=180, ge=10, le=86400)

    @model_validator(mode="after")
    def validate_cooldown(self) -> LongWindowConfig:
        if "cooldown_seconds" not in self.model_fields_set:
            self.cooldown_seconds = self.lookback_seconds
        if self.cooldown_seconds < self.lookback_seconds:
            raise ValueError("cooldown_seconds 不能小于 lookback_seconds，否则同一段行情会被重复提醒")
        return self


class SpikeShortWindowConfig(ShortWindowConfig):
    """短时异动的短窗口：窗口更短、确认更快，靠两个附加条件筛掉多半会回吐的急动。"""

    lookback_seconds: int = Field(default=10, ge=5, le=3600)
    trigger_atr_multiple: float = Field(default=1.0, gt=0, le=20)
    min_change_percent: float = Field(default=1.0, gt=0, le=100)
    confirmation_seconds: int = Field(default=1, ge=1, le=10)
    min_window_trades: int = Field(default=15, ge=1)
    min_prior_move_percent: float | None = Field(default=2.0, ge=0, le=100)
    min_trade_burst_ratio: float | None = Field(default=4.0, gt=0, lt=MAX_BURST_RATIO)


class SpikeLongWindowConfig(LongWindowConfig):
    """短时异动的长窗口：加与短窗口相同的两个附加条件。"""

    trigger_atr_multiple: float = Field(default=1.8, gt=0, le=20)
    min_change_percent: float = Field(default=1.6, gt=0, le=100)
    min_prior_move_percent: float | None = Field(default=2.0, ge=0, le=100)
    min_trade_burst_ratio: float | None = Field(default=4.0, gt=0, lt=MAX_BURST_RATIO)


class UltraShortWindowConfig(ShortWindowConfig):
    """超短提醒的 1 分钟窗口：1 分钟内走出 4% 以上、且合约平时就波动大的急动（研究第十一轮）。"""

    lookback_seconds: int = Field(default=60, ge=5, le=3600)
    trigger_atr_multiple: float = Field(default=1.0, gt=0, le=20)
    min_change_percent: float = Field(default=4.0, gt=0, le=100)
    confirmation_seconds: int = Field(default=2, ge=1, le=10)
    min_window_trades: int = Field(default=30, ge=1)
    # 等于窗口：冷却一旦短于窗口，同一段行情会在窗口滑过期间被反复报出。
    cooldown_seconds: int = Field(default=60, ge=0, le=86400)
    min_atr_percent: float | None = Field(default=1.6, gt=0, le=100)


class StreakConfig(BaseModel):
    """瞬时异动短窗口同方向提醒连成串时追加的连续提醒。"""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # 同向连发 3 条才像持续的单边行情，2 条常常只是一次插针的余波。
    min_alerts: int = Field(default=3, ge=2, le=10)
    # 相邻同向提醒至少隔一个短窗口冷却，这里只配冷却之外的容差（重新确认、短暂停顿）；按冷却加容差，
    # 调短窗口冷却时连续提醒不会失效。
    gap_tolerance_seconds: int = Field(default=30, ge=1, le=3600)


class AtrSpikeConfig(BaseModel):
    """瞬时异动与短时异动共用的结构：合约池门槛、共用的 K 线/ATR 参数与各观察窗口。"""

    model_config = ConfigDict(extra="forbid")

    # 只跑放量启动（例如给交易单独开一个实例）时关掉，不必为用不到的合约订阅成交、预热 K 线。
    enabled: bool = True
    # 合约池门槛与其他检测器一样放在本段：它只决定本检测器监控哪些合约，与交易所连接无关。
    min_volume_24h_quote: float = Field(default=10_000_000, gt=0)
    candle_interval: Literal["1m", "5m", "15m"] = "1m"
    atr_period: int = Field(default=14, ge=2, le=200)
    warmup_candles: int = Field(default=50, ge=15, le=500)
    max_atr_age_seconds: int = Field(default=180, ge=30, le=3600)
    # 各窗口共用 K 线、ATR 与秒级数据，门槛、确认与冷却按窗口独立配置。
    short_window: ShortWindowConfig = Field(default_factory=ShortWindowConfig)
    long_window: LongWindowConfig = Field(default_factory=LongWindowConfig)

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
        if self.long_window.enabled and self.long_window.lookback_seconds <= self.short_window.lookback_seconds:
            # 长窗口不比短窗口长时，它能看到的行情短窗口都已覆盖，只会多出一套重复门槛。
            raise ValueError("long_window.lookback_seconds 必须大于 short_window.lookback_seconds")
        return self


class UltraLongWindowConfig(LongWindowConfig):
    """超短提醒的 3 分钟窗口：瞬时异动原来的长窗口，只报平时就波动大的合约（研究第十轮）。冷却不填写时等于窗口长度。"""

    trigger_atr_multiple: float = Field(default=1.8, gt=0, le=20)
    # ATR 占比 ≥ 2% 且位移 ≥ 1.8 ATR 时涨跌幅已至少约 3.6%，这一项在默认组合里实际不起作用，按选参结果保留。
    min_change_percent: float = Field(default=2.0, gt=0, le=100)
    confirmation_seconds: int = Field(default=1, ge=1, le=10)
    min_atr_percent: float | None = Field(default=2.0, gt=0, le=100)
    # 1 分钟窗口同方向报过后、本窗口冷却时长内，价格须比那条提醒顺方向再走远这么多（%）才报；null 不拦（研究第十三轮）。
    # 代码默认不拦：用户要先看实际效果，日常监控在 config/default/instant.yaml 开启。只有超短提醒有这一项。
    after_short_step_percent: float | None = Field(default=None, gt=0, le=100)


class UltraConfig(BaseModel):
    """超短提醒（instant.ultra）：瞬时异动的窗口之外，补抓 1 ~ 3 分钟里走出来的大幅单边行情。

    瞬时异动只有两个窗口位置，第八轮起给了 10 秒与 30 秒，原来的 3 分钟窗口改由这里的长窗口跑（研究第十轮），
    短窗口是 1 分钟（第十一轮）：同一段行情常比 3 分钟窗口早约 1 分钟报出。
    两个窗口与瞬时异动的窗口在同一个检测器里：合约池、K 线与 ATR 参数取 instant 段的，秒级数据共用一份；
    各窗口的确认与冷却照旧独立，提醒标签仍是「超短」，不带连续提醒。
    """

    model_config = ConfigDict(extra="forbid")

    # 代码默认关闭：只开放量等单文件实例开着瞬时异动时也不会多出两个窗口；日常监控在 config/default/instant.yaml 开启。
    enabled: bool = False
    short_window: UltraShortWindowConfig = Field(default_factory=UltraShortWindowConfig)
    long_window: UltraLongWindowConfig = Field(default_factory=UltraLongWindowConfig)

    @model_validator(mode="after")
    def validate_windows(self) -> UltraConfig:
        if self.long_window.enabled and self.long_window.lookback_seconds <= self.short_window.lookback_seconds:
            # 与 AtrSpikeConfig 同理：长窗口不比短窗口长时只会多出一套重复门槛。
            raise ValueError("long_window.lookback_seconds 必须大于 short_window.lookback_seconds")
        return self


class InstantConfig(AtrSpikeConfig):
    """瞬时异动（instant 段）：急拉急砸都报，量大；短窗口同向连发时追加连续提醒。

    超短提醒（instant.ultra）的窗口跑在同一个检测器里，合约池、K 线与 ATR 参数都用本段的；
    两者报的常是同一段行情（研究报告第二十五节），所以可以共用冷却（shared_cooldown_seconds）。
    """

    streak: StreakConfig = Field(default_factory=StreakConfig)
    ultra: UltraConfig = Field(default_factory=UltraConfig)
    # 任何一个窗口（含超短提醒的）报出后，同合约同方向这么多秒内所有窗口都不报；null 不共享，各窗口只看自己的冷却。
    # 按方向分开：急涨的冷却不挡急跌。代码默认不共享，日常监控在 config/default/instant.yaml 开启。
    shared_cooldown_seconds: int | None = Field(default=None, ge=1, le=86400)


class SpikeConfig(AtrSpikeConfig):
    """短时异动（spike 段）：只报此前逆向走过一段、成交突然涌入的急动，提醒后更常沿提醒方向继续走。"""

    short_window: SpikeShortWindowConfig = Field(default_factory=SpikeShortWindowConfig)
    long_window: SpikeLongWindowConfig = Field(default_factory=SpikeLongWindowConfig)
