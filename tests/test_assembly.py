from datetime import timedelta

import pytest

from price_alert.assembly import build_detector, build_windows
from price_alert.detectors.spike.config import InstantConfig, SpikeConfig
from price_alert.detectors.spike.streak import StreakRule


def test_build_windows_orders_three_instant_windows_and_respects_each_switch():
    instant = InstantConfig.model_validate(
        {"short_window": {"cooldown_seconds": 45}, "long_window": {"lookback_seconds": 300}}
    )

    short, medium, long = build_windows(instant)
    assert (short.name, short.lookback_seconds, short.cooldown_seconds) == ("short", 30, 45)
    assert (medium.name, medium.lookback_seconds, medium.cooldown_seconds) == ("medium", 60, 60)
    # 长窗口冷却不填写时跟随窗口长度。
    assert (long.name, long.lookback_seconds, long.cooldown_seconds) == ("long", 300, 300)
    # simulate 这类场景整体关掉冷却。
    assert {window.cooldown_seconds for window in build_windows(instant, cooldown_seconds=0)} == {0}

    # 三个窗口各自可关，关掉哪个就少哪个，其余顺序不变。
    for closed, left in (("short", ["medium", "long"]), ("medium", ["short", "long"]), ("long", ["short", "medium"])):
        config = InstantConfig.model_validate({f"{closed}_window": {"enabled": False}})
        assert [window.name for window in build_windows(config)] == left
    only_short = InstantConfig.model_validate({"medium_window": {"enabled": False}, "long_window": {"enabled": False}})
    assert build_detector(only_short).max_lookback_seconds == 30


def test_streak_gap_follows_the_longer_cooldown_and_can_be_switched_off():
    # 代码默认短窗口冷却与共用冷却都是 180 秒：间隔上限 = 180 + 容差 30。
    assert build_detector(InstantConfig()).streak_rule == StreakRule(min_alerts=3, max_gap_seconds=210)

    # 间隔上限 = 短窗口冷却与共用冷却中较长者 + 容差：只调冷却时连续提醒自动跟着放宽，不会永远连不成串。
    longer = InstantConfig.model_validate(
        {"short_window": {"cooldown_seconds": 300, "streak": {"gap_tolerance_seconds": 20}}}
    )
    assert build_detector(longer).streak_rule == StreakRule(min_alerts=3, max_gap_seconds=320)
    unshared = InstantConfig.model_validate(
        {"shared_cooldown_seconds": None, "short_window": {"cooldown_seconds": 90}}
    )
    assert build_detector(unshared).streak_rule == StreakRule(min_alerts=3, max_gap_seconds=120)

    disabled = InstantConfig.model_validate({"short_window": {"streak": {"enabled": False}}})
    assert build_detector(disabled).streak_rule is None
    assert build_detector(InstantConfig(), streak=False).streak_rule is None
    # 连续提醒只串短窗口的提醒，短窗口关了也就没有连续提醒。
    no_short = InstantConfig.model_validate({"short_window": {"enabled": False}})
    assert build_detector(no_short).streak_rule is None


def test_shared_cooldown_reaches_the_detector_only_when_cooldowns_are_kept():
    assert build_detector(InstantConfig())._shared_cooldown == timedelta(seconds=180)
    assert build_detector(InstantConfig.model_validate({"shared_cooldown_seconds": None}))._shared_cooldown is None
    # simulate 整体关掉冷却时，共用冷却同样不该拦。
    assert build_detector(InstantConfig(), cooldown_seconds=0)._shared_cooldown is None
    assert build_detector(SpikeConfig())._shared_cooldown is None


@pytest.mark.parametrize(("config", "kind"), [(InstantConfig(), "instant"), (SpikeConfig(), "spike")])
def test_each_config_builds_its_own_kind(config, kind):
    assert build_detector(config).kind == kind


def test_spike_defaults_enable_gates_without_streak():
    # 短时异动代码默认两个窗口都开附加条件；连续提醒只属于瞬时异动，这一段没有 streak 键。
    short, long = build_windows(SpikeConfig())
    assert (short.lookback_seconds, short.min_change_percent, short.trigger_atr_multiple) == (10, 1.0, 1.0)
    assert (short.confirmation_seconds, short.min_window_trades, short.cooldown_seconds) == (1, 15, 30)
    assert (long.lookback_seconds, long.min_change_percent, long.trigger_atr_multiple) == (180, 1.6, 1.8)
    for window in (short, long):
        assert (window.prior_seconds, window.min_prior_move_percent, window.min_trade_burst_ratio) == (300, 2.0, 4.0)
    assert build_detector(SpikeConfig()).streak_rule is None
    with pytest.raises(ValueError, match="streak"):
        SpikeConfig.model_validate({"streak": {"enabled": True}})
