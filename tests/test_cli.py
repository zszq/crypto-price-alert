import asyncio
from pathlib import Path

import pytest

from price_alert import cli
from price_alert.config import AppConfig, load_config
from price_alert.detectors.dormant.simulate import simulate_dormant
from price_alert.detectors.launch.simulate import simulate_launch


def _only_section(section: str, other: str, spike_config: dict) -> AppConfig:
    # 关闭趋势与放量提醒，只验证观察窗口；趋势周期、放量启动由下面的用例单独覆盖。
    return AppConfig.model_validate(
        {
            section: spike_config,
            other: {"enabled": False},
            "trend": {"enabled": False},
            "launch": {"rise": {"enabled": False}},
            "dormant": {"enabled": False},
            "reversal": {"enabled": False},
            "alerts": {"console_colors": False},
        }
    )


@pytest.mark.parametrize(
    ("spike_config", "expected_alerts"),
    [
        ({}, 3),
        ({"short_window": {"lookback_seconds": 45}}, 3),
        ({"short_window": {"lookback_seconds": 5, "confirmation_seconds": 5, "min_window_trades": 100}}, 3),
        (
            {
                "candle_interval": "5m",
                "atr_period": 2,
                "warmup_candles": 15,
                "short_window": {"trigger_atr_multiple": 20},
            },
            3,
        ),
        (
            {
                "max_atr_age_seconds": 120,
                "short_window": {"enabled": False},
                "medium_window": {"enabled": False},
                "long_window": {"lookback_seconds": 3600},
            },
            1,
        ),
        ({"long_window": {"lookback_seconds": 300, "min_window_trades": 1000, "trigger_atr_multiple": 20}}, 3),
        ({"medium_window": {"enabled": False}, "shared_cooldown_seconds": None}, 2),
    ],
)
def test_simulate_produces_one_alert_per_enabled_instant_window(spike_config, expected_alerts, capsys):
    # 三个窗口都带 ATR 占比下限，合成行情要能满足它；每个窗口单独跑，共用冷却不影响模拟。
    config = _only_section("instant", "spike", spike_config)

    assert asyncio.run(cli.simulate(config)) == expected_alerts == cli.expected_simulated_alerts(config)
    output = capsys.readouterr().out
    # 三个窗口的提醒都是瞬时异动，正文里的窗口长度区分是哪个窗口报的。
    assert output.count("[瞬时急涨]") == expected_alerts
    if expected_alerts == 3:
        assert "1分钟内价格上涨" in output


@pytest.mark.parametrize(
    ("spike_config", "expected_alerts"),
    [
        ({}, 2),
        ({"short_window": {"lookback_seconds": 60}}, 2),
        ({"short_window": {"lookback_seconds": 5, "confirmation_seconds": 5, "min_window_trades": 100}}, 2),
        (
            {
                "candle_interval": "5m",
                "atr_period": 2,
                "warmup_candles": 15,
                "short_window": {"trigger_atr_multiple": 20},
            },
            2,
        ),
        (
            {
                "max_atr_age_seconds": 120,
                "short_window": {"lookback_seconds": 3600},
                "long_window": {"enabled": False},
            },
            1,
        ),
        ({"long_window": {"lookback_seconds": 300, "min_window_trades": 1000, "trigger_atr_multiple": 20}}, 2),
    ],
)
def test_simulate_produces_one_alert_per_enabled_spike_window(spike_config, expected_alerts, capsys):
    # 短时异动开着附加条件，走另一种合成行情。
    config = _only_section("spike", "instant", spike_config)

    assert asyncio.run(cli.simulate(config)) == expected_alerts == cli.expected_simulated_alerts(config)
    output = capsys.readouterr().out
    assert "[短时急涨]" in output
    if expected_alerts == 2:
        assert "分钟内价格上涨" in output


@pytest.mark.parametrize(
    ("periods", "expected_trend_alerts"),
    [
        ({}, 3),
        ({"3m": {"enabled": False}}, 2),
        # 门槛很严、窗口很长时，合成行情仍应满足。
        ({"5m": {"max_counter_candles": 0, "min_body_ratio": 0.9}, "15m": {"candles": 12}}, 3),
    ],
)
def test_simulate_produces_one_alert_per_enabled_trend_period(periods, expected_trend_alerts, capsys):
    config = AppConfig.model_validate(
        {
            "trend": {"periods": periods},
            "launch": {"rise": {"enabled": False}},
            "dormant": {"enabled": False},
            "reversal": {"enabled": False},
            "alerts": {"console_colors": False},
        }
    )
    # 瞬时异动三个窗口、短时异动两个窗口。
    windows = 5

    assert asyncio.run(cli.simulate(config)) == windows + expected_trend_alerts
    assert cli.expected_simulated_alerts(config) == windows + expected_trend_alerts
    assert capsys.readouterr().out.count("[趋势下跌]") == expected_trend_alerts


def test_trend_replay_arguments_default_to_three_hours(monkeypatch):
    captured = {}

    def fake_plan(symbol, start, end, detector):
        captured.update(symbol=symbol, start=start, end=end)
        raise ValueError("stop")

    monkeypatch.setattr(cli, "plan_trend_replay", fake_plan)
    args = cli.build_parser().parse_args(["trend-replay", "ark", "--start", "2026-09-30 21:30"])

    with pytest.raises(SystemExit, match="stop"):
        cli.trend_replay(AppConfig(), args)
    assert captured["symbol"] == "ARK_USDT"
    assert (captured["end"] - captured["start"]).total_seconds() == 3 * 3600


def test_missing_config_file_exits_with_readable_message(tmp_path):
    with pytest.raises(SystemExit, match="配置文件不存在"):
        cli._load_config_or_exit(str(tmp_path / "missing.yaml"))


def test_invalid_config_lists_field_path(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("spike:\n  atr_period: 1\n", encoding="utf-8")

    with pytest.raises(SystemExit, match=r"spike\.atr_period"):
        cli._load_config_or_exit(str(path))


def test_replay_arguments_require_symbol_and_start():
    args = cli.build_parser().parse_args(["replay", "qnt", "--start", "09:25", "--all"])

    assert (args.symbol, args.start, args.end, args.all) == ("qnt", "09:25", None, True)
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["replay", "QNT_USDT"])


def test_replay_end_with_only_clock_time_uses_start_date(monkeypatch):
    captured = {}

    def fake_plan(symbol, start, end, config):
        captured.update(symbol=symbol, start=start, end=end)
        raise ValueError("stop")

    monkeypatch.setattr(cli, "plan_replay", fake_plan)
    args = cli.build_parser().parse_args(["replay", "QNT", "--start", "2026-09-28 09:25", "--end", "09:36"])

    with pytest.raises(SystemExit):
        cli.replay(AppConfig(), args, AppConfig().spike)
    assert captured["symbol"] == "QNT_USDT"
    assert captured["end"].date().isoformat() == "2026-09-28"


def test_replay_rejects_end_before_start(tmp_path):
    args = cli.build_parser().parse_args(["replay", "QNT", "--start", "09:30", "--end", "09:20"])

    with pytest.raises(SystemExit, match="结束时间必须晚于开始时间"):
        cli.replay(AppConfig(), args, AppConfig().instant)


def test_trend_replay_survives_missing_contract_precision(monkeypatch, capsys):
    from datetime import UTC, datetime, timedelta

    from price_alert.common.models import Candle

    class FakeRest:
        def fetch_candles_between(self, symbol, interval, start, end):
            count = int((end - start) / timedelta(minutes=1)) + 1
            return [Candle(start + timedelta(minutes=i), 1.0, 1.0, 1.0, 1.0) for i in range(count)]

        def fetch_contract(self, symbol):
            raise ConnectionError("contract down")

    monkeypatch.setattr(cli, "build_rest_client", lambda config: FakeRest())
    # 固定“当前时间”，回放的保留范围检查不随真实时钟变化。
    original_plan = cli.plan_trend_replay
    now = datetime(2026, 10, 1, tzinfo=UTC)
    monkeypatch.setattr(cli, "plan_trend_replay", lambda *items: original_plan(*items, now=now))
    start = datetime(2026, 9, 30, 13, 30, tzinfo=UTC).isoformat()
    args = cli.build_parser().parse_args(["trend-replay", "ARK", "--start", start, "--end", "2026-09-30 21:40"])

    cli.trend_replay(AppConfig(), args)

    assert "趋势回放 ARK_USDT" in capsys.readouterr().out


def test_trend_replay_without_enabled_periods_exits_readably():
    periods = {name: {"enabled": False} for name in ("3m", "5m", "15m")}
    config = AppConfig.model_validate({"trend": {"enabled": False, "periods": periods}})
    args = cli.build_parser().parse_args(["trend-replay", "ARK", "--start", "09:30"])

    with pytest.raises(SystemExit, match="没有启用任何周期"):
        cli.trend_replay(config, args)


def test_simulate_skips_windows_when_spike_is_disabled(capsys):
    config = AppConfig.model_validate(
        {
            "instant": {"enabled": False},
            "spike": {"enabled": False},
            "trend": {"enabled": False},
            "dormant": {"enabled": False},
            "reversal": {"enabled": False},
            "alerts": {"console_colors": False},
        }
    )

    assert asyncio.run(cli.simulate(config)) == 1 == cli.expected_simulated_alerts(config)
    assert "急涨]" not in capsys.readouterr().out


@pytest.mark.parametrize(("command", "section"), [("replay", "spike"), ("instant-replay", "instant")])
def test_spike_replay_commands_pick_their_own_section(monkeypatch, command, section):
    captured = {}
    config = AppConfig()
    monkeypatch.setattr(cli, "_load_config_or_exit", lambda path: config)
    monkeypatch.setattr(cli, "replay", lambda config, args, spike: captured.update(spike=spike))
    monkeypatch.setattr("sys.argv", ["price_alert", command, "QNT", "--start", "2026-09-28 09:25"])

    cli.main()

    assert captured["spike"] is getattr(config, section)


def test_lock_path_is_per_config_file_and_default_has_no_suffix():
    assert cli.lock_path("config/default") == Path("data/price-alert.lock")
    assert cli.lock_path("config/default/") == Path("data/price-alert.lock")
    assert cli.lock_path("config/default.yaml") == Path("data/price-alert.lock")
    assert cli.lock_path("config/launch-trade.yaml") == Path("data/price-alert-launch-trade.lock")


def test_simulate_includes_one_alert_per_launch_direction(capsys):
    config = AppConfig.model_validate(
        {
            "trend": {"enabled": False},
            "dormant": {"enabled": False},
            "reversal": {"enabled": False},
            "alerts": {"console_colors": False},
        }
    )

    # 瞬时异动三个窗口、短时异动两个窗口，加放量上涨一条。
    assert asyncio.run(cli.simulate(config)) == 6 == cli.expected_simulated_alerts(config)
    assert capsys.readouterr().out.count("[放量上涨]") == 1

    both = AppConfig.model_validate(
        {
            "trend": {"enabled": False},
            "launch": {"fall": {"enabled": True}},
            "dormant": {"enabled": False},
            "reversal": {"enabled": False},
            "alerts": {"console_colors": False},
        }
    )
    assert asyncio.run(cli.simulate(both)) == 7 == cli.expected_simulated_alerts(both)
    output = capsys.readouterr().out
    assert output.count("[放量上涨]") == 1 and output.count("[放量下跌]") == 1


@pytest.mark.parametrize(
    "launch",
    [
        {"window_minutes": 1, "cooldown_minutes": 1, "min_change_percent": 0.01},
        {"window_minutes": 60, "baseline_minutes": 1440, "cooldown_minutes": 60, "min_volume_ratio": 100},
        {"min_window_quote": 0, "require_breakout": False},
    ],
)
def test_simulated_launch_satisfies_extreme_thresholds(launch):
    config = AppConfig.model_validate({"launch": {"rise": launch, "fall": launch | {"enabled": True}}})

    assert [alert.direction for alert in simulate_launch(config.launch)] == ["surge", "drop"]


def test_launch_replay_runs_against_fake_exchange(monkeypatch, capsys):
    from datetime import UTC, datetime, timedelta

    from price_alert.common.models import Candle

    class FakeRest:
        def fetch_candles_between(self, symbol, interval, start, end):
            count = int((end - start) / timedelta(minutes=1)) + 1
            return [Candle(start + timedelta(minutes=i), 1.0, 1.0, 1.0, 1.0, 10.0) for i in range(count)]

        def fetch_contract(self, symbol):
            raise ConnectionError("contract down")

    monkeypatch.setattr(cli, "build_rest_client", lambda config: FakeRest())
    original_plan = cli.plan_launch_replay
    now = datetime(2026, 10, 6, tzinfo=UTC)
    monkeypatch.setattr(cli, "plan_launch_replay", lambda *items: original_plan(*items, now=now))
    args = cli.build_parser().parse_args(["launch-replay", "rlc", "--start", "2026-10-05 17:30"])

    cli.launch_replay(AppConfig(), args)

    output = capsys.readouterr().out
    assert "放量启动回放 RLC_USDT：2026-10-05 17:30:00 ～ 2026-10-05 23:30:00" in output
    assert "区间内没有放量启动提醒" in output


def test_check_config_lists_streak_rule_with_gap_following_cooldown(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(
        "instant:\n  shared_cooldown_seconds: null\n  medium_window:\n    enabled: false\n"
        "  short_window:\n    cooldown_seconds: 45\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["price-alert", "check-config", "--config", str(path)])

    cli.main()

    output = capsys.readouterr().out
    # 连续提醒只属于瞬时异动；两种异动的窗口都按名称列出，关掉的瞬时异动窗口也列出来。
    assert "瞬时异动·连续提醒：短窗口同方向提醒连续 3 次、相邻间隔 ≤ 75 秒" in output
    assert "瞬时异动·中窗口：已关闭" in output and "瞬时异动·长窗口：3分钟内" in output
    assert "共用冷却" not in output
    assert "短时异动·短窗口：10秒内" in output and "短时异动·连续提醒" not in output


def test_preview_sounds_plays_every_kind_in_order(monkeypatch, capsys):
    played = []

    async def play_and_wait(self, name):
        played.append(name)
        return True

    monkeypatch.setattr(cli.ConsoleNotifier, "play_and_wait", play_and_wait)
    monkeypatch.setattr(cli, "SOUND_PREVIEW_PAUSE_SECONDS", 0)

    asyncio.run(cli.preview_sounds())

    assert played == list(cli.SOUND_NAMES)
    assert "放量启动" in capsys.readouterr().out


def test_preview_sounds_explains_unsupported_platform(monkeypatch):
    monkeypatch.setattr("price_alert.notify.notifier.sys.platform", "linux")

    with pytest.raises(SystemExit, match="只支持 Windows 与 macOS"):
        asyncio.run(cli.preview_sounds())


def test_simulate_includes_one_dormant_alert(capsys):
    config = AppConfig.model_validate(
        {
            "instant": {"enabled": False},
            "spike": {"enabled": False},
            "trend": {"enabled": False},
            "launch": {"rise": {"enabled": False}},
            "reversal": {"enabled": False},
            "alerts": {"console_colors": False},
        }
    )

    assert asyncio.run(cli.simulate(config)) == 1 == cli.expected_simulated_alerts(config)
    assert capsys.readouterr().out.count("[冷门启动]") == 1


def test_simulate_runs_each_enabled_dormant_group(capsys):
    config = AppConfig.model_validate(
        {
            "instant": {"enabled": False},
            "spike": {"enabled": False},
            "trend": {"enabled": False},
            "launch": {"rise": {"enabled": False}},
            "reversal": {"enabled": False},
            "dormant": {"slow": {"enabled": True}},
            "alerts": {"console_colors": False},
        }
    )

    assert asyncio.run(cli.simulate(config)) == 2 == cli.expected_simulated_alerts(config)
    out = capsys.readouterr().out
    assert out.count("[冷门启动]") == 1 and out.count("[冷门慢启动]") == 1


def test_simulated_dormant_groups_with_silent_first_wave_report_the_second_wave():
    config = AppConfig.model_validate(
        {
            "dormant": {
                "main": {"silent_first_wave": True},
                "slow": {"enabled": True, "follow_step_percent": 5, "silent_first_wave": True},
            }
        }
    )

    assert [alert.label for alert in simulate_dormant(config.dormant)] == ["冷门启动·第2波", "冷门慢启动·第2波"]


def test_simulated_daily_dormant_config_reports_one_alert_per_group():
    config = load_config(Path(__file__).resolve().parents[1] / "config" / "default")

    assert len(simulate_dormant(config.dormant)) == len(config.dormant.rules())


@pytest.mark.parametrize(
    "slow",
    [
        # 量比门槛远高于合成横盘的成交额：窗口成交额要跟着量比放大。
        {"min_volume_ratio": 50.0, "min_window_quote": 0},
        {"window_minutes": 120, "min_active_minutes": 120, "min_change_percent": 30, "max_retrace": 0.0},
        {"min_efficiency": 1.0, "min_late_quote_share": 0.9, "min_last_minute_quote": 100_000},
    ],
)
def test_simulated_slow_group_satisfies_extreme_thresholds(slow):
    config = AppConfig.model_validate({"dormant": {"slow": {"enabled": True, **slow}}})

    assert [alert.label for alert in simulate_dormant(config.dormant)] == ["冷门启动", "冷门慢启动"]


@pytest.mark.parametrize(
    "main",
    [
        {"window_minutes": 1, "min_active_minutes": 1, "cooldown_minutes": 1, "min_change_percent": 0.01},
        {"window_minutes": 60, "min_active_minutes": 60, "min_change_percent": 100, "max_prior_quote": 1},
        {"min_window_quote": 0},
        {"min_late_quote_share": 0.99, "min_last_minute_quote": 1_000_000},
        {
            "window_minutes": 1,
            "min_active_minutes": 1,
            "cooldown_minutes": 1,
            "min_change_percent": 0.01,
            "min_late_quote_share": 0.9,
        },
        {"window_minutes": 15, "min_active_minutes": 15, "min_late_quote_share": 0.4, "min_last_minute_quote": 1000},
        # 涨前波动下限：合成横盘要在下限与上限、涨幅 ÷ 倍数门槛之间来回跳。
        {"min_pre_volatility_percent": 0.3, "max_pre_volatility_percent": None, "min_change_percent": 10},
        {"min_pre_volatility_percent": 0.3, "max_pre_volatility_percent": 0.5},
        # 下限 × 倍数（15%）高于按涨幅门槛算的模拟涨幅（12%），模拟要把涨幅提上去。
        {"min_pre_volatility_percent": 1.5, "max_pre_volatility_percent": None},
    ],
)
def test_simulated_dormant_satisfies_extreme_thresholds(main):
    config = AppConfig.model_validate({"dormant": {"main": main}})

    assert len(simulate_dormant(config.dormant)) == 1


def test_dormant_replay_runs_against_fake_exchange(monkeypatch, capsys):
    from datetime import UTC, datetime, timedelta

    from price_alert.common.models import Candle

    class FakeRest:
        def fetch_candles_between(self, symbol, interval, start, end):
            count = int((end - start) / timedelta(minutes=1)) + 1
            return [Candle(start + timedelta(minutes=i), 1.0, 1.0, 1.0, 1.0, 10.0) for i in range(count)]

        def fetch_contract(self, symbol):
            raise ConnectionError("contract down")

    monkeypatch.setattr(cli, "build_rest_client", lambda config: FakeRest())
    original_plan = cli.plan_dormant_replay
    now = datetime(2026, 10, 22, tzinfo=UTC)
    monkeypatch.setattr(cli, "plan_dormant_replay", lambda *items: original_plan(*items, now=now))
    args = cli.build_parser().parse_args(["dormant-replay", "irys", "--start", "2026-10-21 14:00"])

    cli.dormant_replay(AppConfig(), args)

    output = capsys.readouterr().out
    assert "冷门启动回放 IRYS_USDT：2026-10-21 14:00:00 ～ 2026-10-21 20:00:00" in output
    assert "区间内没有冷门启动提醒" in output


def test_check_config_lists_dormant_rule_and_pool(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.yaml"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["price-alert", "check-config", "--config", str(path)])

    cli.main()

    output = capsys.readouterr().out
    assert "冷门启动：之前 24 小时成交额 ≤ 100万 USDT 的币" in output
    assert "合约池：24 小时成交额 > 0 且 ≤ 300万 USDT" in output
