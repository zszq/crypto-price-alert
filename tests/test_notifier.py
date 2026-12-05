import asyncio
import contextlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from colorama import Style

from price_alert.detectors.dormant.alerts import DormantAlert
from price_alert.detectors.dormant.rule import DormantMetrics
from price_alert.detectors.launch.alerts import LaunchAlert
from price_alert.detectors.launch.rule import LaunchMetrics
from price_alert.detectors.spike.alerts import PriceAlert
from price_alert.notify.notifier import (
    DORMANT_LABEL_COLOR,
    DROP_CHANGE_COLOR,
    DROP_COLOR,
    LAUNCH_LABEL_COLOR,
    LONG_WINDOW_COLOR,
    MACOS_SOUND_PLAYER,
    MUST_PLAY_MERGE_SECONDS,
    REVERSAL_LABEL_COLOR,
    SPIKE_LABEL_COLOR,
    SURGE_CHANGE_COLOR,
    SURGE_COLOR,
    SYMBOL_COLOR,
    TRADE_URL_COLOR,
    TREND_LABEL_COLOR,
    WINDOWS_PLAYBACK_MARGIN_SECONDS,
    AlertDispatcher,
    ConsoleNotifier,
    JsonlNotifier,
    colorize_alert,
    format_alert,
)
from price_alert.notify.sounds import sound_duration, sound_for, synthesize


def test_jsonl_notifier_writes_atr_alert(tmp_path):
    alert = PriceAlert(
        symbol="BTC_USDT",
        direction="surge",
        price=101.0,
        reference_price=100.0,
        change_percent=1.0,
        move_atr=1.25,
        atr=0.8,
        atr_period=14,
        lookback_seconds=30,
        trade_count=10,
        volume_24h_quote=1_000_000_000,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        kind="instant",
    )
    target = tmp_path / "alerts.jsonl"

    asyncio.run(JsonlNotifier(target).send(alert))

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["move_atr"] == 1.25
    assert payload["color"] == "green"
    # 瞬时异动与短时异动写进同一个 JSONL，下游靠 kind 区分。
    assert payload["kind"] == "instant"
    text = format_alert(alert)
    assert text.startswith("[瞬时急涨] ")
    assert "2026-01-01 08:00:00" in text
    assert "价格上涨 1.00%" in text
    assert "异动强度 1.25 ATR" in text
    assert "ATR(14)=" not in text
    assert "24h成交额" not in text
    assert colorize_alert(alert, "surge") == f"{SURGE_COLOR}surge{Style.RESET_ALL}"


def test_drop_alert_is_red():
    alert = PriceAlert(
        symbol="ETH_USDT",
        direction="drop",
        price=99.0,
        reference_price=100.0,
        change_percent=-1.0,
        move_atr=1.25,
        atr=0.8,
        atr_period=14,
        lookback_seconds=30,
        trade_count=10,
        volume_24h_quote=1_000_000_000,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
    )

    assert alert.to_dict()["color"] == "red"
    assert "价格下跌 1.00%" in format_alert(alert)
    assert colorize_alert(alert, "drop") == f"{DROP_COLOR}drop{Style.RESET_ALL}"


def test_colorize_highlights_symbol():
    alert = make_alert("ETH_USDT")

    text = colorize_alert(alert, "[瞬时急涨] | ETH_USDT | 价格上涨")

    symbol = f"{SYMBOL_COLOR}ETH_USDT{Style.RESET_ALL}{SURGE_COLOR}"
    assert text == f"{SURGE_COLOR}[瞬时急涨] | {symbol} | 价格上涨{Style.RESET_ALL}"
    assert colorize_alert(alert, "ETH_USDT", enabled=False) == "ETH_USDT"


def test_colorize_highlights_change_percent():
    surge = make_alert()
    text = colorize_alert(surge, "价格上涨 1.00% | 100 → 101")
    change = f"{SURGE_CHANGE_COLOR}1.00%{Style.RESET_ALL}{SURGE_COLOR}"
    assert text == f"{SURGE_COLOR}价格上涨 {change} | 100 → 101{Style.RESET_ALL}"

    # 急跌时 change_percent 为负，文本中显示绝对值，着色也要匹配到绝对值。
    drop = replace(make_alert(), direction="drop", price=99.0, change_percent=-1.0)
    text = colorize_alert(drop, "价格下跌 1.00% | 100 → 99")
    change = f"{DROP_CHANGE_COLOR}1.00%{Style.RESET_ALL}{DROP_COLOR}"
    assert text == f"{DROP_COLOR}价格下跌 {change} | 100 → 99{Style.RESET_ALL}"


def make_alert(symbol: str = "BTC_USDT") -> PriceAlert:
    return PriceAlert(
        symbol=symbol,
        direction="surge",
        price=101.0,
        reference_price=100.0,
        change_percent=1.0,
        move_atr=1.25,
        atr=0.8,
        atr_period=14,
        lookback_seconds=30,
        trade_count=10,
        volume_24h_quote=1_000_000_000,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        # 这些用例针对瞬时异动：木琴音效、[瞬时急涨] 标签。
        kind="instant",
    )


def test_spike_kind_has_its_own_label_and_sound():
    spike = replace(make_alert(), kind="spike")
    assert format_alert(spike).startswith("[短时急涨] ")
    assert format_alert(replace(spike, direction="drop", change_percent=-1.0)).startswith("[短时急跌] ")
    assert spike.to_dict()["kind"] == "spike"
    assert sound_for(spike) == "spike"
    # 长窗口也是同一个音：短时异动不按窗口分音效。
    assert sound_for(replace(spike, window="long", lookback_seconds=180)) == "spike"


class FakeSoundProcess:
    """可控制播放何时结束的 afplay 替身。"""

    def __init__(self, return_code: int = 0) -> None:
        self.return_code = return_code
        self.finished = asyncio.Event()
        self.killed = False

    async def wait(self) -> int:
        await self.finished.wait()
        return self.return_code

    def kill(self) -> None:
        self.killed = True
        self.finished.set()


def patch_macos_sound(monkeypatch, return_code: int = 0) -> list[tuple[tuple, FakeSoundProcess]]:
    calls: list[tuple[tuple, FakeSoundProcess]] = []

    async def create_subprocess_exec(*args, **kwargs):
        process = FakeSoundProcess(return_code)
        calls.append((args, process))
        return process

    monkeypatch.setattr("price_alert.notify.notifier.sys.platform", "darwin")
    monkeypatch.setattr("price_alert.notify.notifier.asyncio.create_subprocess_exec", create_subprocess_exec)
    return calls


def played_sound(call: tuple[tuple, FakeSoundProcess]) -> str:
    """从 afplay 的参数取出播放的是哪种音效（文件名为「音效名-哈希.wav」）。"""
    args, _ = call
    assert args[0] == MACOS_SOUND_PLAYER
    return Path(args[1]).stem.rsplit("-", 1)[0]


def make_launch() -> LaunchAlert:
    metrics = LaunchMetrics(
        direction="surge",
        start_price=1.0,
        end_price=1.05,
        change_percent=5.0,
        window_quote=200_000.0,
        baseline_quote=10_000.0,
        volume_ratio=20.0,
        breakout_price=1.02,
        failures=(),
    )
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return LaunchAlert("RLC_USDT", now, now - timedelta(minutes=5), 5, 360, metrics, 1_000_000)


def test_console_notifier_plays_synthesized_sound_with_afplay_on_macos(monkeypatch, capsys, tmp_path):
    calls = patch_macos_sound(monkeypatch)

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=tmp_path)
        await notifier.send(make_alert())
        await asyncio.sleep(0)
        calls[0][1].finished.set()
        await notifier._sound_task

    asyncio.run(scenario())

    assert played_sound(calls[0]) == "short"
    assert Path(calls[0][0][1]).parent == tmp_path
    assert "\a" not in capsys.readouterr().out


def test_sound_burst_of_same_priority_plays_once_without_delaying_text(monkeypatch, capsys, tmp_path):
    calls = patch_macos_sound(monkeypatch)
    long_alert = replace(make_alert("ETH_USDT"), window="long", lookback_seconds=180)

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=tmp_path)
        # 声音未播完时连续提醒：文字必须立即输出；长短窗口同级，不能互相打断或叠加播放。
        for alert in (make_alert("BTC_USDT"), long_alert, make_alert("SOL_USDT")):
            await notifier.send(alert)
            await asyncio.sleep(0)
        output = capsys.readouterr().out
        assert all(symbol in output for symbol in ("BTC_USDT", "ETH_USDT", "SOL_USDT"))
        assert len(calls) == 1
        assert not calls[0][1].killed

        calls[0][1].finished.set()
        await notifier._sound_task
        await notifier.send(long_alert)
        await asyncio.sleep(0)
        assert [played_sound(call) for call in calls] == ["short", "long"]
        calls[1][1].finished.set()
        await notifier._sound_task

    asyncio.run(scenario())


def test_higher_priority_sound_interrupts_and_lower_is_skipped(monkeypatch, tmp_path):
    calls = patch_macos_sound(monkeypatch)

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=tmp_path)
        await notifier.send(make_alert())
        await asyncio.sleep(0)
        # 放量启动打断正在播放的短时异动，被打断的 afplay 要结束掉。
        await notifier.send(make_launch())
        await asyncio.sleep(0)
        assert calls[0][1].killed
        # 放量启动正在播放，短时异动不能打断它。
        await notifier.send(make_alert("ETH_USDT"))
        await asyncio.sleep(0)
        assert [played_sound(call) for call in calls] == ["short", "launch"]
        assert not calls[1][1].killed
        calls[1][1].finished.set()
        await notifier._sound_task

    asyncio.run(scenario())


def test_launch_during_launch_replays_once_after_it_finishes(monkeypatch, tmp_path):
    calls = patch_macos_sound(monkeypatch)

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=tmp_path)
        await notifier.send(make_launch())
        await asyncio.sleep(0)
        # 同一批几乎同时到达的放量启动由正在播放的这一声代表。
        await notifier.send(make_launch())
        await asyncio.sleep(0)
        assert not notifier._replay_pending
        # 开播一段时间后再来的放量启动不能丢：不打断当前这声，播完后补响一次，多条合并成一次。
        notifier._playing_since -= MUST_PLAY_MERGE_SECONDS
        for _ in range(3):
            await notifier.send(make_launch())
        await notifier.send(make_alert())
        await asyncio.sleep(0)
        assert len(calls) == 1 and not calls[0][1].killed

        calls[0][1].finished.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert [played_sound(call) for call in calls] == ["launch", "launch"]
        calls[1][1].finished.set()
        await notifier._sound_task
        assert len(calls) == 2

    asyncio.run(scenario())


def test_interrupt_before_playback_starts_only_plays_later_sound(monkeypatch, tmp_path):
    calls = patch_macos_sound(monkeypatch)

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=tmp_path)
        # 分发器连发两条时中间不让出事件循环：短窗口的播放任务还没开始就被打断，只能听到后一个。
        await notifier.send(make_alert())
        await notifier.send(make_launch())
        await asyncio.sleep(0)
        assert [played_sound(call) for call in calls] == ["launch"]
        calls[0][1].finished.set()
        await notifier._sound_task

    asyncio.run(scenario())


def test_macos_sound_nonzero_exit_is_logged(monkeypatch, caplog, tmp_path):
    calls = patch_macos_sound(monkeypatch, return_code=1)

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=tmp_path)
        await notifier.send(make_alert())
        await asyncio.sleep(0)
        calls[0][1].finished.set()
        await notifier._sound_task

    asyncio.run(scenario())

    assert "afplay 退出码：1" in caplog.text


def test_cancelled_macos_sound_kills_player(monkeypatch, tmp_path):
    calls = patch_macos_sound(monkeypatch)

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=tmp_path)
        await notifier.send(make_alert())
        await asyncio.sleep(0)
        notifier._sound_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await notifier._sound_task

    asyncio.run(scenario())

    assert calls[0][1].killed


def test_macos_sound_failure_does_not_hide_alert(monkeypatch, capsys, caplog, tmp_path):
    async def create_subprocess_exec(*args, **kwargs):
        raise OSError("afplay 不可用")

    monkeypatch.setattr("price_alert.notify.notifier.sys.platform", "darwin")
    monkeypatch.setattr("price_alert.notify.notifier.asyncio.create_subprocess_exec", create_subprocess_exec)

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=tmp_path)
        await notifier.send(make_alert())
        await notifier._sound_task

    asyncio.run(scenario())

    assert "[瞬时急涨]" in capsys.readouterr().out
    assert "macOS 提示音播放失败" in caplog.text


class FakeWinsound:
    SND_FILENAME = 0x20000
    SND_ASYNC = 0x1
    SND_NODEFAULT = 0x2

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, int]] = []
        self.error = error

    def PlaySound(self, sound: str, flags: int) -> None:  # noqa: N802 - 与 winsound 同名
        if self.error is not None:
            raise self.error
        self.calls.append((sound, flags))


def patch_windows_sound(monkeypatch, winsound: FakeWinsound) -> list[float]:
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def sleep(delay, *args, **kwargs):
        # 只记录播放任务按音效时长等待，不真的等。
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr("price_alert.notify.notifier.sys.platform", "win32")
    monkeypatch.setattr("price_alert.notify.notifier.winsound", winsound)
    monkeypatch.setattr("price_alert.notify.notifier.asyncio.sleep", sleep)
    return sleeps


def test_windows_plays_same_synthesized_sound_asynchronously(monkeypatch, capsys, tmp_path):
    winsound = FakeWinsound()
    sleeps = patch_windows_sound(monkeypatch, winsound)

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=tmp_path)
        await notifier.send(make_launch())
        await notifier._sound_task

    asyncio.run(scenario())

    [(path, flags)] = winsound.calls
    assert Path(path).parent == tmp_path
    assert Path(path).stem.startswith("launch-")
    assert flags == FakeWinsound.SND_FILENAME | FakeWinsound.SND_ASYNC | FakeWinsound.SND_NODEFAULT
    # 多等出声延迟：按音效时长就判定播完，紧接着的提醒会切掉放量启动的尾音。
    assert sleeps == [sound_duration("launch") + WINDOWS_PLAYBACK_MARGIN_SECONDS]
    assert "\a" not in capsys.readouterr().out


def test_windows_sound_failure_is_logged(monkeypatch, capsys, caplog, tmp_path):
    patch_windows_sound(monkeypatch, FakeWinsound(RuntimeError("Failed to play sound")))

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=tmp_path)
        await notifier.send(make_alert())
        await notifier._sound_task

    asyncio.run(scenario())

    assert "[瞬时急涨]" in capsys.readouterr().out
    assert "Windows 提示音播放失败" in caplog.text


def test_deleted_sound_file_is_regenerated_before_playing(monkeypatch, caplog, tmp_path):
    winsound = FakeWinsound()
    patch_windows_sound(monkeypatch, winsound)
    sound_dir = tmp_path / "sounds"

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=sound_dir)
        await notifier.send(make_alert())
        await notifier._sound_task
        # 运行中整个目录被系统清理掉：winsound 找不到文件时静默不出声，必须在播放前补上。
        for path in sound_dir.iterdir():
            path.unlink()
        sound_dir.rmdir()
        await notifier.send(make_alert())
        await notifier._sound_task

    asyncio.run(scenario())

    first, second = (Path(path) for path, _ in winsound.calls)
    assert first == second
    assert second.read_bytes() == synthesize("short")
    assert "已重新生成" in caplog.text


def test_sound_regeneration_failure_skips_sound_and_throttles_warning(monkeypatch, capsys, caplog, tmp_path):
    winsound = FakeWinsound()
    patch_windows_sound(monkeypatch, winsound)
    sound_dir = tmp_path / "sounds"

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=sound_dir)
        for path in sound_dir.iterdir():
            path.unlink()
        sound_dir.rmdir()
        # 用一个普通文件占住目录位置，重新生成必然失败。
        sound_dir.write_text("", encoding="utf-8")
        for _ in range(3):
            await notifier.send(make_alert())

    asyncio.run(scenario())

    assert winsound.calls == []
    assert capsys.readouterr().out.count("[瞬时急涨]") == 3
    assert caplog.text.count("重新生成失败") == 1


def test_play_and_wait_reports_failure_when_sound_file_cannot_be_regenerated(monkeypatch, tmp_path):
    winsound = FakeWinsound()
    patch_windows_sound(monkeypatch, winsound)
    sound_dir = tmp_path / "sounds"

    async def scenario():
        notifier = ConsoleNotifier(beep=True, colors=False, sound_dir=sound_dir)
        assert await notifier.play_and_wait("short")
        for path in sound_dir.iterdir():
            path.unlink()
        sound_dir.rmdir()
        sound_dir.write_text("", encoding="utf-8")
        # 上一个任务已结束，不能把它当成这次的播放而报告成功。
        assert not await notifier.play_and_wait("trend")

    asyncio.run(scenario())

    assert len(winsound.calls) == 1


def test_console_notifier_keeps_terminal_bell_on_other_platforms(monkeypatch, capsys):
    monkeypatch.setattr("price_alert.notify.notifier.sys.platform", "linux")

    asyncio.run(ConsoleNotifier(beep=True, colors=False).send(make_alert()))

    assert capsys.readouterr().out.startswith("\a[瞬时急涨]")


def test_sound_file_failure_falls_back_to_terminal_bell(monkeypatch, capsys, caplog, tmp_path):
    monkeypatch.setattr("price_alert.notify.notifier.sys.platform", "darwin")
    # 用一个普通文件占住目录位置，创建音效目录必然失败。
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")

    asyncio.run(ConsoleNotifier(beep=True, colors=False, sound_dir=blocker).send(make_alert()))

    assert capsys.readouterr().out.startswith("\a[瞬时急涨]")
    assert "提示音文件生成失败" in caplog.text


def test_beep_disabled_plays_nothing(monkeypatch, capsys, tmp_path):
    calls = patch_macos_sound(monkeypatch)

    async def scenario():
        notifier = ConsoleNotifier(beep=False, colors=False, sound_dir=tmp_path)
        await notifier.send(make_alert())
        await asyncio.sleep(0)
        assert notifier._sound_task is None

    asyncio.run(scenario())

    assert calls == []
    assert list(tmp_path.iterdir()) == []
    assert "\a" not in capsys.readouterr().out


class RecordingNotifier:
    def __init__(self) -> None:
        self.symbols: list[str] = []

    async def send(self, alert: PriceAlert) -> None:
        self.symbols.append(alert.symbol)


class BlockingNotifier:
    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.symbols: list[str] = []

    async def send(self, alert: PriceAlert) -> None:
        await self.release.wait()
        self.symbols.append(alert.symbol)


class FailingNotifier:
    async def send(self, alert: PriceAlert) -> None:
        raise RuntimeError("webhook down")


def test_slow_channel_does_not_block_publish_or_other_channels():
    async def scenario():
        fast, slow = RecordingNotifier(), BlockingNotifier()
        async with AlertDispatcher([slow, fast]) as dispatcher:
            dispatcher.publish(make_alert("A_USDT"))
            dispatcher.publish(make_alert("B_USDT"))
            for _ in range(5):
                await asyncio.sleep(0)
            fast_before_release = list(fast.symbols)
            slow_before_release = list(slow.symbols)
            slow.release.set()
        return fast_before_release, slow_before_release, slow.symbols

    fast_before, slow_before, slow_after = asyncio.run(scenario())

    assert fast_before == ["A_USDT", "B_USDT"]
    assert slow_before == []
    # 退出时会把已排队的提醒发完。
    assert slow_after == ["A_USDT", "B_USDT"]


def test_failed_channel_is_logged_and_keeps_processing(caplog):
    async def scenario():
        recorder = RecordingNotifier()
        async with AlertDispatcher([FailingNotifier(), recorder]) as dispatcher:
            dispatcher.publish(make_alert("A_USDT"))
            dispatcher.publish(make_alert("B_USDT"))
        return recorder.symbols

    assert asyncio.run(scenario()) == ["A_USDT", "B_USDT"]
    assert "FailingNotifier 发送失败" in caplog.text


def test_full_queue_drops_alert_instead_of_blocking(caplog):
    async def scenario():
        slow = BlockingNotifier()
        dispatcher = AlertDispatcher([slow], queue_size=1, drain_timeout=0.01)
        async with dispatcher:
            dispatcher.publish(make_alert("A_USDT"))
            # 让后台任务取走第一条并卡在发送中，队列才会只剩一个空位。
            await asyncio.sleep(0)
            dispatcher.publish(make_alert("B_USDT"))
            dispatcher.publish(make_alert("C_USDT"))

    asyncio.run(scenario())

    assert "积压已满，丢弃 C_USDT" in caplog.text


def test_jsonl_notifier_rotates_whole_files(tmp_path):
    target = tmp_path / "alerts.jsonl"
    notifier = JsonlNotifier(target, max_bytes=1, backup_count=2)

    for symbol in ("A_USDT", "B_USDT", "C_USDT", "D_USDT"):
        asyncio.run(notifier.send(make_alert(symbol)))

    def symbols(path):
        return [json.loads(line)["symbol"] for line in path.read_text(encoding="utf-8").splitlines()]

    assert symbols(target) == ["D_USDT"]
    assert symbols(tmp_path / "alerts.jsonl.1") == ["C_USDT"]
    assert symbols(tmp_path / "alerts.jsonl.2") == ["B_USDT"]
    assert not (tmp_path / "alerts.jsonl.3").exists()


def test_console_trade_url_encodes_chinese_symbol_so_terminal_link_is_complete(monkeypatch, capsys):
    monkeypatch.setattr("price_alert.notify.notifier.sys.platform", "linux")

    asyncio.run(ConsoleNotifier(beep=False, colors=False).send(make_alert(symbol="龙虾_USDT")))

    assert "交易地址：https://www.gate.com/zh/futures/USDT/%E9%BE%99%E8%99%BE_USDT\n" in capsys.readouterr().out


def test_console_trade_url_is_gray_when_colors_enabled(monkeypatch, capsys):
    monkeypatch.setattr("price_alert.notify.notifier.sys.platform", "linux")

    asyncio.run(ConsoleNotifier(beep=False, colors=True).send(make_alert(symbol="BTC_USDT")))

    url = "https://www.gate.com/zh/futures/USDT/BTC_USDT"
    assert f"\n{TRADE_URL_COLOR}交易地址：{url}{Style.RESET_ALL}\n" in capsys.readouterr().out


def test_console_trade_url_still_escapes_ascii_reserved_characters(monkeypatch, capsys):
    monkeypatch.setattr("price_alert.notify.notifier.sys.platform", "linux")

    asyncio.run(ConsoleNotifier(beep=False, colors=False).send(make_alert(symbol="A/B?_USDT")))

    assert "/futures/USDT/A%2FB%3F_USDT\n" in capsys.readouterr().out


def test_console_trade_url_escapes_non_ascii_whitespace_and_invisible_characters(monkeypatch, capsys):
    monkeypatch.setattr("price_alert.notify.notifier.sys.platform", "linux")

    asyncio.run(ConsoleNotifier(beep=False, colors=False).send(make_alert(symbol="龙\u3000虾\u200b_USDT")))

    assert "/futures/USDT/%E9%BE%99%E3%80%80%E8%99%BE%E2%80%8B_USDT\n" in capsys.readouterr().out


def test_high_price_is_not_truncated_and_uses_exchange_precision():
    btc = replace(make_alert(), price=112345.63, reference_price=110000.04, price_decimals=1)
    assert "110000.0 → 112345.6" in format_alert(btc)

    # 没有交易所精度时按有效数字显示，整数部分和小数都不能被 :g 截掉。
    unknown = replace(btc, price_decimals=None)
    assert "110000.04 → 112345.63" in format_alert(unknown)


def test_long_window_alert_is_described_in_minutes():
    alert = replace(make_alert(), lookback_seconds=180, window="long")

    assert "3分钟内价格上涨" in format_alert(alert)
    assert alert.to_dict()["window"] == "long"


def test_only_medium_and_long_window_lengths_are_highlighted_in_one_color_for_both_directions():
    # 短窗口的「30秒」沿用正文方向色，前面不插入任何颜色码。
    short = make_alert()
    assert f"{Style.RESET_ALL}{SURGE_COLOR} | 30秒内价格上涨" in colorize_alert(short, format_alert(short))

    # 长窗口的「3分钟」急涨急跌都用同一个颜色，之后恢复各自的正文色。
    surge = replace(make_alert(), lookback_seconds=180, window="long")
    surge_text = colorize_alert(surge, format_alert(surge))
    assert f"{LONG_WINDOW_COLOR}3分钟{Style.RESET_ALL}{SURGE_COLOR}内价格上涨" in surge_text
    drop = replace(surge, direction="drop", change_percent=-2.5)
    drop_text = colorize_alert(drop, format_alert(drop))
    assert f"{LONG_WINDOW_COLOR}3分钟{Style.RESET_ALL}{DROP_COLOR}内价格下跌" in drop_text
    # 瞬时异动的中窗口与长窗口同样高亮。
    medium = replace(make_alert(), lookback_seconds=60, window="medium")
    medium_text = colorize_alert(medium, format_alert(medium))
    assert f"{LONG_WINDOW_COLOR}1分钟{Style.RESET_ALL}{SURGE_COLOR}内价格上涨" in medium_text
    # 不能与正文、交易对、涨跌幅、地址、各类标签撞色，否则起不到区分作用。
    used = {SURGE_COLOR, DROP_COLOR, SYMBOL_COLOR, SURGE_CHANGE_COLOR, DROP_CHANGE_COLOR, TRADE_URL_COLOR}
    used |= {TREND_LABEL_COLOR, LAUNCH_LABEL_COLOR, DORMANT_LABEL_COLOR, REVERSAL_LABEL_COLOR, SPIKE_LABEL_COLOR}
    assert LONG_WINDOW_COLOR not in used
    assert len(used) == 11


def test_only_spike_label_has_its_own_color():
    # 瞬时异动标签沿用正文色，行首直接是标签、不插入颜色码。
    instant = make_alert()
    assert colorize_alert(instant, format_alert(instant)).startswith(f"{SURGE_COLOR}[瞬时急涨] ")

    surge = replace(make_alert(), kind="spike", lookback_seconds=10)
    surge_text = colorize_alert(surge, format_alert(surge))
    assert surge_text.startswith(f"{SURGE_COLOR}{SPIKE_LABEL_COLOR}[短时急涨]{Style.RESET_ALL}{SURGE_COLOR} ")
    assert f"{SYMBOL_COLOR}BTC_USDT{Style.RESET_ALL}{SURGE_COLOR}" in surge_text

    # 长窗口提醒标签与窗口长度各自着色，急跌之后恢复红色正文。
    drop = replace(surge, direction="drop", change_percent=-2.5, lookback_seconds=180, window="long")
    drop_text = colorize_alert(drop, format_alert(drop))
    assert drop_text.startswith(f"{DROP_COLOR}{SPIKE_LABEL_COLOR}[短时急跌]{Style.RESET_ALL}{DROP_COLOR} ")
    assert f"{LONG_WINDOW_COLOR}3分钟{Style.RESET_ALL}{DROP_COLOR}内价格下跌" in drop_text


def make_dormant() -> DormantAlert:
    now = datetime(2026, 10, 21, 9, 0, tzinfo=UTC)
    metrics = DormantMetrics(
        0.01542, 0.01685, 9.27, 51_156.0, 8, 423_566.0, 0.3, 30.9, 3.9, 0.82, 6_120.0, 0.55, 0.6, 12.0, 0.1, ()
    )
    return DormantAlert("IRYS_USDT", now, now - timedelta(minutes=10), 10, metrics, 2_000_000)


def test_dormant_alert_has_its_own_label_color_and_bright_change():
    alert = make_dormant()
    text = colorize_alert(alert, format_alert(alert))

    assert text.startswith(f"{SURGE_COLOR}{DORMANT_LABEL_COLOR}[冷门启动]{Style.RESET_ALL}{SURGE_COLOR}")
    assert f"{SURGE_CHANGE_COLOR}9.27%{Style.RESET_ALL}{SURGE_COLOR}" in text
    assert f"{SYMBOL_COLOR}IRYS_USDT{Style.RESET_ALL}" in text


def test_jsonl_writes_dormant_alert_with_kind(tmp_path):
    path = tmp_path / "alerts.jsonl"
    asyncio.run(JsonlNotifier(path).send(make_dormant()))

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["kind"] == "dormant" and record["active_minutes"] == 8
