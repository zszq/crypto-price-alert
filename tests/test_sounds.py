import io
import math
import tempfile
import wave
from array import array
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

from price_alert.detectors.dormant.alerts import DormantAlert
from price_alert.detectors.dormant.rule import DormantMetrics
from price_alert.detectors.launch.alerts import LaunchAlert
from price_alert.detectors.launch.rule import LaunchMetrics
from price_alert.detectors.spike.alerts import PriceAlert
from price_alert.detectors.spike.streak import StreakAlert
from price_alert.detectors.trend.alerts import TrendAlert
from price_alert.detectors.trend.pattern import PatternMetrics
from price_alert.notify import sounds

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PRICE_ALERT = PriceAlert(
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
    timestamp=NOW,
    kind="instant",
)
STREAK_ALERT = StreakAlert("BTC_USDT", "drop", 3, NOW, 100.0, 97.0, -3.0, 30, 1_000_000_000, NOW)
TREND_ALERT = TrendAlert(
    symbol="ARK_USDT",
    direction="drop",
    period="5m",
    candles=8,
    timestamp=NOW,
    started_at=NOW - timedelta(minutes=40),
    metrics=PatternMetrics("drop", 1.0, 0.92, -8.0, 1, 0.08, 0.58, 0.31, ()),
    volume_24h_quote=50_000_000,
)
LAUNCH_ALERT = LaunchAlert(
    symbol="RLC_USDT",
    timestamp=NOW,
    started_at=NOW - timedelta(minutes=5),
    window_minutes=5,
    baseline_minutes=360,
    metrics=LaunchMetrics("surge", 1.0, 1.05, 5.0, 200_000.0, 10_000.0, 20.0, 1.02, ()),
    volume_24h_quote=1_000_000,
)
DORMANT_ALERT = DormantAlert(
    "IRYS_USDT",
    NOW,
    NOW - timedelta(minutes=10),
    10,
    DormantMetrics(1.0, 1.09, 9.0, 30_000.0, 8, 50_000.0, 0.0, math.inf, 3.0, 1.0, 3_000.0, 0.5, 1.0, 30.0, 0.0, ()),
    2e5,
)


def decode(name: sounds.SoundName) -> tuple[wave._wave_params, array]:
    with wave.open(io.BytesIO(sounds.synthesize(name)), "rb") as reader:
        params = reader.getparams()
        samples = array("h", reader.readframes(params.nframes))
    return params, samples


def test_each_alert_kind_maps_to_its_own_sound():
    assert sounds.sound_for(PRICE_ALERT) == "short"
    assert sounds.sound_for(replace(PRICE_ALERT, window="long", lookback_seconds=180)) == "long"
    # 短时异动不分窗口，一个音。
    assert sounds.sound_for(replace(PRICE_ALERT, kind="spike")) == "spike"
    assert sounds.sound_for(replace(PRICE_ALERT, kind="spike", window="long", lookback_seconds=180)) == "spike"
    # 超短提醒有自己的音，也不分窗口。
    assert sounds.sound_for(replace(PRICE_ALERT, kind="ultra", lookback_seconds=60)) == "ultra"
    assert sounds.sound_for(replace(PRICE_ALERT, kind="ultra", window="long", lookback_seconds=180)) == "ultra"
    assert sounds.sound_for(STREAK_ALERT) == "streak"
    assert sounds.sound_for(TREND_ALERT) == "trend"
    assert sounds.sound_for(replace(TREND_ALERT, continuing=True)) == "trend_continuing"
    assert sounds.sound_for(LAUNCH_ALERT) == "launch"
    assert sounds.sound_for(DORMANT_ALERT) == "dormant"
    # 涨跌方向不区分音效。
    assert sounds.sound_for(replace(PRICE_ALERT, direction="drop", change_percent=-1.0)) == "short"


def test_priority_order_is_launch_streak_trend_then_second_level():
    priority = sounds.SOUND_PRIORITY
    assert priority["launch"] > priority["dormant"] > priority["streak"] > priority["trend"]
    # 短时异动比瞬时异动重要（每天几十条、提醒后更常延续），仍让位于趋势。
    assert priority["trend"] > priority["spike"] > priority["short"]
    # 超短提醒与短时异动同级：都比瞬时异动少、更重要，互不打断。
    assert priority["ultra"] == priority["spike"]
    # 反弹回落每天只有几条，比连续提醒重要，与冷门启动同级、低于放量启动。
    assert priority["dormant"] == priority["reversal"] > priority["streak"]
    assert priority["trend"] == priority["trend_continuing"]
    assert priority["short"] == priority["long"]
    assert set(priority) == set(sounds.SOUND_NAMES) == set(sounds.SOUND_LABELS)


def test_must_play_sounds_cannot_be_interrupted_by_anything():
    assert sounds.MUST_PLAY == {"launch"}
    for name in sounds.MUST_PLAY:
        others = [priority for other, priority in sounds.SOUND_PRIORITY.items() if other != name]
        assert sounds.SOUND_PRIORITY[name] > max(others)


def test_sounds_fade_out_naturally_instead_of_being_cut_off():
    # 最后 50 毫秒已降到峰值 -30 dB 以下：余音没收住就结束，听起来像被掐断。
    tail_frames = round(0.05 * sounds.SAMPLE_RATE)
    for name in sounds.SOUND_NAMES:
        _, samples = decode(name)
        peak = max(abs(value) for value in samples)
        tail = max(abs(value) for value in samples[-tail_frames:])
        assert 20 * math.log10(tail / peak) <= -30, name


def test_sounds_are_short_audible_mono_wav_without_clipping():
    for name in sounds.SOUND_NAMES:
        params, samples = decode(name)
        assert (params.nchannels, params.sampwidth, params.framerate) == (1, 2, sounds.SAMPLE_RATE)
        assert params.nframes / params.framerate == sounds.sound_duration(name) <= 1.0
        peak = max(abs(value) for value in samples)
        assert peak == round(sounds.SOUND_SPECS[name].peak_level * 32767) <= 32767
        # 首尾都从静音开始/结束，播放和被打断时没有“咔哒”声。
        assert abs(samples[0]) < 50 and abs(samples[-1]) < 50


def test_launch_sound_is_the_loudest():
    # 放量启动最重要，不能被其他提醒的声音盖过。
    launch = sounds.SOUND_SPECS["launch"]
    others = [spec for name, spec in sounds.SOUND_SPECS.items() if name != "launch"]
    assert all(launch.peak_level > spec.peak_level for spec in others)


def test_frequent_second_level_sounds_are_quieter_than_the_rest():
    # 瞬时异动最常响：音量低于趋势与放量，短时异动稍响，连续提醒再响一点。
    specs = sounds.SOUND_SPECS
    for name in ("short", "long", "spike", "ultra", "streak"):
        assert specs[name].peak_level < specs["trend"].peak_level == specs["trend_continuing"].peak_level
    assert specs["short"].peak_level == specs["long"].peak_level
    assert specs["long"].peak_level < specs["spike"].peak_level < specs["streak"].peak_level
    assert specs["ultra"].peak_level == specs["spike"].peak_level


def test_trend_bell_has_no_harsh_high_partials():
    # 钟音的最高分音控制在 4kHz 以内：更高的分音听起来刺耳。
    for name in ("trend", "trend_continuing"):
        spec = sounds.SOUND_SPECS[name]
        highest = max(strike.frequency for strike in spec.strikes) * max(p.ratio for p in spec.timbre)
        assert highest <= 4000


def test_every_sound_is_distinct_and_synthesis_is_deterministic():
    data = [sounds.synthesize(name) for name in sounds.SOUND_NAMES]
    assert len(set(data)) == len(data)
    sounds.synthesize.cache_clear()
    assert [sounds.synthesize(name) for name in sounds.SOUND_NAMES] == data


def test_families_share_timbre_so_each_kind_is_recognizable():
    specs = sounds.SOUND_SPECS
    assert specs["short"].timbre == specs["long"].timbre == specs["streak"].timbre
    assert specs["trend"].timbre == specs["trend_continuing"].timbre
    timbres = {
        specs["short"].timbre,
        specs["spike"].timbre,
        specs["ultra"].timbre,
        specs["trend"].timbre,
        specs["launch"].timbre,
        specs["dormant"].timbre,
        specs["reversal"].timbre,
    }
    assert len(timbres) == 7
    # 超短提醒是唯一两个音同时响的（和音），其余都是单音或依次敲几个音。
    assert {strike.start_seconds for strike in specs["ultra"].strikes} == {0.0}
    assert len(specs["ultra"].strikes) == 2
    for name, spec in specs.items():
        if name != "ultra":
            starts = [strike.start_seconds for strike in spec.strikes]
            assert len(set(starts)) == len(starts), name
    # 「敲两下」在两类里都表示连续/延续。
    assert len(specs["streak"].strikes) == len(specs["trend_continuing"].strikes) == 2
    assert len(specs["short"].strikes) == len(specs["spike"].strikes) == len(specs["trend"].strikes) == 1
    # 冷门启动与放量启动时长相同、同样上行，但音色不同、节奏更慢，不会听混。
    assert specs["dormant"].length_seconds == specs["launch"].length_seconds
    def gaps(name: sounds.SoundName) -> list[float]:
        return [b.start_seconds - a.start_seconds for a, b in pairwise(specs[name].strikes)]

    assert min(gaps("dormant")) > 3 * max(gaps("launch"))


def test_default_sound_dir_avoids_system_temp(monkeypatch, tmp_path):
    # 系统临时目录会被存储感知等清理工具在运行中清空，导致提示音静默失效。
    monkeypatch.setattr("price_alert.notify.sounds.sys.platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert sounds.default_sound_dir() == tmp_path / "price-alert" / "sounds"

    monkeypatch.delenv("LOCALAPPDATA")
    assert sounds.default_sound_dir() == Path(tempfile.gettempdir()) / "price-alert-sounds"

    monkeypatch.setattr("price_alert.notify.sounds.sys.platform", "darwin")
    monkeypatch.setattr("price_alert.notify.sounds.Path.home", lambda: tmp_path)
    assert sounds.default_sound_dir() == tmp_path / "Library" / "Caches" / "price-alert" / "sounds"


def test_sound_files_are_written_once_and_named_by_content(tmp_path):
    paths = sounds.write_sound_files(tmp_path / "sounds")

    assert set(paths) == set(sounds.SOUND_NAMES)
    for name, path in paths.items():
        assert path.read_bytes() == sounds.synthesize(name)
        assert path.name.startswith(f"{name}-") and path.suffix == ".wav"
    mtimes = {path: path.stat().st_mtime_ns for path in paths.values()}

    # 已存在的文件直接复用，不重写（Windows 上正被播放的文件也无法覆盖）。
    assert sounds.write_sound_files(tmp_path / "sounds") == paths
    assert {path: path.stat().st_mtime_ns for path in paths.values()} == mtimes
    assert sorted(p.name for p in (tmp_path / "sounds").iterdir()) == sorted(p.name for p in paths.values())
