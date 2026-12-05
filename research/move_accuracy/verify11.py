"""第十一轮对拍（PLAN.md 第十一轮判据 5）：超短提醒两个窗口的真实检测器与研究引擎逐条比较，不限合约池。

检测器：默认取 config/default 的 ultra 段，短窗口换成 r11/select.json 选中的 60 秒一组、
长窗口换成第十轮的 3 分钟一组并启用；
--as-config 直接用 YAML。引擎：rows10 的 L60F60（短）与 L180F60（长）行，按 r8.alerts 加 ATR 占比条件重算。
--short-only（第十二轮判据 8）：检测器关掉长窗口、引擎只算 L60F60，对拍只留 1 分钟窗口的超短提醒。
比较（提醒所在秒、方向、窗口）。用法：verify11.py 进程数 [--as-config] [--short-only] [--month 月份] [合约-月份 ...]
（不给合约时取该月（默认 2026-10）两个窗口引擎提醒合计最多的 30 个合约-月份）
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from common import load_klines, month_start, previous_month
from engine import EXTRA_WARM, load_trades
from engine10 import ROWS10
from r8 import KEEP, Params, alerts, load_chunk, table
from r9 import OUT9
from sim import Simulator, load, row_count
from ultra11 import COOLDOWN, LONG, LONG_ATR_PCT, LONG_PARAMS, SHORT, TRADES, chunks10
from ultra13 import ShortIndex, gate

from price_alert.assembly import build_detector, build_windows
from price_alert.common.models import Candle, PriceTick
from price_alert.config import load_config

ROOT = Path(__file__).resolve().parents[2]
AS_CONFIG = "--as-config" in sys.argv
SHORT_ONLY = "--short-only" in sys.argv


def selected() -> tuple[Params, float | None]:
    name = json.loads((OUT9.parent / "r11" / "select.json").read_text(encoding="utf-8"))["selected"]["name"]
    _, a, b, c, pool, extra = name.split()
    x = extra.removeprefix("atrpct")
    return Params(float(a), float(b), int(c), TRADES, COOLDOWN, int(pool.removeprefix("pool"))), (
        None if x == "None" else float(x))


SHORT_PARAMS, SHORT_ATR_PCT = selected()
ENGINE = [(SHORT, SHORT_PARAMS, SHORT_ATR_PCT, "short"), (LONG, LONG_PARAMS, LONG_ATR_PCT, "long")][
    : 1 if SHORT_ONLY else 2]


def ultra_config():
    ultra = load_config(ROOT / "config" / "default").instant.ultra
    if SHORT_ONLY:
        ultra = ultra.model_validate({**ultra.model_dump(), "long_window": {"enabled": False}})
    if AS_CONFIG:
        return ultra
    short = dict(lookback_seconds=60, min_change_percent=SHORT_PARAMS.a, trigger_atr_multiple=SHORT_PARAMS.b,
                 confirmation_seconds=SHORT_PARAMS.c, min_window_trades=TRADES, cooldown_seconds=int(COOLDOWN),
                 min_atr_percent=SHORT_ATR_PCT)
    long = dict(enabled=not SHORT_ONLY, lookback_seconds=180, min_change_percent=LONG_PARAMS.a,
                trigger_atr_multiple=LONG_PARAMS.b, confirmation_seconds=LONG_PARAMS.c,
                min_window_trades=LONG_PARAMS.trades, cooldown_seconds=int(LONG_PARAMS.cooldown),
                min_atr_percent=LONG_ATR_PCT)
    return ultra.model_validate({**ultra.model_dump(), "enabled": True, "short_window": short, "long_window": long})


def detector_alerts(key: str) -> set[tuple[int, int, str]]:
    symbol, month = key.rsplit("-", 1)
    start = month_start(month)
    prev = load_klines(symbol, previous_month(month))
    prev = prev[prev[:, 0] >= start - EXTRA_WARM * 60] if len(prev) else prev
    candles = [Candle(datetime.fromtimestamp(r[0], UTC), r[5], r[3], r[4], r[2]) for r in prev]
    # 超短提醒后来并进了瞬时异动的检测器（研究报告第二十五节）：这里只取它的窗口、不共用冷却，补齐上限按超短窗口自己的；
    # YAML 里超短窗口的冷却后来改成分方向，--as-config 时引擎仍按不分方向算，会有少量差异。
    # 合成后的检测器整体对拍见 move_accuracy.md 第二十五节。
    instant = load_config(ROOT / "config" / "default").instant
    instant = instant.model_validate(
        {**instant.model_dump(), "ultra": ultra_config().model_dump(), "shared_cooldown_seconds": None}
    )
    windows = [window for window in build_windows(instant) if window.kind == "ultra"]
    detector = build_detector(instant, windows=windows, streak=False)
    detector.add_symbol(symbol, candles, 1e9)
    t, price, size = load_trades(symbol, month)
    out = set()
    for ts, px, sz in zip(t, price, size, strict=True):
        tick = PriceTick(symbol, float(px), abs(float(sz)), datetime.fromtimestamp(float(ts), UTC))
        for alert in detector.add_tick(tick):
            out.add((int(alert.timestamp.timestamp()), 1 if alert.direction == "surge" else -1, alert.window))
    return out


def _ok(atr_pct: float | None):
    return None if atr_pct is None else (lambda rr, i: rr["atrpct"][i] >= atr_pct)


def _after_short_step() -> float | None:
    long = ultra_config().long_window
    return long.after_short_step_percent if long.enabled else None


# 配置里开了「1 分钟同向报过后 3 分钟窗口再走远才报」（第十三轮）时，引擎按 ultra13 的同一口径拦
AFTER_SHORT_STEP = _after_short_step()


def engine_alerts(key: str) -> set[tuple[int, int, str]]:
    month = key.rsplit("-", 1)[1]
    path = ROWS10 / f"{key}.npz"
    out = set()
    short_index = None
    for variant, params, atr_pct, window in ENGINE:
        if not path.exists() or not row_count(path, variant):
            continue
        rows = load(variant, [month], KEEP, [path])
        rows.cols["pool"] = np.full(len(rows), 0xFF, np.uint8)
        ok = _ok(atr_pct)
        if window == "long" and AFTER_SHORT_STEP is not None and short_index is not None:
            ok = gate(short_index, AFTER_SHORT_STEP)
        idx = alerts(rows, params, ok, sim=Simulator(rows))
        if window == "short" and len(idx):
            short_index = ShortIndex.of_rows(rows, idx)
        out |= {(int(np.floor(rows["t"][i])), int(rows["dir"][i]), window) for i in idx}
    return out


def compare(key: str) -> tuple[str, int, int, int, list]:
    a, b = detector_alerts(key), engine_alerts(key)
    return key, len(a), len(b), len(a & b), sorted(a ^ b)[:5]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    workers = int(sys.argv[1])
    args = [a for a in sys.argv[2:] if a not in ("--as-config", "--short-only")]
    month = "202610"
    if "--month" in args:
        i = args.index("--month")
        month = args[i + 1]
        del args[i : i + 2]
    keys = args
    if not keys:
        counts = Counter()
        for variant, params, atr_pct, _ in ENGINE:
            for files in chunks10(variant, [month]):
                rows = load_chunk(variant, [month], files)
                idx = alerts(rows, params, _ok(atr_pct), sim=Simulator(rows))
                counts.update(table(rows, idx, variant)["stem"].tolist())
        keys = [k for k, _ in counts.most_common(30)]
    total = Counter()
    with Pool(workers) as pool:
        for key, na, nb, both, diff in pool.imap_unordered(compare, keys):
            total.update(det=na, eng=nb, both=both)
            print(f"{key}：检测器 {na}，引擎 {nb}，一致 {both}",
                  *(f"\n   差异 {datetime.fromtimestamp(x[0], UTC)} {x[1:]}" for x in diff), flush=True)
    print(f"合计：检测器 {total['det']}，引擎 {total['eng']}，一致 {total['both']}，"
          f"一致率 {total['both'] / max(total['det'] + total['eng'] - total['both'], 1):.2%}")
