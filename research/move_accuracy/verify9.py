"""第九轮对拍（PLAN.md 第九轮判据 6）：选中一组的真实瞬时异动检测器与研究引擎逐条比较，不限合约池。

检测器：默认取 config/default 的 instant 段，把两个窗口换成选中的参数（各带 min_atr_percent）；--as-config 直接用 YAML。
不追加连续提醒。引擎：快窗口取 rows8 的 L10F10 行，慢窗口取 L30F30 行（选参所用的近似；检测器两个窗口时补齐上限取最短窗口 10 秒），
按 r8.alerts 加 ATR 占比条件重算。比较（提醒所在秒、方向、窗口）。
用法：verify9.py 进程数 [--as-config] [--month 月份] [合约-月份 ...]
（不给合约时取该月（默认 2026-10）选中一组提醒最多的 30 个合约-月份）
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from common import load_klines, month_start, previous_month
from engine import EXTRA_WARM, load_trades
from engine8 import ROWS8
from r8 import KEEP, Params, alerts, chunks, load_chunk, table
from sim import Simulator, load, row_count

from price_alert.assembly import build_detector
from price_alert.common.models import Candle, PriceTick
from price_alert.config import load_config

ROOT = Path(__file__).resolve().parents[2]
ATR_PCT = 1.3
# 引擎冷却不分方向：后来 YAML 改成分方向，这里显式关掉。
FAST = dict(lookback_seconds=10, min_change_percent=3.0, trigger_atr_multiple=1.0, confirmation_seconds=2,
            min_window_trades=15, cooldown_seconds=30, min_atr_percent=ATR_PCT, cooldown_per_direction=False)
SLOW = dict(enabled=True, lookback_seconds=30, min_change_percent=4.0, trigger_atr_multiple=1.0, confirmation_seconds=1,
            min_window_trades=15, cooldown_seconds=30, min_atr_percent=ATR_PCT, cooldown_per_direction=False)
ENGINE = [("L10F10", Params(3.0, 1.0, 2, 15, 30.0, 0), "short"), ("L30F30", Params(4.0, 1.0, 1, 15, 30.0, 0), "long")]
AS_CONFIG = "--as-config" in sys.argv


def instant_config():
    instant = load_config(ROOT / "config" / "default").instant
    # 瞬时异动后来改成短、中、长三个窗口并共用冷却（研究报告第二十五节）：这一轮只有短窗口加可选的第二窗口，
    # 关掉中窗口与共用冷却；--as-config 只对拍短窗口。
    instant = instant.model_validate(
        {**instant.model_dump(), "medium_window": {"enabled": False}, "shared_cooldown_seconds": None}
    )
    if AS_CONFIG:
        return instant.model_validate({**instant.model_dump(), "long_window": {"enabled": False}})
    short = instant.short_window.model_validate({**instant.short_window.model_dump(), **FAST})
    long = instant.long_window.model_validate({**instant.long_window.model_dump(), **SLOW})
    return instant.model_validate({**instant.model_dump(), "short_window": short, "long_window": long})


def detector_alerts(key: str) -> set[tuple[int, int, str]]:
    symbol, month = key.rsplit("-", 1)
    start = month_start(month)
    prev = load_klines(symbol, previous_month(month))
    prev = prev[prev[:, 0] >= start - EXTRA_WARM * 60] if len(prev) else prev
    candles = [Candle(datetime.fromtimestamp(r[0], UTC), r[5], r[3], r[4], r[2]) for r in prev]
    detector = build_detector(instant_config(), streak=False)
    detector.add_symbol(symbol, candles, 1e9)
    t, price, size = load_trades(symbol, month)
    out = set()
    for ts, px, sz in zip(t, price, size, strict=True):
        tick = PriceTick(symbol, float(px), abs(float(sz)), datetime.fromtimestamp(float(ts), UTC))
        for alert in detector.add_tick(tick):
            out.add((int(alert.timestamp.timestamp()), 1 if alert.direction == "surge" else -1, alert.window))
    return out


def engine_alerts(key: str) -> set[tuple[int, int, str]]:
    month = key.rsplit("-", 1)[1]
    path = ROWS8 / f"{key}.npz"
    out = set()
    for variant, params, window in ENGINE:
        if not path.exists() or not row_count(path, variant):
            continue
        rows = load(variant, [month], KEEP, [path])
        rows.cols["pool"] = np.full(len(rows), 0xFF, np.uint8)
        idx = alerts(rows, params, lambda rr, i: rr["atrpct"][i] >= ATR_PCT, sim=Simulator(rows))
        out |= {(int(np.floor(rows["t"][i])), int(rows["dir"][i]), window) for i in idx}
    return out


def compare(key: str) -> tuple[str, int, int, int, list]:
    a, b = detector_alerts(key), engine_alerts(key)
    return key, len(a), len(b), len(a & b), sorted(a ^ b)[:5]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    workers = int(sys.argv[1])
    args = [a for a in sys.argv[2:] if a != "--as-config"]
    month = "202610"
    if "--month" in args:
        i = args.index("--month")
        month = args[i + 1]
        del args[i : i + 2]
    keys = args
    if not keys:
        counts = Counter()
        variant, params, _ = ENGINE[0]
        for files in chunks(variant, [month]):
            rows = load_chunk(variant, [month], files)
            idx = alerts(rows, params, lambda rr, i: rr["atrpct"][i] >= ATR_PCT, sim=Simulator(rows))
            counts.update(table(rows, idx, variant)["stem"].tolist())
        keys = [k for k, _ in counts.most_common(30)]
    total = Counter()
    by_window = Counter()
    with Pool(workers) as pool:
        for key, na, nb, both, diff in pool.imap_unordered(compare, keys):
            total.update(det=na, eng=nb, both=both)
            print(f"{key}：检测器 {na}，引擎 {nb}，一致 {both}",
                  *(f"\n   差异 {datetime.fromtimestamp(x[0], UTC)} {x[1:]}" for x in diff), flush=True)
    print(f"合计：检测器 {total['det']}，引擎 {total['eng']}，一致 {total['both']}，"
          f"一致率 {total['both'] / max(total['det'] + total['eng'] - total['both'], 1):.2%}")
