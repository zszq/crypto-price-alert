"""第十轮对拍（PLAN.md 第十轮判据 5）：超短提醒的 3 分钟窗口（现在是 config/default 瞬时异动的长窗口）真实检测器
与研究引擎逐条比较，不限合约池。

检测器只有一个 180 秒窗口，补齐上限是 180 秒；引擎用 rows8 的 L180F30 行（补齐上限 30 秒，选参所用的近似），
差异就是这一近似加上两边的细节出入。超短提醒没有连续提醒。比较（提醒所在秒、方向）。
用法：verify10.py 进程数 [--month 月份] [合约-月份 ...]
（不给合约时取该月（默认 2026-10）引擎提醒最多的 30 个合约-月份）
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

from price_alert.assembly import build_detector, build_windows
from price_alert.common.models import Candle, PriceTick
from price_alert.config import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "default"
ATR_PCT = 2.0
VARIANT, PARAMS = "L180F30", Params(2.0, 1.8, 1, 30, 180.0, 0)


def detector_alerts(key: str) -> set[tuple[int, int]]:
    symbol, month = key.rsplit("-", 1)
    start = month_start(month)
    prev = load_klines(symbol, previous_month(month))
    prev = prev[prev[:, 0] >= start - EXTRA_WARM * 60] if len(prev) else prev
    candles = [Candle(datetime.fromtimestamp(r[0], UTC), r[5], r[3], r[4], r[2]) for r in prev]
    # 超短提醒后来并进了瞬时异动、3 分钟窗口成了它的长窗口（研究报告第二十五节）：这里只取长窗口、不共用冷却，
    # 补齐上限按它自己的 180 秒。
    instant = load_config(CONFIG).instant
    instant = instant.model_validate({**instant.model_dump(), "shared_cooldown_seconds": None})
    windows = [window for window in build_windows(instant) if window.name == "long"]
    detector = build_detector(instant, windows=windows, streak=False)
    detector.add_symbol(symbol, candles, 1e9)
    t, price, size = load_trades(symbol, month)
    out = set()
    for ts, px, sz in zip(t, price, size, strict=True):
        tick = PriceTick(symbol, float(px), abs(float(sz)), datetime.fromtimestamp(float(ts), UTC))
        for alert in detector.add_tick(tick):
            out.add((int(alert.timestamp.timestamp()), 1 if alert.direction == "surge" else -1))
    return out


def engine_alerts(key: str) -> set[tuple[int, int]]:
    month = key.rsplit("-", 1)[1]
    path = ROWS8 / f"{key}.npz"
    if not path.exists() or not row_count(path, VARIANT):
        return set()
    rows = load(VARIANT, [month], KEEP, [path])
    rows.cols["pool"] = np.full(len(rows), 0xFF, np.uint8)
    idx = alerts(rows, PARAMS, lambda rr, i: rr["atrpct"][i] >= ATR_PCT, sim=Simulator(rows))
    return {(int(np.floor(rows["t"][i])), int(rows["dir"][i])) for i in idx}


def compare(key: str) -> tuple[str, int, int, int, list]:
    a, b = detector_alerts(key), engine_alerts(key)
    return key, len(a), len(b), len(a & b), sorted(a ^ b)[:5]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    workers = int(sys.argv[1])
    args = sys.argv[2:]
    month = "202610"
    if "--month" in args:
        i = args.index("--month")
        month = args[i + 1]
        del args[i : i + 2]
    keys = args
    if not keys:
        counts = Counter()
        for files in chunks(VARIANT, [month]):
            rows = load_chunk(VARIANT, [month], files)
            idx = alerts(rows, PARAMS, lambda rr, i: rr["atrpct"][i] >= ATR_PCT, sim=Simulator(rows))
            counts.update(table(rows, idx, VARIANT)["stem"].tolist())
        keys = [k for k, _ in counts.most_common(30)]
    total = Counter()
    with Pool(workers) as pool:
        for key, na, nb, both, diff in pool.imap_unordered(compare, keys):
            total.update(det=na, eng=nb, both=both)
            print(f"{key}：检测器 {na}，引擎 {nb}，一致 {both}",
                  *(f"\n   差异 {datetime.fromtimestamp(x[0], UTC)} {x[1:]}" for x in diff), flush=True)
    print(f"合计：检测器 {total['det']}，引擎 {total['eng']}，一致 {total['both']}，"
          f"一致率 {total['both'] / max(total['det'] + total['eng'] - total['both'], 1):.2%}")
