"""第八轮对拍：选中的一组（5 秒、1.6%、1 ATR、确认 1、关长窗口）的真实瞬时异动检测器与研究引擎逐条比较，不限合约池。

检测器取 config/default 的 instant 段，只把短窗口换成选中的参数、关掉长窗口（改 YAML 之前先确认引擎口径与检测器一致），
不追加连续提醒；引擎取 rows8 的 L5F5 行按 r8.alerts 重算。比较（提醒所在秒、方向、窗口）。
--slow：长窗口打开为慢窗口（PLAN.md「慢窗口验证」：30 秒、2.5%、1.5 ATR、确认 2），引擎另取 L30F5 的行。
--short=窗口,涨跌幅,ATR,确认：短窗口换成这一组（引擎取 L{窗口}F{窗口} 的行）。
--slow=...@变体：换掉慢窗口参数；--as-config：检测器直接用 config/default 的 instant 段。
用法：verify8.py 进程数 [--slow[=...]] [--short=...] [--as-config] [--month 月份] [合约-月份 ...]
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
VARIANT = "L5F5"
# 引擎不判 ATR 占比、冷却不分方向：后来 YAML 里加的这两项要显式关掉，否则检测器与引擎口径不同。
SELECTED = dict(lookback_seconds=5, min_change_percent=1.6, trigger_atr_multiple=1.0, confirmation_seconds=1,
                min_window_trades=15, cooldown_seconds=30, min_atr_percent=None, cooldown_per_direction=False)
ENGINE = Params(1.6, 1.0, 1, 15, 30.0, 0)
SLOW_VARIANT = "L30F5"
SLOW = dict(enabled=True, lookback_seconds=30, min_change_percent=2.5, trigger_atr_multiple=1.5, confirmation_seconds=2,
            min_window_trades=15, cooldown_seconds=30, min_atr_percent=None, cooldown_per_direction=False)
ENGINE_SLOW = Params(2.5, 1.5, 2, 15, 30.0, 0)
WITH_SLOW = any(a == "--slow" or a.startswith("--slow=") for a in sys.argv)
# --slow=窗口,涨跌幅,ATR,确认@引擎变体：换掉默认慢窗口（例如 30,3.0,1.0,2@L30F30；
# 没有 F5 行的月份用补齐上限等于窗口的近似）
_SLOW = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--slow=")), None)
if _SLOW:
    _p, SLOW_VARIANT = _SLOW.split("@")
    _n, _a, _b, _c = _p.split(",")
    SLOW = SLOW | dict(lookback_seconds=int(_n), min_change_percent=float(_a), trigger_atr_multiple=float(_b),
                       confirmation_seconds=int(_c))
    ENGINE_SLOW = Params(float(_a), float(_b), int(_c), 15, 30.0, 0)
# --as-config：检测器直接用 config/default 的 instant 段，不做任何替换（确认写进 YAML 的取值与引擎一致）
AS_CONFIG = "--as-config" in sys.argv
# --short=窗口,涨跌幅,ATR,确认：换掉选中的 5 秒一组（「只看大波动」选出的一组用它对拍）；
# 模块级解析，子进程（spawn）也拿到同样的值
_SHORT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--short=")), None)
if _SHORT:
    _n, _a, _b, _c = _SHORT.split(",")
    VARIANT = f"L{_n}F{_n}"
    SELECTED = SELECTED | dict(lookback_seconds=int(_n), min_change_percent=float(_a), trigger_atr_multiple=float(_b),
                               confirmation_seconds=int(_c))
    ENGINE = Params(float(_a), float(_b), int(_c), 15, 30.0, 0)


def instant_config():
    instant = load_config(ROOT / "config" / "default").instant
    # 瞬时异动后来改成短、中、长三个窗口并共用冷却（研究报告第二十五节）：这一轮只有短窗口加可选的第二窗口，
    # 关掉中窗口与共用冷却；--as-config 只对拍短窗口。
    instant = instant.model_validate(
        {**instant.model_dump(), "medium_window": {"enabled": False}, "shared_cooldown_seconds": None}
    )
    if AS_CONFIG:
        return instant.model_validate({**instant.model_dump(), "long_window": {"enabled": False}})
    short = instant.short_window.model_validate({**instant.short_window.model_dump(), **SELECTED})
    if WITH_SLOW:
        # 早先长窗口要求窗口与冷却 ≥ 60 秒，30 秒慢窗口过不了校验；对拍只验证检测器判定与引擎一致，跳过校验
        long = instant.long_window.model_copy(update=SLOW)
    else:
        long = instant.long_window.model_validate({**instant.long_window.model_dump(), "enabled": False})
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
    windows = [(VARIANT, ENGINE, "short")] + ([(SLOW_VARIANT, ENGINE_SLOW, "long")] if WITH_SLOW else [])
    for variant, params, window in windows:
        if not path.exists() or not row_count(path, variant):
            continue
        rows = load(variant, [month], KEEP, [path])
        # 对拍不限合约池
        rows.cols["pool"] = np.full(len(rows), 0xFF, np.uint8)
        idx = alerts(rows, params, sim=Simulator(rows))
        out |= {(int(np.floor(rows["t"][i])), int(rows["dir"][i]), window) for i in idx}
    return out


def compare(key: str) -> tuple[str, int, int, int, list]:
    a, b = detector_alerts(key), engine_alerts(key)
    return key, len(a), len(b), len(a & b), sorted(a ^ b)[:5]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    workers = int(sys.argv[1])
    args = [a for a in sys.argv[2:] if not a.startswith(("--slow", "--short=", "--as-config"))]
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
            tab = table(rows, alerts(rows, Params(1.6, 1.0, 1, 15, 30.0, 1)), VARIANT)
            counts.update(tab["stem"].tolist())
        keys = [k for k, _ in counts.most_common(30)]
    total = Counter()
    with Pool(workers) as pool:
        for key, na, nb, both, diff in pool.imap_unordered(compare, keys):
            total.update(det=na, eng=nb, both=both)
            print(f"{key}：检测器 {na}，引擎 {nb}，一致 {both}",
                  *(f"\n   差异 {datetime.fromtimestamp(x[0], UTC)} {x[1:]}" for x in diff), flush=True)
    print(f"合计：检测器 {total['det']}，引擎 {total['eng']}，一致 {total['both']}，"
          f"一致率 {total['both'] / max(total['det'] + total['eng'] - total['both'], 1):.2%}")
