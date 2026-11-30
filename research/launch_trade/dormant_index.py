"""冷门启动：合约价格相对现货指数的溢价能不能分出真启动，结果见 dormant_quality.md 第七节第 1 小节（不成立）。

dormant_quality 的结论：K 线、成交、BTC 背景只能预测提醒之后会不会大幅波动，预测不了方向。
前几轮都只用了永续合约自己的行情，这里加上现货指数：冷门永续被几笔单子拉起来时合约价格明显高于指数（现货没跟），之后多半回落；
现货本身也在涨时，合约是被带着走。

指数价来自 Gate 下载站的 mark_prices（futures_usdt/mark_prices/YYYYMM/<合约>-YYYYMM.csv.gz，约每 10 秒一行：
时间、指数价、标记价格、最新成交价；第 2 列与每小时的 spot_index 快照一致，第 4 列与 1 分钟 K 线收盘价一致）。
原文件很大，只保留每分钟收盘时的指数价。

用法（仓库根目录，$P 见 README.md）：
  & $P research/launch_trade/dormant_index.py fetch      # 下载有提醒的（合约, 月份）的指数价，转成每分钟一值
  & $P research/launch_trade/dormant_index.py attach     # 给 dormant_quality 抽出的提醒加上指数特征
  & $P research/launch_trade/dormant_index.py explore    # 探索（只看选参期）
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime

import numpy as np
from dormant_quality import EPOCH, HIT_NAMES, load, period
from dormant_quality import OUT as QUALITY
from paths import DATA, RESULTS

INDEX_DIR = DATA / "index_1m"
OUT = RESULTS / "dormant_index"
URL = "https://download.gatedata.org/futures_usdt/mark_prices/{month}/{symbol}-{month}.csv.gz"
POPULATIONS = ("main", "slow", "cand")
# 每条提醒要用到的分钟：之前 24 小时到之后 0 分钟，按提醒所在月份及前一个月下载。
LOOKBACK = 1440


def _month_start(month: str) -> int:
    return int(datetime(int(month[:4]), int(month[4:]), 1, tzinfo=UTC).timestamp()) // 60


def _next_month(month: str) -> str:
    y, m = int(month[:4]), int(month[4:])
    return f"{y + m // 12}{m % 12 + 1:02d}"


def _path(symbol: str, month: str):
    return INDEX_DIR / f"{symbol}-{month}.npy"


def _fetch_one(job: tuple[str, str]) -> str:
    symbol, month = job
    target = _path(symbol, month)
    missing = target.with_suffix(".missing")
    if target.exists() or missing.exists():
        return "skip"
    url = URL.format(symbol=symbol, month=month)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                body = response.read()
            break
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                missing.touch()
                return "missing"
            if attempt == 3:
                return f"error {error.code}"
        except Exception as error:  # 网络中断重试几次，仍失败下次再补
            if attempt == 3:
                return f"error {type(error).__name__}"
        time.sleep(2 * (attempt + 1))
    import pandas as pd

    frame = pd.read_csv(io.BytesIO(gzip.decompress(body)), header=None, usecols=[0, 1], dtype=np.float64)
    data = frame.to_numpy()
    start = _month_start(month)
    n = _month_start(_next_month(month)) - start
    out = np.full(n, np.nan, np.float32)
    if len(data):
        minute = (data[:, 0] // 60).astype(np.int64) - start
        keep = (minute >= 0) & (minute < n) & (data[:, 1] > 0)
        # 每分钟取最后一个值（分钟收盘时的指数价），没有更新的分钟沿用前值。
        minute, value = minute[keep], data[keep, 1]
        last = np.flatnonzero(np.diff(np.concatenate([minute, [n]])) != 0)
        out[minute[last]] = value[last]
        filled = np.flatnonzero(~np.isnan(out))
        if len(filled):
            pos = np.searchsorted(filled, np.arange(n), side="right") - 1
            ok = pos >= 0
            out[ok] = out[filled[pos[ok]]]
    tmp = target.with_suffix(".tmp.npy")
    np.save(tmp, out)
    tmp.replace(target)
    return "ok"


def _jobs(populations) -> list[tuple[str, str]]:
    symbols = json.loads((QUALITY / "symbols.json").read_text(encoding="utf-8"))
    jobs = set()
    for name in populations:
        with np.load(QUALITY / f"{name}.npz") as data:
            sym, t = data["sym"], data["t"]
        for s, minute in zip(sym, t, strict=True):
            for back in (0, LOOKBACK):
                stamp = EPOCH + (int(minute) - back) * 60
                jobs.add((symbols[s], datetime.fromtimestamp(stamp, UTC).strftime("%Y%m")))
    return sorted(jobs)


def cmd_fetch(args) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(args.populations.split(","))
    if args.limit:
        jobs = jobs[:: max(1, len(jobs) // args.limit)][: args.limit]
    print(f"{len(jobs)} 个（合约, 月份）", flush=True)
    counts: dict[str, int] = {}
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, status in enumerate(pool.map(_fetch_one, jobs, chunksize=4), 1):
            key = status.split()[0]
            counts[key] = counts.get(key, 0) + 1
            if done % 200 == 0:
                print(f"{done}/{len(jobs)} {counts} {time.time() - started:.0f}s", flush=True)
    print(f"完成 {counts}")


# ---------------------------------------------------------------- 特征

INDEX_FEATURES = ("prem", "prem_s", "prem_max15", "idx15", "idx60", "idx240", "idx1440", "follow15", "follow60")


class _Index:
    """按合约缓存已转换的每分钟指数价，按 Unix 分钟取值；没有数据为 NaN。"""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.months: dict[str, np.ndarray | None] = {}

    def at(self, unix_minute: int) -> float:
        month = datetime.fromtimestamp(unix_minute * 60, UTC).strftime("%Y%m")
        if month not in self.months:
            path = _path(self.symbol, month)
            self.months[month] = np.load(path) if path.exists() else None
        arr = self.months[month]
        if arr is None:
            return float("nan")
        return float(arr[unix_minute - _month_start(month)])


def _features_for(rec: dict, symbols: list[str]) -> np.ndarray:
    """每条记录：提醒时溢价、窗口开始时溢价、窗口内最大溢价、指数 15/60/240/1440 分钟涨幅、
    指数涨幅 ÷ 合约涨幅（15、60 分钟）。"""
    from dormant_quality import F

    out = np.full((len(rec["t"]), len(INDEX_FEATURES)), np.nan, np.float32)
    caches: dict[int, _Index] = {}
    order = np.argsort(rec["sym"], kind="stable")
    for k in order:
        sym = int(rec["sym"][k])
        index = caches.get(sym)
        if index is None or index.symbol != symbols[sym]:
            caches.clear()
            index = caches[sym] = _Index(symbols[sym])
        # rec["t"] 是提醒那根 K 线的开盘分钟（距 EPOCH），收盘时刻的指数价存在同一分钟。
        u = (EPOCH // 60) + int(rec["t"][k])
        price = float(rec["price"][k])
        chg15 = float(rec["f"][k, F["chg15"]]) / 100
        chg60 = float(rec["f"][k, F["chg60"]]) / 100
        i_t = index.at(u)
        if not np.isfinite(i_t) or i_t <= 0:
            continue
        i_s = index.at(u - 15)
        p_s = price / (1 + chg15)
        out[k, 0] = price / i_t - 1
        out[k, 1] = p_s / i_s - 1 if i_s > 0 else np.nan
        out[k, 3] = i_t / i_s - 1 if i_s > 0 else np.nan
        for col, back in ((4, 60), (5, 240), (6, 1440)):
            prev = index.at(u - back)
            out[k, col] = i_t / prev - 1 if prev > 0 else np.nan
        out[k, 7] = out[k, 3] / chg15 if chg15 > 0 else np.nan
        out[k, 8] = out[k, 4] / chg60 if chg60 > 0 else np.nan
    # 窗口内最大溢价需要逐分钟的合约价格，这里没有，留 NaN（out[:, 2]），只在实时检测器里可以算。
    return out


def cmd_attach(args) -> None:
    symbols = json.loads((QUALITY / "symbols.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for name in POPULATIONS:
        rec = load(name)
        started = time.time()
        feats = _features_for(rec, symbols)
        np.save(OUT / f"{name}_index.npy", feats)
        print(f"{name}: {len(feats)} 条，有指数的 {np.isfinite(feats[:, 0]).mean():.1%}，{time.time() - started:.0f}s",
              flush=True)


def _attached(name: str) -> tuple[dict, np.ndarray]:
    return load(name), np.load(OUT / f"{name}_index.npy")


def cmd_explore(args) -> None:
    t_col = HIT_NAMES.index("u20d10h24")
    b_col = HIT_NAMES.index("u10d10h24")
    for name in POPULATIONS:
        rec, x = _attached(name)
        dev = (period(rec["t"]) == 0) & np.isfinite(x[:, 0])
        hits, paths = rec["hits"], rec["paths"]
        resolved = (paths[:, 1] >= 0.10) | (paths[:, 2] <= -0.10)
        print(f"\n== {name}：选参期有指数的 {dev.sum()} 条；"
              "各特征五等分的 T / B分出胜负 / ret240>0 / ret1440 均值 / 条数 ==")
        for j, fname in enumerate(INDEX_FEATURES):
            v = x[:, j]
            m = dev & np.isfinite(v)
            if m.sum() < 300:
                continue
            edges = np.unique(np.nanpercentile(v[m], [20, 40, 60, 80]))
            b = np.searchsorted(edges, v, side="right")
            cells = []
            for q in range(len(edges) + 1):
                mm = m & (b == q)
                tt = hits[mm, t_col]
                rb = mm & resolved & (hits[:, b_col] >= 0)
                r240 = paths[mm, 3]
                cells.append(f"{tt[tt >= 0].mean():.2f}/{(hits[rb, b_col] == 1).mean():.2f}/"
                             f"{np.nanmean(r240 > 0):.2f}/{np.nanmean(paths[mm, 4]) * 100:+.1f}/{mm.sum()}")
            print(f"  {fname:10s} " + "  ".join(cells) + "  分位 " + " ".join(f"{e:.3g}" for e in edges))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--populations", default="main,slow")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    sub.add_parser("attach")
    sub.add_parser("explore")
    args = parser.parse_args()
    {"fetch": cmd_fetch, "attach": cmd_attach, "explore": cmd_explore}[args.cmd](args)


if __name__ == "__main__":
    main()
