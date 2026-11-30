"""冷门启动：持仓量、爆仓、多空比能不能分出拉升之后是涨是跌，结果见 dormant_quality.md 第八节。

dormant_quality 的结论：K 线、成交、盘口、BTC、现货指数都预测不了方向。持仓与爆仓是没用过的一类信息：
拉升时持仓量下降、空头大量爆仓，是轧空，涨完多半回落；持仓量跟着上升，是新多头进场，更可能延续。

数据来自 Gate REST `futures/usdt/contract_stats`（5 分钟一条：持仓量、多空爆仓、多空账户比、大户多空比、多空人数、
主动买卖张数、资金费率），只保留最近 180 天，所以只能研究 2026-06 之后的提醒。

用法（仓库根目录，$P 见 README.md）：
  & $P research/launch_trade/dormant_oi.py fetch      # 拉有提醒的合约的 5 分钟统计
  & $P research/launch_trade/dormant_oi.py attach     # 给 dormant_quality 抽出的提醒加上持仓特征
  & $P research/launch_trade/dormant_oi.py explore    # 分档与 LightGBM（前 2/3 时间训练、后 1/3 验证）
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import numpy as np
from dormant_quality import EPOCH, FEATURE_NAMES, HIT_NAMES, _auc, load
from dormant_quality import OUT as QUALITY
from paths import DATA, RESULTS

STATS_DIR = DATA / "contract_stats_5m"
OUT = RESULTS / "dormant_oi"
URL = "https://api.gateio.ws/api/v4/futures/usdt/contract_stats?contract={symbol}&interval=5m&from={start}&to={end}&limit=2000"
START = int(datetime(2026, 6, 5, tzinfo=UTC).timestamp())
STEP = 5 * 60
CHUNK = 1900 * STEP
FIELDS = ("open_interest", "open_interest_usd", "long_liq_usd", "short_liq_usd", "lsr_account", "top_lsr_size",
          "long_users", "short_users", "long_taker_size", "short_taker_size", "last_funding_rate")
POPULATIONS = ("main", "slow", "cand")


class _Rate:
    """全部线程共用的请求间隔：实时监控可能同时在用同一个 IP 的 REST 限速。"""

    def __init__(self, per_second: float) -> None:
        self.gap = 1 / per_second
        self.next = time.monotonic()
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = self.next - now
            self.next = max(now, self.next) + self.gap
        if delay > 0:
            time.sleep(delay)


def _get(url: str, rate: _Rate) -> list | None:
    for attempt in range(5):
        rate.wait()
        try:
            request = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code == 400 or error.code == 404:
                return None  # 合约已下架或不存在
            time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"请求失败：{url}")


def _fetch_symbol(symbol: str, end: int, rate: _Rate) -> str:
    target = STATS_DIR / f"{symbol}.npz"
    if target.exists():
        return "skip"
    rows: dict[int, list[float]] = {}
    start = START
    while start < end:
        # 有中文名的合约（如 哈基米_USDT），要先编码。
        url = URL.format(symbol=urllib.parse.quote(symbol), start=start, end=min(end, start + CHUNK))
        try:
            chunk = _get(url, rate)
        except RuntimeError:
            return "error"
        if chunk is None:
            break
        for item in chunk:
            rows[int(item["time"])] = [float(item.get(name) or 0) for name in FIELDS]
        start += CHUNK
    if not rows:
        return "empty"
    times = np.array(sorted(rows), np.int64)
    values = np.array([rows[t] for t in times], np.float64)
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, time=times, **{name: values[:, i] for i, name in enumerate(FIELDS)})
    tmp.replace(target)
    return "ok"


def _since_minute() -> int:
    return (START + 86400 - EPOCH) // 60  # 留出前 24 小时的统计


def cmd_fetch(args) -> None:
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    symbols = json.loads((QUALITY / "symbols.json").read_text(encoding="utf-8"))
    wanted = set()
    for name in POPULATIONS:
        with np.load(QUALITY / f"{name}.npz") as data:
            wanted |= {symbols[s] for s in data["sym"][data["t"] >= _since_minute()]}
    wanted = sorted(wanted)
    end = int(time.time()) // STEP * STEP
    rate = _Rate(args.rate)
    counts: dict[str, int] = {}
    started = time.time()
    print(f"{len(wanted)} 个合约", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for done, status in enumerate(pool.map(lambda s: _fetch_symbol(s, end, rate), wanted), 1):
            counts[status] = counts.get(status, 0) + 1
            if done % 25 == 0:
                print(f"{done}/{len(wanted)} {counts} {time.time() - started:.0f}s", flush=True)
    print(f"完成 {counts}")


# ---------------------------------------------------------------- 特征

OI_FEATURES = ("oi15", "oi60", "oi240", "oi_per_move", "short_liq60", "long_liq60", "lsr", "lsr_chg60", "top_lsr",
               "top_lsr_chg60", "users_chg60", "users_chg240", "long_share_chg60", "taker_buy60", "funding",
               "log_oi_usd", "oi_per_quote")


def _back(times: np.ndarray, i: int, minutes: int) -> int:
    """第 i 个统计点往前 minutes 分钟（含）最近的统计点下标，没有为 -1。"""
    return int(np.searchsorted(times, times[i] - minutes * 60, side="right")) - 1


def _ratio(arr: np.ndarray, times: np.ndarray, i: int, minutes: int) -> float:
    j = _back(times, i, minutes)
    return arr[i] / arr[j] - 1 if j >= 0 and arr[j] > 0 else np.nan


def _features(rec: dict, symbols: list[str]) -> np.ndarray:
    from dormant_quality import F

    out = np.full((len(rec["t"]), len(OI_FEATURES)), np.nan, np.float32)
    since = _since_minute()
    loaded: dict[int, dict | None] = {}
    for k in np.flatnonzero(rec["t"] >= since):
        sym = int(rec["sym"][k])
        if sym not in loaded:
            path = STATS_DIR / f"{symbols[sym]}.npz"
            loaded[sym] = dict(np.load(path)) if path.exists() else None
        s = loaded[sym]
        if s is None:
            continue
        # 提醒在 K 线收盘时发出；只用当时已经结束的 5 分钟统计（时间戳 ≤ 收盘时刻）。
        close = EPOCH + int(rec["t"][k]) * 60 + 60
        times = s["time"]
        i = int(np.searchsorted(times, close, side="right")) - 1
        if i < 48 or times[i] < close - 2 * STEP:
            continue

        oi = s["open_interest"]
        chg60 = float(rec["f"][k, F["chg60"]]) / 100
        q60 = 10 ** float(rec["f"][k, F["q60"]])
        j60 = _back(times, i, 60)
        out[k, 0] = _ratio(oi, times, i, 15)
        out[k, 1] = _ratio(oi, times, i, 60)
        out[k, 2] = _ratio(oi, times, i, 240)
        out[k, 3] = out[k, 1] / chg60 if chg60 > 0 else np.nan
        out[k, 4] = s["short_liq_usd"][j60 + 1 : i + 1].sum() / q60 if q60 > 0 else np.nan
        out[k, 5] = s["long_liq_usd"][j60 + 1 : i + 1].sum() / q60 if q60 > 0 else np.nan
        out[k, 6] = s["lsr_account"][i]
        out[k, 7] = s["lsr_account"][i] - s["lsr_account"][j60]
        out[k, 8] = s["top_lsr_size"][i]
        out[k, 9] = s["top_lsr_size"][i] - s["top_lsr_size"][j60]
        users = s["long_users"] + s["short_users"]
        out[k, 10] = _ratio(users, times, i, 60)
        out[k, 11] = _ratio(users, times, i, 240)
        share = np.divide(s["long_users"], users, out=np.full(len(users), np.nan), where=users > 0)
        out[k, 12] = share[i] - share[j60]
        buy = s["long_taker_size"][j60 + 1 : i + 1].sum()
        sell = s["short_taker_size"][j60 + 1 : i + 1].sum()
        out[k, 13] = buy / (buy + sell) if buy + sell > 0 else np.nan
        out[k, 14] = s["last_funding_rate"][i]
        out[k, 15] = np.log10(s["open_interest_usd"][i] + 1)
        out[k, 16] = s["open_interest_usd"][i] / q60 if q60 > 0 else np.nan
    return out


def cmd_attach(args) -> None:
    symbols = json.loads((QUALITY / "symbols.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for name in POPULATIONS:
        rec = load(name)
        x = _features(rec, symbols)
        np.save(OUT / f"{name}_oi.npy", x)
        recent = rec["t"] >= _since_minute()
        print(f"{name}: 6 月以来 {recent.sum()} 条，有持仓统计的 {np.isfinite(x[recent, 0]).mean():.1%}", flush=True)


def _labels(rec: dict) -> dict[str, np.ndarray]:
    hits, paths = rec["hits"], rec["paths"]
    b = hits[:, HIT_NAMES.index("u10d10h24")]
    resolved = (paths[:, 1] >= 0.10) | (paths[:, 2] <= -0.10)
    return {
        "先涨10%（分出胜负的）": np.where(resolved & (b >= 0), b, -1),
        "4小时后更高": np.where(np.isfinite(paths[:, 3]), (paths[:, 3] > 0).astype(int), -1),
        "T先涨20%": hits[:, HIT_NAMES.index("u20d10h24")].astype(int),
    }


def cmd_explore(args) -> None:
    import lightgbm as lgb

    data = {}
    for name in POPULATIONS:
        rec = load(name)
        x = np.load(OUT / f"{name}_oi.npy")
        keep = np.isfinite(x[:, 0])
        data[name] = (rec, x, keep)
    for name in POPULATIONS:
        rec, x, keep = data[name]
        print(f"\n== {name}：有持仓统计的 {keep.sum()} 条；"
              "各特征五等分的 先涨10%（分出胜负）/ 4小时后更高 / T / 条数 ==")
        labels = _labels(rec)
        for j, fname in enumerate(OI_FEATURES):
            v = x[:, j]
            m = keep & np.isfinite(v)
            if m.sum() < 300:
                continue
            edges = np.unique(np.nanpercentile(v[m], [20, 40, 60, 80]))
            b = np.searchsorted(edges, v, side="right")
            cells = []
            for q in range(len(edges) + 1):
                mm = m & (b == q)
                parts = [labels[key][mm] for key in labels]
                cells.append("/".join(f"{p[p >= 0].mean():.2f}" for p in parts) + f"/{mm.sum()}")
            print(f"  {fname:14s} " + "  ".join(cells) + "  分位 " + " ".join(f"{e:.3g}" for e in edges))

    # LightGBM：宽松候选加现行两组一起训练（前 2/3 时间），在后 1/3 时间上分别验证；对照只用 K 线特征。
    pooled = [data[name] for name in POPULATIONS]
    t_all = np.concatenate([rec["t"][keep] for rec, _, keep in pooled])
    cut = np.quantile(t_all, 2 / 3)
    for label in ("先涨10%（分出胜负的）", "4小时后更高", "T先涨20%"):
        print(f"\n== LightGBM：{label}（训练截止 {datetime.fromtimestamp(EPOCH + cut * 60, UTC):%Y-%m-%d}）==")
        for feats in ("K 线", "K 线 + 持仓"):
            xs, ys, ts, names = [], [], [], []
            for name, (rec, x, keep) in zip(POPULATIONS, pooled, strict=True):
                y = _labels(rec)[label]
                m = keep & (y >= 0)
                base = rec["f"][m]
                xs.append(base if feats == "K 线" else np.column_stack([base, x[m]]))
                ys.append(y[m])
                ts.append(rec["t"][m])
                names.append(np.full(m.sum(), name))
            xa, ya, ta, na = (np.concatenate(v) for v in (xs, ys, ts, names))
            train = ta < cut
            model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=80,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
            model.fit(xa[train], ya[train])
            for name in POPULATIONS:
                test = ~train & (na == name)
                if test.sum() < 100:
                    continue
                p = model.predict_proba(xa[test])[:, 1]
                yt = ya[test]
                top = p >= np.quantile(p, 0.8)
                print(f"  {feats:8s} 验证 {name} {test.sum()} 条 AUC {_auc(p, yt):.3f}，全部 {yt.mean():.3f}，"
                      f"最看好的 20% {yt[top].mean():.3f}")
            if feats != "K 线":
                gains = model.booster_.feature_importance("gain")
                names_all = list(FEATURE_NAMES) + list(OI_FEATURES)
                imp = sorted(zip(gains, names_all, strict=True), reverse=True)[:10]
                total = sum(v for v, _ in imp)
                print("  重要性 " + "，".join(f"{n} {v / total:.2f}" for v, n in imp))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--rate", type=float, default=8.0, help="每秒请求数，给实时监控留出余量")
    sub.add_parser("attach")
    sub.add_parser("explore")
    args = parser.parse_args()
    {"fetch": cmd_fetch, "attach": cmd_attach, "explore": cmd_explore}[args.cmd](args)


if __name__ == "__main__":
    main()
