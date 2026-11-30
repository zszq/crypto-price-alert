"""第九轮网格（PLAN.md 第九轮「候选族」）：每个窗口变体、每组参数按检测器口径算提醒，按月汇总长时指标。

长时标签按块只算一次（最宽门槛下可能提醒的行），各组参数的提醒直接取用，不必每组重新查 K 线。
两个窗口的组合各自判定、各自冷却（与检测器相同），组合的指标就是两个单窗口按月相加，选参时再合。

用法：grid9.py 变体 [期 [base|atrpct]]   输出 r9/grid_<期>_<变体>[_atrpct].json（atrpct 为 PLAN.md「候选族补充」）
"""

from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np
from r8 import PERIODS, Params, chunks, load_chunk
from r9 import OUT9, long_labels
from sim import Simulator

# 指标：（标签, 门槛），按条计「达到门槛」的比例；门槛在 PLAN.md 第九轮「判据」一节写定，这里多算几档供报告
METRICS = {
    "amp15_3": ("amp15", 3.0),
    "amp30_3": ("amp30", 3.0),
    "amp30_5": ("amp30", 5.0),
    "amp60_5": ("amp60", 5.0),
    "late15_2": ("late15", 2.0),
    "late30_2": ("late30", 2.0),
    "late30_3": ("late30", 3.0),
    "late60_3": ("late60", 3.0),
    "disp30_2": ("disp30", 2.0),
    "disp60_3": ("disp60", 3.0),
}
SHORT_VARIANTS = ("L5F5", "L10F10", "L20F20", "L30F30")
CHANGES = (1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0)
ATRS = (1.0, 1.5, 2.0)
CONFIRMS = (1, 2)
POOLS = (0, 1, 2)  # 500 万、800 万、2000 万
BURSTS = (None, 2.0, 4.0)  # 成交暴增（最近 60 秒笔数 ÷ 1 小时每分钟均值）
ATR_PCTS = (0.5, 0.7, 0.9, 1.1, 1.3)  # 补充候选：ATR ÷ 价格（%），成交暴增不限
TRADES, COOLDOWN = 15, 30.0
# 长窗口（180 秒）：rows8 只存了现行门槛（1.6%、1.8 ATR）以上的行，只能往严里调
LONG_CHANGES = (1.6, 2.0, 2.5, 3.0, 4.0)
LONG_ATRS = (1.8, 2.5)
LONG_CONFIRM, LONG_TRADES, LONG_COOLDOWN = 3, 30, 180.0
LAX_LONG = Params(1.6, 1.8, 3, 30, 180.0, 0)
LAX_SHORT = Params(1.0, 1.0, 1, 15, 30.0, 0)


def grid(variant: str, family: str = "base") -> list[tuple[Params, float | None]]:
    if family == "atrpct":
        combos = itertools.product(CHANGES, ATRS, CONFIRMS, POOLS, ATR_PCTS)
        return [(Params(a, b, c, TRADES, COOLDOWN, p), x) for a, b, c, p, x in combos]
    if variant.startswith("L180"):
        combos = itertools.product(LONG_CHANGES, LONG_ATRS, POOLS, BURSTS)
        return [(Params(a, b, LONG_CONFIRM, LONG_TRADES, LONG_COOLDOWN, p), r) for a, b, p, r in combos]
    combos = itertools.product(CHANGES, ATRS, CONFIRMS, POOLS, BURSTS)
    return [(Params(a, b, c, TRADES, COOLDOWN, p), r) for a, b, c, p, r in combos]


def key(p: Params, extra: float | None, family: str = "base") -> str:
    tag = "atrpct" if family == "atrpct" else "burst"
    return f"{p.a} {p.b} {p.c} pool{p.pool} {tag}{extra}"


def labels_for(rows, idx: np.ndarray) -> dict[str, np.ndarray]:
    n = len(rows)
    lab = {f: np.full(n, np.nan, np.float32) for f in {m[0] for m in METRICS.values()}}
    if not len(idx):
        return lab
    stems = np.array(rows.symbols)[rows.group[idx]]
    got = long_labels(stems, rows["t"][idx].astype(float), rows["dir"][idx].astype(float), rows["e5"][idx],
                      rows["rd"][idx], rows["mfe"][idx], rows["mae"][idx])
    for f in lab:
        lab[f][idx] = got[f]
    return lab


def run(variant: str, period: str, family: str = "base") -> None:
    months = PERIODS[period]
    from common import ALL_MONTHS

    mpos = {ALL_MONTHS.index(m): j for j, m in enumerate(months)}
    cands = grid(variant, family)
    agg = {key(p, r, family): {"n": [0] * len(months)} | {f"{m}{s}": [0] * len(months) for m in METRICS for s in ("", "_n")}
           for p, r in cands}
    lax = LAX_LONG if variant.startswith("L180") else LAX_SHORT
    t0 = time.time()
    for ci, files in enumerate(chunks(variant, months)):
        rows = load_chunk(variant, months, files)
        sim = Simulator(rows)
        lab = labels_for(rows, sim.eligible(lax))
        hits = {f: {th: np.isfinite(v) & (v >= th) for th in {m[1] for m in METRICS.values() if m[0] == f}}
                for f, v in lab.items()}
        valid = {f: np.isfinite(v) for f, v in lab.items()}
        for p, r in cands:
            if r is None:
                ok_fn = None
            elif family == "atrpct":
                ok_fn = lambda rr, idx, r=r: rr["atrpct"][idx] >= r  # noqa: E731
            else:
                ok_fn = lambda rr, idx, r=r: rr["burst"][idx] >= r  # noqa: E731
            from r8 import alerts

            idx = alerts(rows, p, ok_fn, sim=sim)
            mon = np.array([mpos[m] for m in rows.month[idx]], np.int64)
            a = agg[key(p, r, family)]
            cnt = np.bincount(mon, minlength=len(months))
            a["n"] = [x + int(y) for x, y in zip(a["n"], cnt, strict=True)]
            for m, (f, th) in METRICS.items():
                s = np.bincount(mon, weights=hits[f][th][idx], minlength=len(months))
                c = np.bincount(mon, weights=valid[f][idx], minlength=len(months))
                a[m] = [x + float(y) for x, y in zip(a[m], s, strict=True)]
                a[f"{m}_n"] = [x + float(y) for x, y in zip(a[f"{m}_n"], c, strict=True)]
        print(variant, period, "chunk", ci, len(rows), round(time.time() - t0), flush=True)
    OUT9.mkdir(parents=True, exist_ok=True)
    suffix = "" if family == "base" else f"_{family}"
    (OUT9 / f"grid_{period}_{variant}{suffix}.json").write_text(json.dumps({"months": months, "agg": agg}), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "sel", sys.argv[3] if len(sys.argv) > 3 else "base")
