"""第九轮选参期探索（PLAN.md 第九轮，只用选参期 24 个月）：提醒后动能多大、持续多久，不分方向。

用法：
  explore9.py refs     现行、第八轮两组、随机基准的提醒明细（带长时标签）存进 r9/，并打印各指标
  explore9.py lax      各短窗口宽松门槛的提醒明细（带长时标签，供分档）
  explore9.py bins     宽松门槛提醒按特征十分位分档，两个年度分开
"""

from __future__ import annotations

import sys

import numpy as np
from common import ALL_MONTHS
from engine8 import ROWS8
from r8 import (
    CURRENT_LONG,
    CURRENT_SHORT,
    FEATURES,
    POOL,
    SEL,
    SHORTS,
    YEARS,
    Params,
    Table,
    alerts,
    chunks,
    days,
    dump,
    load_chunk,
    month_mask,
    short_name,
)
from r9 import OUT9, with_long
from sim import Simulator

# 第八轮写进 instant-round8 分支 config/default/instant.yaml 的两组（慢窗口按选参时的 L30F30 近似，检测器是 L30F5）
R8_FAST = ("L5F5", Params(1.6, 1.0, 1, 15, 30.0, POOL))
R8_SLOW = ("L30F30", Params(3.0, 1.0, 2, 15, 30.0, POOL))
LAX = {5: Params(1.0, 1.0, 1, 15, 30.0, POOL), 10: Params(1.0, 1.0, 1, 15, 30.0, POOL),
       20: Params(1.0, 1.0, 1, 15, 30.0, POOL), 30: Params(1.0, 1.0, 1, 15, 30.0, POOL)}


def table9(rows, idx: np.ndarray, window: str) -> Table:
    """与 r8.table 相同，另带 e5（长时标签以它为入场价）。"""
    cols = {
        "stem": np.array(rows.symbols)[rows.group[idx]],
        "month": rows.month[idx],
        "t": rows["t"][idx],
        "dir": rows["dir"][idx],
        "window": np.full(len(idx), window),
        "e5": rows["e5"][idx],
        "tu": rows["tu"][idx],
        "td": rows["td"][idx],
        "rd": rows["rd"][idx],
        "mfe": rows["mfe"][idx],
        "mae": rows["mae"][idx],
    }
    for f in FEATURES:
        cols[f] = rows[f][idx]
    return Table(cols)


def collect(name: str, params: list[Params], months: list[str]) -> list[Table]:
    parts: list[list[Table]] = [[] for _ in params]
    for files in chunks(name, months):
        rows = load_chunk(name, months, files)
        sim = Simulator(rows)
        for j, p in enumerate(params):
            parts[j].append(table9(rows, alerts(rows, p, sim=sim), name))
    return [with_long(Table.concat(p)) for p in parts]


def random9(months: list[str]) -> Table:
    parts = []
    for path in sorted(ROWS8.glob("*.npz")):
        stem = path.stem
        if ".tmp" in path.name or stem.rsplit("-", 1)[1] not in months:
            continue
        with np.load(path) as d:
            if "rand_e5" not in d:
                continue
            ok = (d["rand_pool"] >> POOL) & 1 == 1
            n = int(ok.sum())
            parts.append(Table({
                "stem": np.full(n, stem),
                "month": np.full(n, ALL_MONTHS.index(stem.rsplit("-", 1)[1]), np.int8),
                "t": d["rand_t"][ok],
                "dir": d["rand_dir"][ok],
                "window": np.full(n, "rand"),
                "e5": d["rand_e5"][ok],
                "tu": d["rand_tu"][ok],
                "td": d["rand_td"][ok],
                "rd": d["rand_rd"][ok],
                "mfe": d["rand_mfe"][ok],
                "mae": d["rand_mae"][ok],
            }))
    return with_long(Table.concat(parts))


def save(tab: Table, name: str) -> None:
    OUT9.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT9 / f"{name}.npz", **tab.cols)


def load9(name: str) -> Table:
    with np.load(OUT9 / f"{name}.npz") as d:
        return Table({k: d[k] for k in d.files})


def fin(x) -> np.ndarray:
    x = np.asarray(x, float)
    return x[np.isfinite(x)]


def describe(tab: Table, n_days: float) -> dict:
    out = {"per_day": round(len(tab) / n_days, 1)}
    if not len(tab):
        return out
    for h in (15, 30, 60):
        amp, disp, late = fin(tab[f"amp{h}"]), fin(tab[f"disp{h}"]), fin(tab[f"late{h}"])
        out[f"amp{h}_med"] = round(float(np.median(amp)), 3)
        out[f"disp{h}_med"] = round(float(np.median(disp)), 3)
        out[f"late{h}_med"] = round(float(np.median(late)), 3)
        for x in (2, 3, 5):
            out[f"amp{h}>={x}"] = round(float((amp >= x).mean()), 4)
        for x in (1, 2, 3):
            out[f"disp{h}>={x}"] = round(float((disp >= x).mean()), 4)
            out[f"late{h}>={x}"] = round(float((late >= x).mean()), 4)
        out[f"fwd{h}_mean"] = round(float(np.mean(fin(tab[f"fwd{h}"]))), 4)
    out["nan30"] = round(float(np.isnan(tab["amp30"].astype(float)).mean()), 4)
    return out


def by_year(tab: Table, n_days_y: list[float]) -> list[dict]:
    return [describe(tab.take(month_mask(tab, y)), d) for y, d in zip(YEARS, n_days_y, strict=True)]


def refs() -> None:
    n_days = days(SEL)
    ny = [days(y) for y in YEARS]
    cur_s, = collect(CURRENT_SHORT[0], [CURRENT_SHORT[1]], SEL)
    cur_l, = collect(CURRENT_LONG[0], [CURRENT_LONG[1]], SEL)
    cur = Table.concat([cur_s, cur_l])
    save(cur, "current_sel")
    r8f, = collect(R8_FAST[0], [R8_FAST[1]], SEL)
    r8s, = collect(R8_SLOW[0], [R8_SLOW[1]], SEL)
    save(Table.concat([r8f, r8s]), "r8_sel")
    rnd = random9(SEL)
    save(rnd, "random_sel")
    res = {}
    for key, tab in (("current", cur), ("current_L30", cur_s), ("current_L180", cur_l), ("r8", Table.concat([r8f, r8s])),
                     ("r8_fast", r8f), ("r8_slow", r8s), ("random", rnd)):
        res[key] = {"all": describe(tab, n_days), "years": by_year(tab, ny)}
        print(key, res[key]["all"], flush=True)
    dump("../r9/refs.json", res)


def lax() -> None:
    for n in SHORTS:
        name = short_name(n)
        tab, = collect(name, [LAX[n]], SEL)
        save(tab, f"lax_{name}")
        print(name, describe(tab, days(SEL)), flush=True)


def bins() -> None:
    n_days = days(SEL)
    keys = ("per_day", "amp30>=3", "late30>=2", "disp30>=2", "amp30_med", "late30_med")
    res = {}
    for n in SHORTS:
        name = short_name(n)
        tab = load9(f"lax_{name}")
        out = {"all": describe(tab, n_days)}
        print("==", name, {k: out["all"][k] for k in keys}, flush=True)
        for f in FEATURES:
            x = tab[f].astype(float)
            ok = np.isfinite(x)
            edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, 11)))
            if len(edges) < 3:
                continue
            k = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
            rows = []
            for q in range(len(edges) - 1):
                sub = tab.take(ok & (k == q))
                row = {"lo": round(float(edges[q]), 4), "hi": round(float(edges[q + 1]), 4)}
                row |= {kk: v for kk, v in describe(sub, n_days).items() if kk in keys}
                row["years"] = [{kk: v for kk, v in d.items() if kk in keys}
                                for d in by_year(sub, [days(y) for y in YEARS])]
                rows.append(row)
            out[f] = rows
            print(f"  {f:7}", " ".join(f"{r['lo']:.3g}:{r['amp30>=3']:.2f}/{r['late30>=2']:.2f}" for r in rows),
                  flush=True)
        res[name] = out
    dump("../r9/bins.json", res)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"refs": refs, "lax": lax, "bins": bins}[sys.argv[1]]()
