"""第八轮探索（只用选参期 24 个月）：现行与随机基准、各窗口长度的基础门槛、特征分档的先到差。

用法：explore8.py current | base | bins | current2 | base2

current/base/bins 按先到差（扣费盈亏）口径；用户明确不看盈亏、要的是提醒后有没有一段能跟的动能，
current2/base2 按动能口径重做，并把各窗口最宽的一组提醒明细存下来做分档与组合条件。
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
from common import ALL_MONTHS
from engine8 import ROWS8
from r8 import (
    CURRENT_LONG,
    FEATURES,
    OUT,
    POOL,
    SEL,
    SHORTS,
    YEARS,
    LeadIndex,
    Params,
    Table,
    alerts,
    big,
    bracket_pnl,
    chunks,
    days,
    dead,
    dump,
    first_go,
    hold,
    load_chunk,
    load_current,
    long_name,
    month_mask,
    nanmean,
    nanmedian,
    save_current,
    short_name,
    side,
    table,
    touch_score,
)
from sim import Simulator


def summary(tab: Table, n_days: float, lead: np.ndarray | None = None) -> dict:
    out = {
        "n": len(tab),
        "per_day": round(len(tab) / n_days, 1),
        "D": round(nanmean(touch_score(tab["tu"], tab["td"])), 4),
        "D03": round(nanmean(touch_score(tab["tu"], tab["td"], 0.3)), 4),
        "D10": round(nanmean(touch_score(tab["tu"], tab["td"], 1.0)), 4),
        "side30": round(nanmean(side(tab, 30)), 4),
        "side60": round(nanmean(side(tab, 60)), 4),
        "pnl": round(nanmean(bracket_pnl(tab)), 4),
    }
    if "ret" in tab.cols:
        out["hold5"] = round(nanmean(hold(tab, 5)), 4)
    for y, months in enumerate(YEARS):
        m = month_mask(tab, months)
        out[f"D_y{y + 1}"] = round(nanmean(touch_score(tab["tu"][m], tab["td"][m])), 4)
    if lead is not None:
        ok = np.isfinite(lead)
        out["matched"] = round(float(ok.mean()), 3) if len(lead) else 0
        out["lead_median"] = float(np.median(lead[ok])) if ok.any() else None
        out["lead_ge5"] = round(float((lead[ok] >= 5).mean()), 3) if ok.any() else None
    return out


def summary2(tab: Table, n_days: float, lead: np.ndarray | None = None) -> dict:
    """动能口径（用户明确不看扣费盈亏）：提醒后还有没有一段够大、能跟着操作的走势。"""
    go10, go05 = first_go(tab, 1.0), first_go(tab, 0.5)
    out = {
        "n": len(tab),
        "per_day": round(len(tab) / n_days, 1),
        "go10": round(nanmean(go10), 4),
        "go05": round(nanmean(go05), 4),
        "dead": round(nanmean(dead(tab)), 4),
        "big": round(nanmean(big(tab)), 4),
        "mfe180": round(nanmedian(tab["mfe"][:, 1]), 3),
        "mae180": round(nanmedian(tab["mae"][:, 1]), 3),
    }
    for y, months in enumerate(YEARS):
        m = month_mask(tab, months)
        out[f"go10_y{y + 1}"] = round(nanmean(go10[m]), 4)
        out[f"dead_y{y + 1}"] = round(nanmean(dead(tab.take(m))), 4)
    if lead is not None:
        ok = np.isfinite(lead)
        out["matched"] = round(float(ok.mean()), 3) if len(lead) else 0
        out["lead_median"] = float(np.median(lead[ok])) if ok.any() else None
        out["lead_ge5"] = round(float((lead[ok] >= 5).mean()), 3) if ok.any() else None
    return out


def random_table(months: list[str]) -> Table:
    parts = []
    for path in sorted(ROWS8.glob("*.npz")):
        sym_month = path.stem
        if ".tmp" in path.name or sym_month.rsplit("-", 1)[1] not in months:
            continue
        with np.load(path) as d:
            if "rand_tu" not in d:
                continue
            ok = (d["rand_pool"] >> POOL) & 1 == 1
            parts.append(
                Table(
                    {
                        "month": np.full(ok.sum(), ALL_MONTHS.index(sym_month.rsplit("-", 1)[1]), np.int8),
                        "t": d["rand_t"][ok],
                        "tu": d["rand_tu"][ok],
                        "td": d["rand_td"][ok],
                        "rd": d["rand_rd"][ok],
                        "mfe": d["rand_mfe"][ok],
                        "mae": d["rand_mae"][ok],
                    }
                )
            )
    return Table.concat(parts)


def current() -> None:
    save_current("sel")
    cur = load_current("sel")
    n_days = days(SEL)
    res = {"current": summary(cur, n_days), "random": summary(random_table(SEL), n_days)}
    for w in ("L30F30", "L180F30"):
        res[f"current_{w}"] = summary(cur.take(cur["window"] == w), n_days)
    dump("explore_current.json", res)
    print(res)


def base() -> None:
    """各窗口长度在几档基础门槛下（不加条件）的条数、先到差、领先秒数。"""
    lead_index = LeadIndex(load_current("sel"))
    n_days = days(SEL)
    res = {}
    grid = list(itertools.product((0.8, 1.0, 1.3, 1.6), (1.0, 1.5, 2.0), (1, 2)))
    for n in SHORTS:
        name = short_name(n)
        tabs = {g: [] for g in grid}
        for files in chunks(name, SEL):
            rows = load_chunk(name, SEL, files)
            sim = Simulator(rows)
            for a, b, c in grid:
                tabs[(a, b, c)].append(table(rows, alerts(rows, Params(a, b, c, 15, 30.0, POOL), sim=sim), name))
        for g, parts in tabs.items():
            tab = Table.concat(parts)
            res[f"{name} {g}"] = summary(tab, n_days, lead_index.lead(tab))
            print(name, g, res[f"{name} {g}"], flush=True)
        # 长窗口现行参数（补齐上限跟随这个短窗口）
        lname = long_name(n)
        parts = []
        for files in chunks(lname, SEL):
            rows = load_chunk(lname, SEL, files)
            parts.append(table(rows, alerts(rows, CURRENT_LONG[1]), lname))
        tab = Table.concat(parts)
        res[f"{lname} current"] = summary(tab, n_days, lead_index.lead(tab))
        print(lname, res[f"{lname} current"], flush=True)
    dump("explore_base.json", res)


def bins() -> None:
    """宽松基础门槛的提醒里，每个特征十分位分档的先到差（两个年度分开），找能拉开的条件。"""
    res = {}
    for n, (a, b, c) in ((5, (0.8, 1.0, 1)), (10, (1.0, 1.0, 1)), (20, (1.0, 1.0, 1)), (30, (1.0, 1.0, 1))):
        name = short_name(n)
        parts = []
        for files in chunks(name, SEL):
            rows = load_chunk(name, SEL, files)
            parts.append(table(rows, alerts(rows, Params(a, b, c, 15, 30.0, POOL)), name))
        tab = Table.concat(parts)
        score = touch_score(tab["tu"], tab["td"])
        s60 = side(tab, 60)
        out = {}
        for f in FEATURES:
            x = tab[f].astype(float)
            ok = np.isfinite(x) & np.isfinite(score)
            if ok.sum() < 1000:
                continue
            edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, 11)))
            k = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
            rows_out = []
            for q in range(len(edges) - 1):
                m = ok & (k == q)
                row = {"lo": round(float(edges[q]), 4), "hi": round(float(edges[q + 1]), 4), "n": int(m.sum()),
                       "D": round(nanmean(score[m]), 4), "side60": round(nanmean(s60[m]), 4)}
                for y, months in enumerate(YEARS):
                    my = m & month_mask(tab, months)
                    row[f"D_y{y + 1}"] = round(nanmean(score[my]), 4)
                rows_out.append(row)
            out[f] = rows_out
        res[name] = {"base": [a, b, c], "n": len(tab), "D": round(nanmean(score), 4), "bins": out}
        print(name, len(tab), flush=True)
    dump("explore_bins.json", res)


def current2() -> None:
    cur = load_current("sel")
    n_days = days(SEL)
    res = {"current": summary2(cur, n_days), "random": summary2(random_table(SEL), n_days)}
    for w in ("L30F30", "L180F30"):
        res[f"current_{w}"] = summary2(cur.take(cur["window"] == w), n_days)
    dump("explore2_current.json", res)
    print(res, flush=True)


GRID2 = list(itertools.product((0.8, 1.0, 1.3, 1.6), (1.0, 1.5, 2.0), (1, 2), (5, 15)))
LAX = {5: (0.8, 1.0, 1, 5), 10: (0.8, 1.0, 1, 5), 20: (1.0, 1.0, 1, 15), 30: (1.0, 1.0, 1, 15)}


def base2() -> None:
    """各窗口的基础门槛（含最低笔数 5 / 15）按动能口径；每个窗口最宽的一组另存明细，供分档与组合条件离线探索。"""
    lead_index = LeadIndex(load_current("sel"))
    n_days = days(SEL)
    res = {}
    for n in SHORTS:
        name = short_name(n)
        tabs = {g: [] for g in GRID2}
        for files in chunks(name, SEL):
            rows = load_chunk(name, SEL, files)
            sim = Simulator(rows)
            for a, b, c, k in GRID2:
                tabs[(a, b, c, k)].append(table(rows, alerts(rows, Params(a, b, c, k, 30.0, POOL), sim=sim), name))
        for g, parts in tabs.items():
            tab = Table.concat(parts)
            lead = lead_index.lead(tab)
            res[f"{name} {g}"] = summary2(tab, n_days, lead)
            print(name, g, res[f"{name} {g}"], flush=True)
            if g == LAX[n]:
                cols = dict(tab.cols)
                cols["lead"] = lead
                np.savez_compressed(OUT / f"lax_{name}.npz", **cols)
        dump("explore2_base.json", res)
    lname = long_name(30)
    parts = []
    for files in chunks(lname, SEL):
        rows = load_chunk(lname, SEL, files)
        parts.append(table(rows, alerts(rows, CURRENT_LONG[1]), lname))
    tab = Table.concat(parts)
    res[f"{lname} current"] = summary2(tab, n_days, lead_index.lead(tab))
    dump("explore2_base.json", res)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"current": current, "base": base, "bins": bins, "current2": current2, "base2": base2}[sys.argv[1]]()
