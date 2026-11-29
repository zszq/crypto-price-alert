"""第八轮动能口径的分档探索（只用选参期）：读 explore8.py base2 存下的各窗口最宽一组提醒明细。

按特征十分位分档看顺向先到 go10、逆向先到 back10、死提醒率、领先秒数，两个年度分开；
条件按「过滤提醒」近似（真实检测器里条件只拦那一秒、之后的秒仍可能提醒），只用来挑候选族，选参时按检测器口径重算。
用法：explore8b.py bins | pairs
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
from r8 import FEATURES, OUT, SEL, SHORTS, YEARS, Table, days, dead, dump, first_go, month_mask, nanmean, short_name


def load_lax(name: str) -> Table:
    with np.load(OUT / f"lax_{name}.npz") as d:
        return Table({k: d[k] for k in d.files})


def back(tab: Table, x: float = 1.0) -> np.ndarray:
    """逆向先到 −x%：与 go10 合起来看方向，只看 go10 会把单纯波动大当成动能。"""
    flipped = Table({"tu": tab["td"], "td": tab["tu"]})
    return first_go(flipped, x)


def stats(tab: Table, mask: np.ndarray, n_days: float) -> dict:
    sub = tab.take(mask)
    go, bk = first_go(sub), back(sub)
    lead = sub["lead"]
    ok = np.isfinite(lead)
    out = {
        "per_day": round(len(sub) / n_days, 1),
        "go10": round(nanmean(go), 4),
        "back10": round(nanmean(bk), 4),
        "dead": round(nanmean(dead(sub)), 4),
        "lead": round(float(np.median(lead[ok])), 1) if ok.any() else None,
    }
    for y, months in enumerate(YEARS):
        m = month_mask(sub, months)
        out[f"go_y{y + 1}"] = round(nanmean(go[m]), 4)
        out[f"bk_y{y + 1}"] = round(nanmean(bk[m]), 4)
    return out


def bins() -> None:
    n_days = days(SEL)
    res = {}
    for n in SHORTS:
        name = short_name(n)
        tab = load_lax(name)
        out = {"all": stats(tab, np.ones(len(tab), bool), n_days)}
        print("==", name, out["all"], flush=True)
        for f in FEATURES:
            x = tab[f].astype(float)
            ok = np.isfinite(x)
            edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, 11)))
            if len(edges) < 3:
                continue
            k = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
            rows = []
            for q in range(len(edges) - 1):
                row = {"lo": round(float(edges[q]), 4), "hi": round(float(edges[q + 1]), 4)}
                row.update(stats(tab, ok & (k == q), n_days))
                rows.append(row)
            out[f] = rows
            print(f"  {f:7}", " ".join(f"{r['go10']:.3f}/{r['back10']:.3f}" for r in rows), flush=True)
        res[name] = out
    dump("explore2_bins.json", res)


def pairs() -> None:
    """两个特征各取一侧阈值（十分位点）的组合：找条数够、go10 两年都高且 go10 明显高于 back10 的。"""
    n_days = days(SEL)
    res = {}
    for n in SHORTS:
        name = short_name(n)
        tab = load_lax(name)
        go, bk = first_go(tab), back(tab)
        y1 = month_mask(tab, YEARS[0])
        cuts = {}
        for f in FEATURES:
            x = tab[f].astype(float)
            q = np.nanquantile(x, np.linspace(0.1, 0.9, 9))
            for v in q:
                cuts[(f, ">=", round(float(v), 4))] = x >= v
                cuts[(f, "<=", round(float(v), 4))] = x <= v
        found = []
        keys = list(cuts)
        for a, b in itertools.combinations(keys, 2):
            if a[0] == b[0]:
                continue
            m = cuts[a] & cuts[b]
            per_day = m.sum() / n_days
            if not 60 <= per_day <= 300:
                continue
            g1, g2 = nanmean(go[m & y1]), nanmean(go[m & ~y1])
            k1, k2 = nanmean(bk[m & y1]), nanmean(bk[m & ~y1])
            found.append((min(g1 - k1, g2 - k2), min(g1, g2), a, b, round(per_day, 1), g1, g2, k1, k2))
        found.sort(key=lambda r: r[0], reverse=True)
        res[name] = [
            {"a": list(r[2]), "b": list(r[3]), "per_day": r[4], "go_y": [round(r[5], 4), round(r[6], 4)],
             "bk_y": [round(r[7], 4), round(r[8], 4)]}
            for r in found[:40]
        ]
        print("==", name, flush=True)
        for r in res[name][:15]:
            print(" ", r, flush=True)
    dump("explore2_pairs.json", res)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"bins": bins, "pairs": pairs}[sys.argv[1]]()
