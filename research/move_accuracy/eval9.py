"""第九轮样本外 / 补充月份评估（PLAN.md 第九轮「判据」）：选中的一组对第八轮方案、现行、随机基准。

用法：eval9.py [期] [--alt]   期默认 r9oos（2022-04 ~ 09，只运行一次）；其他期（oos、sup、valid、big）只作补充报告。
--alt 换成 PLAN.md「选参结果」里写定的描述性备选（200 ~ 274 条一档）。输出 r9/eval9_<期>[_alt].json
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
from common import ALL_MONTHS
from explore9 import R8_FAST, R8_SLOW, random9, table9
from r8 import CURRENT_LONG, CURRENT_SHORT, PERIODS, POOL, LeadIndex, Params, Table, alerts, chunks, days, load_chunk
from r9 import OUT9, atr_percent_at, with_long
from sim import Simulator

BOOT = 5000
REPORT = {"amp30_3": ("amp30", 3.0), "amp15_3": ("amp15", 3.0), "amp60_5": ("amp60", 5.0), "late30_2": ("late30", 2.0),
          "late60_3": ("late60", 3.0), "disp30_2": ("disp30", 2.0), "disp60_3": ("disp60", 3.0)}
MAIN, SECOND = ("amp30", 5.0), ("late30", 3.0)
FRESH_SECONDS = 1800
ATR_HOT = 1.3  # 高波动随机基准：与选中一组的 ATR 占比下限相同


def parse_part(text: str) -> tuple[str, Params, str, float | None]:
    v, a, b, c, pool, extra = text.split()
    tag = "atrpct" if extra.startswith("atrpct") else "burst"
    val = extra.removeprefix(tag)
    return v, Params(float(a), float(b), int(c), 15, 30.0, int(pool.removeprefix("pool"))), tag, (
        None if val == "None" else float(val))


def scheme_alerts(parts: list[tuple[str, Params, str, float | None]], months: list[str]) -> Table:
    out = []
    for v, p, tag, val in parts:
        ok_fn = None if val is None else (lambda rr, idx, tag=tag, val=val: rr[tag][idx] >= val)
        for files in chunks(v, months):
            rows = load_chunk(v, months, files)
            out.append(table9(rows, alerts(rows, p, ok_fn, sim=Simulator(rows)), v))
    return with_long(Table.concat(out))


def hit(tab: Table, metric: tuple[str, float]) -> np.ndarray:
    v = tab[metric[0]].astype(float)
    return np.where(np.isfinite(v), (v >= metric[1]).astype(float), np.nan)


def rate(tab: Table, metric: tuple[str, float]) -> float:
    h = hit(tab, metric)
    h = h[np.isfinite(h)]
    return float(h.mean()) if len(h) else float("nan")


def day_of(tab: Table) -> np.ndarray:
    return (tab["t"].astype(float) // 86400).astype(np.int64)


def boot_diff(a: Table, b: Table, metric: tuple[str, float], seed: int = 9) -> list[float]:
    """天块自助法：按 UTC 日整天重抽，比较 a − b 的比例差，返回点估计与 95% 区间。"""
    da, db = day_of(a), day_of(b)
    all_days = np.union1d(da, db)
    pos = {d: k for k, d in enumerate(all_days)}

    def per_day(tab, d):
        h = hit(tab, metric)
        ok = np.isfinite(h)
        k = np.array([pos[x] for x in d[ok]], np.int64)
        return (np.bincount(k, weights=h[ok], minlength=len(all_days)),
                np.bincount(k, minlength=len(all_days)).astype(float))

    sa, na = per_day(a, da)
    sb, nb = per_day(b, db)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(all_days), (BOOT, len(all_days)))
    diff = sa[pick].sum(1) / np.maximum(na[pick].sum(1), 1) - sb[pick].sum(1) / np.maximum(nb[pick].sum(1), 1)
    point = sa.sum() / max(na.sum(), 1) - sb.sum() / max(nb.sum(), 1)
    return [round(float(point), 4), round(float(np.quantile(diff, 0.025)), 4), round(float(np.quantile(diff, 0.975)), 4)]


def summary(tab: Table, n_days: float, lead: LeadIndex | None = None) -> dict:
    out = {"n": len(tab), "per_day": round(len(tab) / n_days, 1)}
    if not len(tab):
        return out
    out["big5"] = round(rate(tab, MAIN), 4)
    out["late3"] = round(rate(tab, SECOND), 4)
    for k, m in REPORT.items():
        out[k] = round(rate(tab, m), 4)
    for f in ("amp30", "late30", "disp30", "fwd30"):
        v = tab[f].astype(float)
        out[f"{f}_med"] = round(float(np.nanmedian(v)), 3)
    out["fwd30_mean"] = round(float(np.nanmean(tab["fwd30"].astype(float))), 3)
    if "stem" in tab.cols and tab["window"][0] != "rand":
        sym = np.array([s.rsplit("-", 1)[0] for s in tab["stem"].astype(str)])
        _, counts = np.unique(sym, return_counts=True)
        out["symbols"] = int(len(counts))
        out["top5_share"] = round(float(np.sort(counts)[::-1][:5].sum() / len(tab)), 4)
        for d, name in ((1, "up"), (-1, "down")):
            sub = tab.take(tab["dir"] == d)
            out[f"big5_{name}"] = round(rate(sub, MAIN), 4) if len(sub) else None
            out[f"late3_{name}"] = round(rate(sub, SECOND), 4) if len(sub) else None
    if "stem" in tab.cols and tab["window"][0] != "rand":
        # 首条提醒：同一方案、同一合约前 30 分钟没有提醒；连续报出的后几条落在已经疯起来的行情里，自然跟着大波动
        sym = np.array([s.rsplit("-", 1)[0] for s in tab["stem"].astype(str)])
        t = tab["t"].astype(float)
        order = np.lexsort((t, sym))
        prev_gap = np.full(len(tab), np.inf)
        same = sym[order][1:] == sym[order][:-1]
        prev_gap[order[1:][same]] = np.diff(t[order])[same]
        fresh = tab.take(prev_gap > FRESH_SECONDS)
        out["fresh_per_day"] = round(len(fresh) / n_days, 1)
        out["big5_fresh"] = round(rate(fresh, MAIN), 4) if len(fresh) else None
        out["late3_fresh"] = round(rate(fresh, SECOND), 4) if len(fresh) else None
        day = (t // 86400).astype(np.int64)
        pairs = np.unique(np.char.add(sym, day.astype(str)))
        out["symbols_per_day"] = round(len(pairs) / n_days, 1)
    if lead is not None and len(tab):
        ld = lead.lead(tab)
        ok = np.isfinite(ld)
        out["matched"] = round(float(ok.mean()), 3)
        out["lead_median"] = round(float(np.median(ld[ok])), 1) if ok.any() else None
    return out


def monthly(tab: Table, months: list[str]) -> dict:
    res = {}
    for m in months:
        sub = tab.take(tab["month"] == ALL_MONTHS.index(m)) if len(tab) else tab
        res[m] = {"n": len(sub), "big5": round(rate(sub, MAIN), 4) if len(sub) else None,
                  "late3": round(rate(sub, SECOND), 4) if len(sub) else None}
    return res


ALT = "L10F10 2.5 1.0 1 pool0 atrpct1.3 + L30F30 3.0 1.0 1 pool0 atrpct1.3"


def main(period: str, alt: bool = False) -> None:
    months = PERIODS[period]
    n_days = days(months)
    sel = {"name": ALT} if alt else json.loads((OUT9 / "select9.json").read_text(encoding="utf-8"))["selected"]
    parts = [parse_part(x.strip()) for x in sel["name"].split("+")]
    chosen = scheme_alerts(parts, months)
    r8 = Table.concat([scheme_alerts([(R8_FAST[0], R8_FAST[1], "burst", None)], months),
                       scheme_alerts([(R8_SLOW[0], R8_SLOW[1], "burst", None)], months)])
    cur = Table.concat([scheme_alerts([(CURRENT_SHORT[0], CURRENT_SHORT[1], "burst", None)], months),
                        scheme_alerts([(CURRENT_LONG[0], CURRENT_LONG[1], "burst", None)], months)])
    rnd = random9(months)
    rnd_atr = atr_percent_at(rnd["stem"].astype(str), rnd["t"].astype(float), rnd["e5"].astype(float))
    rnd_hot = rnd.take(rnd_atr >= ATR_HOT)
    lead = LeadIndex(cur)
    res = {
        "period": period,
        "months": months,
        "selected": sel["name"],
        "chosen": summary(chosen, n_days, lead),
        "r8": summary(r8, n_days, lead),
        "current": summary(cur, n_days),
        "random": summary(rnd, n_days),
        "random_hot": summary(rnd_hot, n_days) | {"share": round(len(rnd_hot) / max(len(rnd), 1), 4)},
        "diff_vs_r8": {"big5": boot_diff(chosen, r8, MAIN), "late3": boot_diff(chosen, r8, SECOND)},
        "diff_vs_current": {"big5": boot_diff(chosen, cur, MAIN), "late3": boot_diff(chosen, cur, SECOND)},
        "monthly": {"chosen": monthly(chosen, months), "r8": monthly(r8, months), "current": monthly(cur, months)},
        "windows": {w: summary(chosen.take(chosen["window"] == w), n_days) for w in sorted(set(chosen["window"]))},
        "pool": POOL,
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    c, r = res["chosen"], res
    res["criteria"] = {
        "1_big5_vs_r8_ci_low>0": r["diff_vs_r8"]["big5"][1] > 0,
        "2_late3_vs_r8_ci_low>0": r["diff_vs_r8"]["late3"][1] > 0,
        "3_above_current_and_random": all(c[k] > r[b][k] for k in ("big5", "late3") for b in ("current", "random")),
        "4_per_day<=current/2": c["per_day"] <= r["current"]["per_day"] / 2,
    }
    (OUT9 / f"eval9_{period}{'_alt' if alt else ''}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("selected", "chosen", "r8", "current", "random", "random_hot", "diff_vs_r8",
                                           "diff_vs_current", "criteria")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "r9oos", "--alt" in sys.argv)
