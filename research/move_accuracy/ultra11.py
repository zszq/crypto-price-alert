"""第十一轮（PLAN.md 第十一轮）：超短提醒加一个 60 秒短窗口，只看它比第九轮与超短提醒 3 分钟窗口多报的那些提醒。

行来自 engine10.py 的 rows10/（L60F60、L180F60，检测器两个窗口时补齐上限取最短的 60 秒）。
选参规则与第十轮相同（slow10.run_grid / run_select），只换行、候选、「之前报过」的口径与条数下限。

用法：
  ultra11.py grid          选参期网格，输出 r11/grid_sel.json
  ultra11.py select        选参与 PBO，输出 r11/select.json
  ultra11.py eval [期]     样本外（默认 r9oos，只运行一次）或补充月份，输出 r11/eval_<期>.json
"""

from __future__ import annotations

import itertools
import json
import sys
from datetime import UTC, datetime

import numpy as np
from common import ALL_MONTHS
from engine10 import ROWS10
from eval9 import ATR_HOT, MAIN, SECOND, boot_diff, rate, scheme_alerts, summary
from explore9 import R8_FAST, R8_SLOW, random9, table9
from r8 import PERIODS, SEL, Params, Table, alerts, chunks, days, load_chunk
from r9 import OUT9, atr_percent_at, with_long
from sim import Simulator, row_count
from slow10 import RECENT, ok_fn, r9_times, r9_within, run_grid, run_select, symbol_of

OUT11 = OUT9.parent / "r11"
SHORT, LONG = "L60F60", "L180F60"
CHANGES = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
ATRS = (1.0, 1.5, 2.0)
CONFIRMS = (1, 2)
ATR_PCTS = (None, 0.9, 1.1, 1.3, 1.6, 2.0)
TRADES, COOLDOWN, POOL = 30, 60.0, 0  # 500 万池与超短提醒相同；冷却等于窗口
# 3 分钟窗口：第十轮选中的一组，本轮不调
LONG_PARAMS, LONG_ATR_PCT = Params(2.0, 1.8, 1, 30, 180.0, 0), 2.0
COUNT_NEW_MIN, COUNT_ALL_MAX = 5.0, 111.0
LEAD = 180.0  # 3 分钟窗口提醒之前多少秒内的 60 秒窗口提醒算「提前报了」


def candidates() -> list[tuple[Params, float | None]]:
    combos = itertools.product(CHANGES, ATRS, CONFIRMS, ATR_PCTS)
    return [(Params(a, b, c, TRADES, COOLDOWN, POOL), x) for a, b, c, x in combos]


def key(p: Params, x: float | None) -> str:
    return f"{SHORT} {p.a} {p.b} {p.c} pool{p.pool} atrpct{x}"


def chunks10(variant: str, months: list[str], limit: int = 2_500_000) -> list[list]:
    """同 r8.chunks，只是读 rows10/。"""
    out, cur, size = [], [], 0
    for path in sorted(ROWS10.glob("*.npz")):
        if ".tmp" in path.name or path.stem.rsplit("-", 1)[1] not in months:
            continue
        n = row_count(path, variant)
        if not n:
            continue
        if cur and size + n > limit:
            out.append(cur)
            cur, size = [], 0
        cur.append(path)
        size += n
    return out + ([cur] if cur else [])


def window_alerts(variant: str, p: Params, atr_pct: float | None, months: list[str], files_list: list[list]) -> Table:
    parts = []
    for files in files_list:
        rows = load_chunk(variant, months, files)
        parts.append(table9(rows, alerts(rows, p, ok_fn(atr_pct), sim=Simulator(rows)), variant))
    return Table.concat(parts)


def long_alerts(period: str) -> Table:
    """超短提醒 3 分钟窗口（双窗口口径 L180F60）在该期的提醒，缓存键与时间（带标签的明细评估时再算）。"""
    months = PERIODS[period]
    return window_alerts(LONG, LONG_PARAMS, LONG_ATR_PCT, months, chunks10(LONG, months))


def times_of(tab: Table) -> dict[str, np.ndarray]:
    sym, t = symbol_of(tab["stem"]), tab["t"].astype(float)
    order = np.lexsort((t, sym))
    sym, t = sym[order], t[order]
    cuts = np.flatnonzero(np.r_[True, sym[1:] != sym[:-1], True])
    return {sym[a]: t[a:b] for a, b in zip(cuts[:-1], cuts[1:], strict=True)}


def long_times(period: str) -> dict[str, np.ndarray]:
    path = OUT11 / f"u180_{period}.npz"
    if not path.exists():
        tab = long_alerts(period)
        OUT11.mkdir(parents=True, exist_ok=True)
        np.savez(path, stem=tab["stem"], t=tab["t"].astype(float))
    with np.load(path) as d:
        return times_of(Table({"stem": d["stem"], "t": d["t"]}))


def seen_fn(period: str):
    """同一合约前 30 分钟内第九轮或 3 分钟窗口报过。"""
    r9, u180 = r9_times(period), long_times(period)

    def seen(sym: np.ndarray, t: np.ndarray) -> np.ndarray:
        return r9_within(r9, sym, t, -RECENT, 0.0) | r9_within(u180, sym, t, -RECENT, 0.0)

    return seen


def grid() -> None:
    run_grid(SHORT, candidates(), key, chunks10(SHORT, SEL), seen_fn("sel"), OUT11 / "grid_sel.json")


def select() -> None:
    run_select(OUT11 / "grid_sel.json", OUT11 / "select.json", COUNT_NEW_MIN, COUNT_ALL_MAX)


def lead_of(long: Table, short: Table) -> tuple[np.ndarray, np.ndarray]:
    """每条 3 分钟窗口提醒之前 LEAD 秒内（含同一秒）有没有同合约同方向的 60 秒窗口提醒，及最早那条提前的秒数。"""
    def keys(tab):
        return np.char.add(symbol_of(tab["stem"]), np.where(tab["dir"] > 0, "+", "-"))

    times: dict[str, list[float]] = {}
    ks = keys(short)
    for k, t in sorted(zip(ks, short["t"].astype(float), strict=True), key=lambda x: (x[0], x[1])):
        times.setdefault(k, []).append(t)
    arr = {k: np.array(v) for k, v in times.items()}
    ok = np.zeros(len(long), bool)
    lead = np.full(len(long), np.nan)
    for i, (k, t) in enumerate(zip(keys(long), long["t"].astype(float), strict=True)):
        a = arr.get(k)
        if a is None:
            continue
        j = np.searchsorted(a, t - LEAD, side="left")
        if j < len(a) and a[j] <= t:
            ok[i], lead[i] = True, t - a[j]
    return ok, lead


def evaluate(period: str) -> None:
    months = PERIODS[period]
    n_days = days(months)
    sel = json.loads((OUT11 / "select.json").read_text(encoding="utf-8"))["selected"]
    if sel is None:
        raise SystemExit("选参没有候选满足条件，不加 60 秒窗口，不做样本外")
    v, a, b, c, pool, extra = sel["name"].split()
    p = Params(float(a), float(b), int(c), TRADES, COOLDOWN, int(pool.removeprefix("pool")))
    x = extra.removeprefix("atrpct")
    short = with_long(window_alerts(v, p, None if x == "None" else float(x), months, chunks10(v, months)))
    long = with_long(long_alerts(period))
    seen = seen_fn(period)
    is_new = ~seen(symbol_of(short["stem"]), short["t"].astype(float))
    new = short.take(is_new)
    # 补齐上限 180 → 60 秒对 3 分钟窗口的影响：与第十轮单窗口口径（rows8 的 L180F30 近似）比条数
    old_long = window_alerts("L180F30", LONG_PARAMS, LONG_ATR_PCT, months, chunks("L180F30", months))
    led, lead = lead_of(long, short)
    r8 = Table.concat([scheme_alerts([(R8_FAST[0], R8_FAST[1], "burst", None)], months),
                       scheme_alerts([(R8_SLOW[0], R8_SLOW[1], "burst", None)], months)])
    rnd = random9(months)
    rnd_atr = atr_percent_at(rnd["stem"].astype(str), rnd["t"].astype(float), rnd["e5"].astype(float))
    rnd_hot = rnd.take(rnd_atr >= ATR_HOT)
    res = {
        "period": period,
        "months": months,
        "selected": sel["name"],
        "short_all": summary(short, n_days),
        "short_new": summary(new, n_days) | {"share": round(float(is_new.mean()), 4) if len(short) else None},
        "long": summary(long, n_days) | {
            "led_by_short": round(float(led.mean()), 4) if len(long) else None,
            "lead_median": round(float(np.nanmedian(lead)), 1) if led.any() else None,
            "per_day_fill30": round(len(old_long) / n_days, 1),
        },
        "ultra_both": summary(Table.concat([short, long]), n_days),
        "r8": summary(r8, n_days),
        "random_hot": summary(rnd_hot, n_days),
        "diff_new_vs_r8": {"big5": boot_diff(new, r8, MAIN), "late3": boot_diff(new, r8, SECOND)},
        "monthly_new": {m: {"n": int((new["month"] == ALL_MONTHS.index(m)).sum()),
                            "big5": round(rate(new.take(new["month"] == ALL_MONTHS.index(m)), MAIN), 4)}
                        for m in months},
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    s, h = res["short_new"], res["random_hot"]
    res["criteria"] = {
        "1_big5_new_vs_r8_ci_low>0": res["diff_new_vs_r8"]["big5"][1] > 0,
        "2_late3_new_vs_r8_ci_low>0": res["diff_new_vs_r8"]["late3"][1] > 0,
        "3_above_random_hot": all(s.get(k, -1) > h[k] for k in ("big5", "late3")),
    }
    OUT11.mkdir(parents=True, exist_ok=True)
    (OUT11 / f"eval_{period}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "monthly_new"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "grid":
        grid()
    elif cmd == "select":
        select()
    else:
        evaluate(sys.argv[2] if len(sys.argv) > 2 else "r9oos")
