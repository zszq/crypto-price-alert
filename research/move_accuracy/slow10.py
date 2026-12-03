"""第十轮（PLAN.md 第十轮）：在第九轮之外补一个 180 秒窗口，只看它比第九轮多报的那些提醒（新增提醒）。

180 秒窗口做成单独实例与日常监控同时运行，用户收到的是两边提醒的并集；第九轮已经报过的行情再报一次没有增益，
所以选参与判据都按「同一合约前 30 分钟内第九轮没报过」的新增提醒算。

用法：
  slow10.py grid          选参期网格，输出 r10/grid_sel.json
  slow10.py select        选参与 PBO，输出 r10/select.json
  slow10.py eval [期]     样本外（默认 r9oos，只运行一次）或补充月份，输出 r10/eval_<期>.json
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from datetime import UTC, datetime

import numpy as np
from common import ALL_MONTHS
from eval9 import ATR_HOT, MAIN, SECOND, boot_diff, parse_part, rate, scheme_alerts, summary
from explore9 import R8_FAST, R8_SLOW, random9, table9
from r8 import PERIODS, SEL, YEARS, Params, Table, alerts, chunks, days, load_chunk
from r9 import OUT9, atr_percent_at, long_labels, with_long
from sim import Simulator

OUT10 = OUT9.parent / "r10"
VARIANT = "L180F30"
CHANGES = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
ATRS = (1.8, 2.5)
CONFIRMS = (1, 2, 3)
ATR_PCTS = (None, 0.9, 1.1, 1.3, 1.6, 2.0)
TRADES, COOLDOWN, POOL = 30, 180.0, 0  # 500 万池，与第九轮相同
RECENT = 1800.0  # 前 30 分钟内第九轮报过就不算新增
FOLLOW = 300.0  # 新增提醒之后 5 分钟内第九轮也报了（只报告）
COUNT_NEW_MIN = 10.0
COUNT_ALL_MAX = 111.0  # 第九轮选中一组选参期每天条数
TIE = 0.005
METRICS = {"big5": ("amp30", 5.0), "late3": ("late30", 3.0)}


def candidates() -> list[tuple[Params, float | None]]:
    combos = itertools.product(CHANGES, ATRS, CONFIRMS, ATR_PCTS)
    return [(Params(a, b, c, TRADES, COOLDOWN, POOL), x) for a, b, c, x in combos]


def key(p: Params, x: float | None) -> str:
    return f"{VARIANT} {p.a} {p.b} {p.c} pool{p.pool} atrpct{x}"


def ok_fn(x: float | None):
    return None if x is None else (lambda rr, idx, x=x: rr["atrpct"][idx] >= x)


def symbol_of(stems: np.ndarray) -> np.ndarray:
    return np.array([s.rsplit("-", 1)[0] for s in stems.astype(str)])


def r9_times(period: str) -> dict[str, np.ndarray]:
    """第九轮选中一组在该期的提醒时间（按合约，跨月份合在一起），缓存成 npz。"""
    path = OUT10 / f"r9_{period}.npz"
    if not path.exists():
        months = PERIODS[period]
        name = json.loads((OUT9 / "select9.json").read_text(encoding="utf-8"))["selected"]["name"]
        stems, ts = [], []
        for v, p, tag, val in (parse_part(x.strip()) for x in name.split("+")):
            fn = None if val is None else (lambda rr, idx, tag=tag, val=val: rr[tag][idx] >= val)
            for files in chunks(v, months):
                rows = load_chunk(v, months, files)
                idx = alerts(rows, p, fn, sim=Simulator(rows))
                stems.append(np.array(rows.symbols)[rows.group[idx]])
                ts.append(rows["t"][idx].astype(float))
        OUT10.mkdir(parents=True, exist_ok=True)
        np.savez(path, stem=np.concatenate(stems), t=np.concatenate(ts))
    with np.load(path) as d:
        sym, t = symbol_of(d["stem"]), d["t"]
    order = np.lexsort((t, sym))
    sym, t = sym[order], t[order]
    cuts = np.flatnonzero(np.r_[True, sym[1:] != sym[:-1], True])
    return {sym[a]: t[a:b] for a, b in zip(cuts[:-1], cuts[1:], strict=True)}


def r9_within(times: dict[str, np.ndarray], sym: np.ndarray, t: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """同一合约在 [t + lo, t + hi] 内有没有第九轮提醒。"""
    out = np.zeros(len(t), bool)
    for i, (s, x) in enumerate(zip(sym, t, strict=True)):
        arr = times.get(s)
        if arr is None:
            continue
        j = np.searchsorted(arr, x + lo, side="left")
        out[i] = j < len(arr) and arr[j] <= x + hi
    return out


def grid() -> None:
    times = r9_times("sel")
    run_grid(VARIANT, candidates(), key, chunks(VARIANT, PERIODS["sel"]),
             lambda sym, t: r9_within(times, sym, t, -RECENT, 0.0), OUT10 / "grid_sel.json")


def run_grid(variant: str, cands: list[tuple[Params, float | None]], keyf, files_list: list[list],
             seen, out_path) -> None:
    """选参期网格：每组候选按检测器口径算提醒，按月汇总全部提醒与新增提醒（seen(合约, 时间) 为假的）的长时指标。

    第十一轮的 60 秒窗口复用这里，只是行的目录、候选与「之前报过」的口径不同。"""
    months = PERIODS["sel"]
    mpos = {ALL_MONTHS.index(m): j for j, m in enumerate(months)}
    fields = ["n", "new"] + [f"{m}{s}{w}" for m in METRICS for s in ("", "_n") for w in ("", "_new")]
    agg = {keyf(p, x): {f: [0.0] * len(months) for f in fields} for p, x in cands}
    t0 = time.time()
    for ci, files in enumerate(files_list):
        rows = load_chunk(variant, months, files)
        sim = Simulator(rows)
        picked = {keyf(p, x): alerts(rows, p, ok_fn(x), sim=sim) for p, x in cands}
        # 长时标签只为被任一候选报出的行算一次
        union = np.unique(np.concatenate(list(picked.values()))) if picked else np.empty(0, np.int64)
        lab = {f: np.full(len(rows), np.nan, np.float32) for f in ("amp30", "late30")}
        new = np.zeros(len(rows), bool)
        if len(union):
            stems = np.array(rows.symbols)[rows.group[union]]
            got = long_labels(stems, rows["t"][union].astype(float), rows["dir"][union].astype(float),
                              rows["e5"][union], rows["rd"][union], rows["mfe"][union], rows["mae"][union])
            for f in lab:
                lab[f][union] = got[f]
            new[union] = ~seen(symbol_of(stems), rows["t"][union].astype(float))
        hits = {m: np.isfinite(lab[f]) & (lab[f] >= th) for m, (f, th) in METRICS.items()}
        valid = {m: np.isfinite(lab[f]) for m, (f, _) in METRICS.items()}
        for k, idx in picked.items():
            mon = np.array([mpos[m] for m in rows.month[idx]], np.int64)
            a = agg[k]

            def add(field: str, weights=None, mon=mon, a=a) -> None:
                s = np.bincount(mon, weights=weights, minlength=len(months))
                a[field] = [u + float(v) for u, v in zip(a[field], s, strict=True)]

            add("n")
            add("new", new[idx].astype(float))
            for m in METRICS:
                add(m, hits[m][idx].astype(float))
                add(f"{m}_n", valid[m][idx].astype(float))
                add(f"{m}_new", (hits[m][idx] & new[idx]).astype(float))
                add(f"{m}_n_new", (valid[m][idx] & new[idx]).astype(float))
        print("chunk", ci, len(rows), round(time.time() - t0), flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"months": months, "agg": agg}), encoding="utf-8")


def select() -> None:
    run_select(OUT10 / "grid_sel.json", OUT10 / "select.json", COUNT_NEW_MIN, COUNT_ALL_MAX)


def run_select(grid_path, out_path, count_new_min: float, count_all_max: float) -> dict:
    """写定的选参规则（条数约束、两年都优于第八轮、取新增 big5 最高）与 PBO；第十一轮只换条数下限。"""
    d = json.loads(grid_path.read_text(encoding="utf-8"))
    assert d["months"] == SEL
    names = list(d["agg"])
    cols = {f: np.array([d["agg"][k][f] for k in names], float) for f in d["agg"][names[0]]}
    n_days = days(SEL)
    per_day = cols["n"].sum(1) / n_days
    new_per_day = cols["new"].sum(1) / n_days

    def rate_of(metric: str, months: list[str] | None = None, suffix: str = "_new") -> np.ndarray:
        k = np.array([SEL.index(m) for m in months]) if months else slice(None)
        num = cols[f"{metric}{suffix}"][:, k].sum(1)
        den = cols[f"{metric}_n{suffix}"][:, k].sum(1)
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)

    refs = json.loads((OUT9 / "refs.json").read_text(encoding="utf-8"))
    r8_year = {"big5": [refs["r8"]["years"][y]["amp30>=5"] for y in range(2)],
               "late3": [refs["r8"]["years"][y]["late30>=3"] for y in range(2)]}
    counted = (new_per_day >= count_new_min) & (per_day <= count_all_max)
    beats = counted.copy()
    for y in range(2):
        for m in METRICS:
            beats &= rate_of(m, YEARS[y]) > r8_year[m][y]
    eligible = np.flatnonzero(beats)
    big_all, late_all = rate_of("big5"), rate_of("late3")
    selected = None
    if len(eligible):
        best = np.nanmax(big_all[eligible])
        tied = eligible[big_all[eligible] >= best - TIE]
        selected = int(sorted(tied, key=lambda k: (-late_all[k], -new_per_day[k]))[0])

    blocks = [SEL[i : i + 2] for i in range(0, len(SEL), 2)]
    idx = np.flatnonzero(counted)
    pbo = None
    if len(idx) > 1:
        perf = np.column_stack([rate_of("big5", b)[idx] for b in blocks])
        logits = []
        for ins in itertools.combinations(range(len(blocks)), len(blocks) // 2):
            outs = [k for k in range(len(blocks)) if k not in ins]
            best = int(np.nanargmax(np.nanmean(perf[:, list(ins)], axis=1)))
            oos = np.nanmean(perf[:, outs], axis=1)
            rank = (oos < oos[best]).sum() + 0.5 * ((oos == oos[best]).sum() - 1)
            w = (rank + 0.5) / len(idx)
            logits.append(math.log(w / (1 - w)))
        pbo = float(np.mean(np.array(logits) <= 0))

    def row(k: int) -> dict:
        return {
            "name": names[k],
            "per_day": round(float(per_day[k]), 1),
            "new_per_day": round(float(new_per_day[k]), 1),
            "big5_new": round(float(big_all[k]), 4),
            "late3_new": round(float(late_all[k]), 4),
            "big5_new_y": [round(float(rate_of("big5", y)[k]), 4) for y in YEARS],
            "late3_new_y": [round(float(rate_of("late3", y)[k]), 4) for y in YEARS],
            "big5_all": round(float(rate_of("big5", suffix="")[k]), 4),
            "late3_all": round(float(rate_of("late3", suffix="")[k]), 4),
        }

    top = eligible[np.argsort(-big_all[eligible])][:20] if len(eligible) else []
    # 描述性：条数分档后各档新增 big5 最高的一组（不论是否优于第八轮），看取舍
    frontier = []
    for lo, hi in ((5, 10), (10, 20), (20, 40), (40, 80), (80, 200)):
        k = np.flatnonzero((new_per_day >= lo) & (new_per_day < hi) & (per_day <= count_all_max))
        if len(k):
            frontier.append({"range": [lo, hi], "count": int(len(k))} | row(int(k[np.nanargmax(big_all[k])])))
    res = {"r8_years": r8_year, "candidates": len(names), "counted": int(counted.sum()), "eligible": int(len(eligible)),
           "selected": row(selected) if selected is not None else None, "pbo": pbo,
           "top": [row(int(k)) for k in top], "frontier": frontier}
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def evaluate(period: str) -> None:
    months = PERIODS[period]
    n_days = days(months)
    sel = json.loads((OUT10 / "select.json").read_text(encoding="utf-8"))["selected"]
    if sel is None:
        raise SystemExit("选参没有候选满足条件，不做样本外")
    v, a, b, c, pool, extra = sel["name"].split()
    p = Params(float(a), float(b), int(c), TRADES, COOLDOWN, int(pool.removeprefix("pool")))
    x = extra.removeprefix("atrpct")
    fn = ok_fn(None if x == "None" else float(x))
    parts = []
    for files in chunks(v, months):
        rows = load_chunk(v, months, files)
        parts.append(table9(rows, alerts(rows, p, fn, sim=Simulator(rows)), v))
    slow = with_long(Table.concat(parts))
    times = r9_times(period)
    sym, t = symbol_of(slow["stem"]), slow["t"].astype(float)
    is_new = ~r9_within(times, sym, t, -RECENT, 0.0)
    new = slow.take(is_new)
    followed = r9_within(times, sym[is_new], t[is_new], 1e-9, FOLLOW)
    r8 = Table.concat([scheme_alerts([(R8_FAST[0], R8_FAST[1], "burst", None)], months),
                       scheme_alerts([(R8_SLOW[0], R8_SLOW[1], "burst", None)], months)])
    rnd = random9(months)
    rnd_atr = atr_percent_at(rnd["stem"].astype(str), rnd["t"].astype(float), rnd["e5"].astype(float))
    rnd_hot = rnd.take(rnd_atr >= ATR_HOT)
    res = {
        "period": period,
        "months": months,
        "selected": sel["name"],
        "slow_all": summary(slow, n_days),
        "slow_new": summary(new, n_days) | {"share": round(float(is_new.mean()), 4) if len(slow) else None,
                                             "r9_within_5min": round(float(followed.mean()), 4) if len(new) else None},
        "r8": summary(r8, n_days),
        "random_hot": summary(rnd_hot, n_days),
        "diff_new_vs_r8": {"big5": boot_diff(new, r8, MAIN), "late3": boot_diff(new, r8, SECOND)},
        "monthly_new": {m: {"n": int((new["month"] == ALL_MONTHS.index(m)).sum()),
                            "big5": round(rate(new.take(new["month"] == ALL_MONTHS.index(m)), MAIN), 4)}
                        for m in months},
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    s, h = res["slow_new"], res["random_hot"]
    res["criteria"] = {
        "1_big5_new_vs_r8_ci_low>0": res["diff_new_vs_r8"]["big5"][1] > 0,
        "2_late3_new_vs_r8_ci_low>0": res["diff_new_vs_r8"]["late3"][1] > 0,
        "3_above_random_hot": all(s[k] > h[k] for k in ("big5", "late3")),
    }
    (OUT10 / f"eval_{period}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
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
