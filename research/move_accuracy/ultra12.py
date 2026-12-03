"""第十二轮（PLAN.md 第十二轮）：超短提醒只留 1 分钟窗口的严格验证，在留出的 18 个月上只运行一次。

只留 1 分钟：rows10 的 L60F60（单窗口时补齐上限就是 60 秒，与检测器一致），参数取第十一轮选中的一组、不再调。
对照只留 3 分钟：第十轮的一组，rows8 的 L180F30 近似行（第十轮对拍 100%）。
新增提醒 = 同一合约前 30 分钟内第九轮没报过的（只留一个窗口时用户收到的是瞬时异动 + 这一个窗口）。

用法：ultra12.py   输出 r12/eval_r12.json
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
from common import ALL_MONTHS, BIG_VALID_MONTHS, SLOW_VALID_MONTHS, SPIKE_OOS_MONTHS
from eval9 import ATR_HOT, MAIN, SECOND, boot_diff, rate, scheme_alerts, summary
from explore9 import R8_FAST, R8_SLOW, random9
from r8 import PERIODS, Params, Table, chunks, days
from r9 import OUT9, atr_percent_at, with_long
from slow10 import RECENT, r9_times, r9_within, symbol_of
from ultra11 import (
    COOLDOWN,
    LONG_ATR_PCT,
    LONG_PARAMS,
    OUT11,
    SHORT,
    TRADES,
    chunks10,
    long_alerts,
    times_of,
    window_alerts,
)

OUT12 = OUT9.parent / "r12"
PERIOD = "r12"
BLOCKS = {"2022-10~2023-03": BIG_VALID_MONTHS, "2023-04~09": SLOW_VALID_MONTHS, "2024-04~09": SPIKE_OOS_MONTHS}
THREE = "L180F30"
NEAR = 180.0  # 判据 5：3 分钟窗口提醒前后这么多秒内的同方向 1 分钟窗口提醒算同一段行情
COVER = 1800.0  # 判据 6：前后 30 分钟


def selected() -> tuple[Params, float | None]:
    name = json.loads((OUT11 / "select.json").read_text(encoding="utf-8"))["selected"]["name"]
    _, a, b, c, pool, extra = name.split()
    x = extra.removeprefix("atrpct")
    return Params(float(a), float(b), int(c), TRADES, COOLDOWN, int(pool.removeprefix("pool"))), (
        None if x == "None" else float(x))


def first_near(three: Table, one: Table) -> tuple[np.ndarray, np.ndarray]:
    """每条 3 分钟窗口提醒前后 NEAR 秒内最早的同合约同方向 1 分钟窗口提醒：有没有，比 3 分钟早几秒（负数为晚）。"""
    def keys(tab):
        return np.char.add(symbol_of(tab["stem"]), np.where(tab["dir"] > 0, "+", "-"))

    times = times_of(Table({"stem": keys(one), "t": one["t"]}))
    ok = np.zeros(len(three), bool)
    lead = np.full(len(three), np.nan)
    for i, (k, t) in enumerate(zip(keys(three), three["t"].astype(float), strict=True)):
        a = times.get(k)
        if a is None:
            continue
        j = np.searchsorted(a, t - NEAR, side="left")
        if j < len(a) and a[j] <= t + NEAR:
            ok[i], lead[i] = True, t - a[j]
    return ok, lead


def in_months(tab: Table, months: list[str]) -> Table:
    return tab.take(np.isin(tab["month"], [ALL_MONTHS.index(m) for m in months]))


def main() -> None:
    months = PERIODS[PERIOD]
    n_days = days(months)
    params, atr_pct = selected()
    one = with_long(window_alerts(SHORT, params, atr_pct, months, chunks10(SHORT, months)))
    three = with_long(window_alerts(THREE, LONG_PARAMS, LONG_ATR_PCT, months, chunks(THREE, months)))
    both_long = with_long(long_alerts(PERIOD))  # 两个窗口都留时的 3 分钟窗口（L180F60），只报告
    r9 = r9_times(PERIOD)

    def new_of(tab: Table) -> Table:
        return tab.take(~r9_within(r9, symbol_of(tab["stem"]), tab["t"].astype(float), -RECENT, 0.0))

    one_new, three_new = new_of(one), new_of(three)
    r8 = Table.concat([scheme_alerts([(R8_FAST[0], R8_FAST[1], "burst", None)], months),
                       scheme_alerts([(R8_SLOW[0], R8_SLOW[1], "burst", None)], months)])
    rnd = random9(months)
    rnd_atr = atr_percent_at(rnd["stem"].astype(str), rnd["t"].astype(float), rnd["e5"].astype(float))
    rnd_hot = rnd.take(rnd_atr >= ATR_HOT)

    near, lead = first_near(three, one)
    covered = r9_within(times_of(one), symbol_of(three_new["stem"]), three_new["t"].astype(float), -COVER, COVER)
    blocks = {}
    for name, ms in BLOCKS.items():
        a, b = in_months(one_new, ms), in_months(r8, ms)
        blocks[name] = {"n_new": len(a), "big5_new": round(rate(a, MAIN), 4), "big5_r8": round(rate(b, MAIN), 4)}

    res = {
        "period": PERIOD,
        "months": months,
        "one_params": [params.a, params.b, params.c, params.trades, params.cooldown, params.pool, atr_pct],
        "one_all": summary(one, n_days),
        "one_new": summary(one_new, n_days),
        "three_all": summary(three, n_days),
        "three_new": summary(three_new, n_days),
        "both_windows": summary(Table.concat([one, both_long]), n_days),
        "both_windows_new": summary(new_of(Table.concat([one, both_long])), n_days),
        "r8": summary(r8, n_days),
        "random_hot": summary(rnd_hot, n_days),
        "diff_one_new_vs_r8": {"big5": boot_diff(one_new, r8, MAIN), "late3": boot_diff(one_new, r8, SECOND)},
        "diff_one_vs_three": {"big5_all": boot_diff(one, three, MAIN), "big5_new": boot_diff(one_new, three_new, MAIN),
                              "late3_all": boot_diff(one, three, SECOND)},
        "three_near_one": round(float(near.mean()), 4) if len(three) else None,
        "one_first_share": round(float((lead[near] >= 0).mean()), 4) if near.any() else None,
        "lead_median": round(float(np.median(lead[near])), 1) if near.any() else None,
        "three_new_covered": round(float(covered.mean()), 4) if len(three_new) else None,
        "blocks": blocks,
        "monthly_one_new": {m: {"n": len(sub), "big5": round(rate(sub, MAIN), 4)}
                            for m in months for sub in [in_months(one_new, [m])]},
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    s, h = res["one_new"], res["random_hot"]
    d, c = res["diff_one_new_vs_r8"], res["diff_one_vs_three"]
    res["criteria"] = {
        "1_big5_new_vs_r8_ci_low>0": d["big5"][1] > 0,
        "2_late3_new_vs_r8_ci_low>0": d["late3"][1] > 0,
        "3_above_random_hot": all(s.get(k, -1) > h[k] for k in ("big5", "late3")),
        "4_not_worse_than_three": c["big5_all"][1] > -0.02 and c["big5_new"][1] > -0.05,
        "5_earlier": res["one_first_share"] is not None and res["one_first_share"] >= 0.6 and res["lead_median"] > 0,
        "6_covers_three_new": res["three_new_covered"] is not None and res["three_new_covered"] >= 0.8,
        "7_every_block_above_r8": all(b["big5_new"] > b["big5_r8"] for b in blocks.values()),
    }
    OUT12.mkdir(parents=True, exist_ok=True)
    (OUT12 / "eval_r12.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "monthly_one_new"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
