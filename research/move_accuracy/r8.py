"""第八轮（PLAN.md 第八轮）的公共部分：分块加载 rows8、模拟提醒、标签指标与「比现行早多少秒」。"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from common import (
    ALL_MONTHS,
    BIG_VALID_MONTHS,
    DATA,
    FRESH_MONTHS,
    MONTHS,
    ROUND3_MONTHS,
    ROUND4_MONTHS,
    ROUND8_OOS_MONTHS,
    ROUND9_OOS_MONTHS,
    SLOW_VALID_MONTHS,
    SPIKE_OOS_MONTHS,
)
from engine8 import ROWS8, SHORTS
from sim import COLUMNS, EXTRA_COLUMNS, Params, Simulator, load, row_count, scan

SEL = ROUND4_MONTHS + ROUND3_MONTHS + FRESH_MONTHS + MONTHS
YEARS = (ROUND4_MONTHS + ROUND3_MONTHS, FRESH_MONTHS + MONTHS)
# sup：用户要求的补充检验（PLAN.md 第八轮「补充检验」），第四轮看过、本轮选参没用过；valid：慢窗口验证（「慢窗口验证」）
PERIODS = {"sel": SEL, "oos": ROUND8_OOS_MONTHS, "sup": SPIKE_OOS_MONTHS, "valid": SLOW_VALID_MONTHS,
           "big": BIG_VALID_MONTHS, "r9oos": ROUND9_OOS_MONTHS,
           # 第十二轮的留出期：这 18 个月没算过 60 秒窗口与长时标签
           "r12": BIG_VALID_MONTHS + SLOW_VALID_MONTHS + SPIKE_OOS_MONTHS}
LABELS = ("e5", "rd", "tu", "td", "mfe", "mae")
KEEP = COLUMNS + EXTRA_COLUMNS + LABELS
POOL = 1  # 800 万
CURRENT_SHORT = ("L30F30", Params(1.3, 1.5, 2, 15, 30.0, POOL))
CURRENT_LONG = ("L180F30", Params(1.6, 1.8, 3, 30, 180.0, POOL))
TOUCH_IDX = {0.3: 0, 0.5: 1, 1.0: 2}
RD_IDX = {15: 0, 30: 1, 60: 2, 120: 3, 180: 4, 300: 5}
FEE = 0.1
LEAD_RANGE = 120
OUT = DATA / "r8"


def short_name(n: int) -> str:
    return f"L{n}F{n}"


def long_name(n: int) -> str:
    return f"L180F{n}"


def chunks(variant: str, months: list[str], limit: int = 2_500_000) -> list[list]:
    """按行数把文件分块，单块加载不超过 limit 行（长窗口行多，整段一起加载内存不够）。"""
    out, cur, size = [], [], 0
    for path in sorted(ROWS8.glob("*.npz")):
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


def load_chunk(variant: str, months: list[str], files: list):
    return load(variant, months, KEEP, files)


def alerts(rows, p: Params, ok_fn=None, sim: Simulator | None = None) -> np.ndarray:
    """按检测器口径算提醒行下标；ok_fn(rows, idx) 返回新条件是否满足（只拦这一秒、不清零确认）。"""
    sim = sim or Simulator(rows)
    idx = sim.eligible(p)
    ok = (rows["pool"][idx] >> p.pool) & 1 == 1
    if ok_fn is not None:
        ok &= ok_fn(rows, idx)
    r = rows
    hit = scan(r.group[idx], r["sec"][idx], r["t"][idx], r["real"][idx], r["lchg"][idx], r["latrm"][idx], ok, p.a, p.b,
               p.c, p.cooldown)
    return idx[hit]


@dataclass
class Table:
    """提醒明细：每行一条提醒的键与标签。"""

    cols: dict[str, np.ndarray]

    def __getitem__(self, k):
        return self.cols[k]

    def __len__(self):
        return len(self.cols["t"])

    @staticmethod
    def concat(parts: list[Table]) -> Table:
        parts = [p for p in parts if len(p)]
        if not parts:
            return Table({})
        return Table({k: np.concatenate([p[k] for p in parts]) for k in parts[0].cols})

    def take(self, mask) -> Table:
        return Table({k: v[mask] for k, v in self.cols.items()})


FEATURES = ("chg", "atrm", "trades", "imb", "vr", "retr", "pre", "brk", "eff", "atrpct", "burst", "pre300", "ext6h")


def table(rows, idx: np.ndarray, window: str) -> Table:
    stems = np.array(rows.symbols)[rows.group[idx]]
    cols = {
        "stem": stems,
        "month": rows.month[idx],
        "t": rows["t"][idx],
        "dir": rows["dir"][idx],
        "window": np.full(len(idx), window),
        "tu": rows["tu"][idx],
        "td": rows["td"][idx],
        "rd": rows["rd"][idx],
        "mfe": rows["mfe"][idx],
        "mae": rows["mae"][idx],
        "ret": rows["ret"][idx],
    }
    for f in FEATURES:
        cols[f] = rows[f][idx]
    return Table(cols)


def touch_score(tu: np.ndarray, td: np.ndarray, x: float = 0.5, horizon: float = 180) -> np.ndarray:
    """+1 先到止盈、−1 先到止损、0 都没到；NaN（数据不足）原样返回。"""
    k = TOUCH_IDX[x]
    u, d = tu[:, k], td[:, k]
    s = np.where((u <= horizon) & (u < d), 1.0, np.where((d <= horizon) & (d < u), -1.0, 0.0))
    return np.where(np.isfinite(u) & np.isfinite(d), s, np.nan)


def bracket_pnl(tab: Table, x: float = 0.5, horizon: int = 180) -> np.ndarray:
    s = touch_score(tab["tu"], tab["td"], x, horizon)
    # 都没碰到就在到时按市价平：用到时的收益（逐笔价格略有出入，影响很小）
    timeout = tab["rd"][:, RD_IDX[horizon]]
    return np.where(s == 1, x, np.where(s == -1, -x, timeout)) - FEE


EXC_IDX = {60: 0, 180: 1, 300: 2}


def first_go(tab: Table, x: float = 1.0, horizon: float = 180) -> np.ndarray:
    """顺向先到 +x%（且在 horizon 秒内）为 1：用户要的是提醒后还有一段能跟的动能，只算涨跌幅不够。"""
    s = touch_score(tab["tu"], tab["td"], x, horizon)
    return np.where(np.isfinite(s), (s == 1).astype(float), np.nan)


def dead(tab: Table, x: float = 0.5, sec: int = 180) -> np.ndarray:
    """两个方向都没走到 x%：报完就不动、没法操作的提醒。"""
    k = EXC_IDX[sec]
    f, a = tab["mfe"][:, k], tab["mae"][:, k]
    return np.where(np.isfinite(f) & np.isfinite(a), ((f < x) & (a < x)).astype(float), np.nan)


def big(tab: Table, x: float = 1.0, sec: int = 180) -> np.ndarray:
    """任一方向走到 x%：顺势与动能衰竭后的反向操作都需要价格真的动起来。"""
    k = EXC_IDX[sec]
    f, a = tab["mfe"][:, k], tab["mae"][:, k]
    return np.where(np.isfinite(f) & np.isfinite(a), ((f >= x) | (a >= x)).astype(float), np.nan)


def nanmedian(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def side(tab: Table, sec: int = 60) -> np.ndarray:
    r = tab["rd"][:, RD_IDX[sec]]
    return np.where(np.isfinite(r), (r > 0).astype(float), np.nan)


def hold(tab: Table, n: int) -> np.ndarray:
    ret = tab["ret"][:, :n]
    ok = np.isfinite(ret).all(axis=1)
    return np.where(ok, (np.nan_to_num(ret, nan=-1) > 0).all(axis=1).astype(float), np.nan)


def nanmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def current_path(period: str):
    return OUT / f"current_{period}.npz"


def save_current(period: str) -> None:
    """现行参数两个窗口的提醒（领先秒数的参照）。"""
    months = PERIODS[period]
    parts = []
    for name, p in (CURRENT_SHORT, CURRENT_LONG):
        for files in chunks(name, months):
            rows = load_chunk(name, months, files)
            parts.append(table(rows, alerts(rows, p), name))
    tab = Table.concat(parts)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(current_path(period), **tab.cols)


def load_current(period: str) -> Table:
    with np.load(current_path(period), allow_pickle=False) as d:
        return Table({k: d[k] for k in d.files})


class LeadIndex:
    """同合约（合约-月份）同方向的现行提醒时间，查候选提醒领先多少秒。"""

    def __init__(self, cur: Table) -> None:
        self.times: dict[tuple[str, int], np.ndarray] = {}
        keys = np.char.add(cur["stem"].astype(str), np.where(cur["dir"] > 0, "+", "-"))
        order = np.lexsort((cur["t"], keys))
        keys, t = keys[order], cur["t"][order]
        cuts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1], True])
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            self.times[keys[a]] = t[a:b]

    def lead(self, tab: Table) -> np.ndarray:
        """领先秒数（现行最早一条 − 候选），±120 秒内没有现行提醒为 NaN。"""
        out = np.full(len(tab), np.nan)
        keys = np.char.add(tab["stem"].astype(str), np.where(tab["dir"] > 0, "+", "-"))
        for i, (k, t) in enumerate(zip(keys, tab["t"], strict=True)):
            times = self.times.get(k)
            if times is None:
                continue
            j = np.searchsorted(times, t - LEAD_RANGE)
            if j < len(times) and times[j] <= t + LEAD_RANGE:
                out[i] = times[j] - t
        return out


def days(months: list[str]) -> float:
    from sim import month_days

    return sum(month_days(m) for m in months)


def month_mask(tab: Table, months: list[str]) -> np.ndarray:
    return np.isin(tab["month"], [ALL_MONTHS.index(m) for m in months])


def dump(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


__all__ = ["SHORTS"]
