"""第八轮（PLAN.md 第八轮）：为更短的窗口补算逐秒行，并加上超短线用的标签。

行与特征沿用 engine.process（--extras 的成交暴增、前置 300 秒、离 6 小时极值都带上），另加：
- e5：提醒后 5 秒入场价（提醒时刻 + 5 秒的最新成交价，手动下单来不及在提醒那一刻成交）；
- rd：从 e5 起第 15/30/60/120/180/300 秒的顺提醒方向收益（%）；
- tu / td：从 e5 起第一次顺向达到 +X%、逆向达到 −X% 用的秒数（X = 0.3/0.5/1.0，300 秒内没到为 1e9），
  超短线「先到止盈还是先到止损」由这两列直接比较；
- mfe / mae：从 e5 起 60/180/300 秒内的最大顺向、最大逆向幅度（%，逆向为正数）。
随机基准点（engine 的 rand_t）同样算这些标签，列名前缀 rand_。

窗口：短窗口 L5、L10、L20、L30（补齐上限等于窗口），长窗口 L180 的补齐上限跟随短窗口（L180F5 等），
长窗口只留达到现行门槛（LONG_FLOOR）的行。
慢窗口 L30F5（PLAN.md「慢窗口验证」，检测器两个窗口时补齐上限取最短窗口 5 秒）只留达到 SLOW_FLOOR 的行，
加在之后才算的月份里，之前的文件没有这一列（row_count 为 0）。
输出 rows8/<合约>-<月>.npz。用法：engine8.py 进程数 [月份 ...]（默认选参 24 个月）
"""

from __future__ import annotations

import os
import shutil
import sys
import zlib
from multiprocessing import Pool

import numba as nb
import numpy as np
from common import DATA, FRESH_MONTHS, MONTHS, ROUND3_MONTHS, ROUND4_MONTHS, TRADES
from engine import all_jobs, load_trades, price_at, process

ROWS8 = DATA / "rows8"
SHORTS = (5, 10, 20, 30)
SLOW8 = {"L30F5": (30, 5)}
VARIANTS8 = {f"L{n}F{n}": (n, n) for n in SHORTS} | {f"L180F{n}": (180, n) for n in SHORTS} | SLOW8
SEL_MONTHS = ROUND4_MONTHS + ROUND3_MONTHS + FRESH_MONTHS + MONTHS
DELAY = 5.0
RET_MARKS = np.array([15, 30, 60, 120, 180, 300], np.float64)
TOUCH = np.array([0.3, 0.5, 1.0], np.float64)
EXCURSION = np.array([60, 180, 300], np.float64)
HORIZON = 300.0
NEVER = 1e9
# 长窗口按 engine 的宽松门槛（0.8%、1 ATR）几乎每秒都满足，24 个月要 400 GB 以上；
# 第八轮只比较长窗口关闭 / 现行（1.6%、1.8 ATR）/ 现行加条件，不放宽，所以下限就取现行门槛
LONG_FLOOR = (1.6, 1.8)
# 慢窗口只验证选中的 2.5%、1.5 ATR，留一点余量看相邻取值即可，不必存宽松门槛的全部行
SLOW_FLOOR = (2.0, 1.5)
MIN_FREE_GB = 20


@nb.njit(cache=True)
def _path_labels(t, p, start, entry, direction, touch, excursion, horizon):
    """逐个起点向后扫成交：先到各档的秒数与各时长内的最大顺向 / 逆向幅度。数据不够 horizon 的为 NaN。"""
    n = len(start)
    tu = np.full((n, len(touch)), np.nan, np.float32)
    td = np.full((n, len(touch)), np.nan, np.float32)
    mfe = np.full((n, len(excursion)), np.nan, np.float32)
    mae = np.full((n, len(excursion)), np.nan, np.float32)
    last_t = t[-1]
    for k in range(n):
        s0 = start[k]
        e = entry[k]
        if not (e > 0) or s0 + horizon > last_t:
            continue
        d = direction[k]
        up = np.full(len(touch), 1e9)
        dn = np.full(len(touch), 1e9)
        best = np.zeros(len(excursion))
        worst = np.zeros(len(excursion))
        i = np.searchsorted(t, s0, side="right")
        while i < len(t) and t[i] <= s0 + horizon:
            dt = t[i] - s0
            r = d * (p[i] / e - 1.0) * 100.0
            for x in range(len(touch)):
                if up[x] == 1e9 and r >= touch[x]:
                    up[x] = dt
                if dn[x] == 1e9 and -r >= touch[x]:
                    dn[x] = dt
            for w in range(len(excursion)):
                if dt <= excursion[w]:
                    if r > best[w]:
                        best[w] = r
                    if -r > worst[w]:
                        worst[w] = -r
            i += 1
        for x in range(len(touch)):
            tu[k, x] = up[x]
            td[k, x] = dn[x]
        for w in range(len(excursion)):
            mfe[k, w] = best[w]
            mae[k, w] = worst[w]
    return tu, td, mfe, mae


def labels(t: np.ndarray, p: np.ndarray, when: np.ndarray, direction: np.ndarray) -> dict[str, np.ndarray]:
    start = when + DELAY
    entry = price_at(t, p, start)
    marks = start[:, None] + RET_MARKS[None, :]
    future = price_at(t, p, marks.ravel()).reshape(marks.shape)
    rd = direction[:, None] * (future / entry[:, None] - 1) * 100.0
    rd[start + RET_MARKS[-1] > t[-1]] = np.nan
    tu, td, mfe, mae = _path_labels(t, p, start, entry, direction.astype(np.float64), TOUCH, EXCURSION, HORIZON)
    return {"e5": entry, "rd": rd.astype(np.float32), "tu": tu, "td": td, "mfe": mfe, "mae": mae}


def process8(job: tuple[str, str]) -> dict[str, np.ndarray]:
    out = process(job, variants=VARIANTS8, extras=True)
    if not out:
        return out
    t, p, _ = load_trades(*job)
    for name in VARIANTS8:
        floor = LONG_FLOOR if name.startswith("L180") else SLOW_FLOOR if name in SLOW8 else None
        if floor and f"{name}_t" in out:
            keep = (out[f"{name}_chg"] >= floor[0]) & (out[f"{name}_atrm"] >= floor[1])
            for key in [k for k in out if k.startswith(f"{name}_")]:
                out[key] = out[key][keep]
        if f"{name}_t" in out and len(out[f"{name}_t"]):
            for key, value in labels(t, p, out[f"{name}_t"], out[f"{name}_dir"]).items():
                out[f"{name}_{key}"] = value
    if "rand_t" in out:
        # engine 没存随机方向，这里另抽一组（按合约-月份固定种子），rand_ 的新标签都用它，不与 rand_ret 混用
        rng = np.random.default_rng(zlib.crc32(f"{job[0]}-{job[1]}-dir".encode()))
        rdir = rng.choice(np.array([-1, 1], np.int8), len(out["rand_t"]))
        out["rand_dir"] = rdir
        for key, value in labels(t, p, out["rand_t"], rdir).items():
            out[f"rand_{key}"] = value
    return out


def run(job: tuple[str, str]) -> tuple[str, str, int]:
    out_path = ROWS8 / f"{job[0]}-{job[1]}.npz"
    if out_path.exists():
        return job[0], job[1], -1
    # 输出和监控的提醒日志在同一个盘，写满会让实时监控写不了日志，宁可停下
    if shutil.disk_usage(ROWS8).free < MIN_FREE_GB * 2**30:
        raise RuntimeError(f"{ROWS8} 所在盘剩余不到 {MIN_FREE_GB} GB，停止")
    out = process8(job)
    # 先写临时文件再改名，中断时不留半个文件
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, out_path)
    return job[0], job[1], len(out.get("L10F10_sec", []))


if __name__ == "__main__":
    ROWS8.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    jobs = all_jobs(sys.argv[2:] or SEL_MONTHS)
    # 大合约一个月几千万笔成交，单进程要占几 GB：MIN_MB / MAX_MB 按压缩文件大小分批，大文件少开进程
    sizes = {j: (TRADES / f"{j[0]}-{j[1]}.csv.gz").stat().st_size / 2**20 for j in jobs}
    lo, hi = float(os.environ.get("MIN_MB", 0)), float(os.environ.get("MAX_MB", "inf"))
    jobs = [j for j in jobs if lo <= sizes[j] < hi]
    with Pool(workers) as pool:
        for n, (sym, month, rows) in enumerate(pool.imap_unordered(run, jobs), 1):
            print(n, "/", len(jobs), sym, month, rows, flush=True)
