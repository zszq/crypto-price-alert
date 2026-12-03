"""第十一轮（PLAN.md 第十一轮）：为超短提醒的 60 秒短窗口与双窗口时的 3 分钟长窗口补算逐秒行。

检测器两个窗口时补齐上限取最短窗口，所以两个变体都按 60 秒补齐：L60F60、L180F60。
行与特征沿用 engine.process（--extras 的成交暴增等一并带上），标签沿用 engine8.labels（e5、rd、tu / td、mfe / mae）。
各变体只存达到下限（FLOORS）的行：下限不高于候选族的最小取值，没进表的秒在任何候选下都不满足，确认判断不受影响。
随机基准不另算（高波动随机基准取 rows8 的）。
输出 rows10/<合约>-<月>.npz。用法：engine10.py 进程数 [月份 ...]（默认选参 24 个月）；
MIN_MB / MAX_MB 按压缩成交大小分批。
"""

from __future__ import annotations

import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np
from common import DATA, TRADES
from engine import all_jobs, load_trades, process
from engine8 import MIN_FREE_GB, SEL_MONTHS, labels

ROWS10 = DATA / "rows10"
VARIANTS10 = {"L60F60": (60, 60), "L180F60": (180, 60)}
# （涨跌幅 %, ATR 倍数, 笔数）下限：60 秒取候选族最小值；3 分钟只用第十轮选中的一组，取它的门槛
FLOORS = {"L60F60": (1.5, 1.0, 15), "L180F60": (2.0, 1.8, 30)}


def process10(job: tuple[str, str]) -> dict[str, np.ndarray]:
    out = process(job, variants=VARIANTS10, extras=True)
    if not out:
        return out
    out = {k: v for k, v in out.items() if not k.startswith("rand_")}
    t, p, _ = load_trades(*job)
    for name, (chg, atrm, trades) in FLOORS.items():
        if f"{name}_t" not in out:
            continue
        keep = (out[f"{name}_chg"] >= chg) & (out[f"{name}_atrm"] >= atrm) & (out[f"{name}_trades"] >= trades)
        for key in [k for k in out if k.startswith(f"{name}_")]:
            out[key] = out[key][keep]
        if len(out[f"{name}_t"]):
            for key, value in labels(t, p, out[f"{name}_t"], out[f"{name}_dir"]).items():
                out[f"{name}_{key}"] = value
    return out


def run(job: tuple[str, str]) -> tuple[str, str, int]:
    out_path = ROWS10 / f"{job[0]}-{job[1]}.npz"
    if out_path.exists():
        return job[0], job[1], -1
    # 与实时监控的提醒日志在同一个盘，写满会让监控写不了日志，宁可停下
    if shutil.disk_usage(ROWS10).free < MIN_FREE_GB * 2**30:
        raise RuntimeError(f"{ROWS10} 所在盘剩余不到 {MIN_FREE_GB} GB，停止")
    out = process10(job)
    # 先写临时文件再改名，中断时不留半个文件
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, out_path)
    return job[0], job[1], len(out.get("L60F60_sec", []))


if __name__ == "__main__":
    ROWS10.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    jobs = all_jobs(sys.argv[2:] or SEL_MONTHS)
    # 大合约一个月几千万笔成交，单进程要占几 GB：按压缩文件大小分批，大文件少开进程
    sizes = {j: (TRADES / f"{j[0]}-{j[1]}.csv.gz").stat().st_size / 2**20 for j in jobs}
    lo, hi = float(os.environ.get("MIN_MB", 0)), float(os.environ.get("MAX_MB", "inf"))
    jobs = [j for j in jobs if lo <= sizes[j] < hi]
    if os.environ.get("ASC"):
        # 另开一组进程从小文件往上算，与默认从大到小的一组从两头往中间推；撞上同一个文件也只是白算一次（写入是原子改名）
        jobs.reverse()
    with Pool(workers) as pool:
        for n, (sym, month, rows) in enumerate(pool.imap_unordered(run, jobs), 1):
            print(n, "/", len(jobs), sym, month, rows, flush=True)
