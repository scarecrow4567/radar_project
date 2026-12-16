# -*- coding: utf-8 -*-
"""
check_project.py —— 一键自检，确认改动后核心逻辑仍正确。

检查项：
 1 仿真基线：总异常=10、漏检0、额外0；
 2 向量化阈值检测与逐行版结果一致（仿真/真实数据）；
 3 TI TLV 协议解析自检；
 4 DBSCAN 合成单元测试；
 5 杂波滤除计数自洽（真实数据，未下载则跳过）；
 6 聚类计数自洽；
 7 微多普勒合成人/车分类自检；
 8 性能实测（仅参考信息）。

用法：python check_project.py   （退出码 0=全过，1=有失败）
"""

import os
import sys
import glob
import time

import numpy as np
import pandas as pd

import radar_source
import process_data as P
import cluster_analysis as C

RESULTS = []


def check(name, ok, detail=""):
    """记录并打印单项检查结果。"""
    RESULTS.append(bool(ok))
    print("[{}] {}{}".format("PASS" if ok else "FAIL", name,
                             ("  " + detail) if detail else ""))


df, _ = radar_source.load_sim(os.path.join("data", "radar_data.csv"))
df = P.clean_df(df, verbose=False)
df = P.detect_threshold_anomalies_fast(df)
flags = P.detect_sigma_anomalies(df)
df = P.merge_sigma_results(df, flags)
total = int(df["is_abnormal"].sum())
missed = int(((df["is_anomaly"] == 1) & (df["is_abnormal"] == 0)).sum())
extra = int(((df["is_anomaly"] == 0) & (df["is_abnormal"] == 1)).sum())
check("仿真基线 10/10 漏检0 额外0", total == 10 and missed == 0 and extra == 0,
      "总={} 漏检={} 额外={}".format(total, missed, extra))

raw, _ = radar_source.load_sim(os.path.join("data", "radar_data.csv"))
raw = P.clean_df(raw, verbose=False)
slow = P.detect_threshold_anomalies(raw.copy())
fast = P.detect_threshold_anomalies_fast(raw.copy())
check("向量化==逐行（仿真）",
      slow["abnormal_type"].equals(fast["abnormal_type"])
      and slow["is_abnormal"].equals(fast["is_abnormal"]))

check("TI TLV 协议自检", radar_source.selftest_ti_parser())

xy = np.array([[0, 0], [0.1, 0], [0, 0.1],
               [5, 5], [5.1, 5],
               [20, 20]])
lab = C.dbscan_labels(xy, eps=0.6, min_samples=2)
check("DBSCAN 合成测试 [0 0 0 1 1 -1]", np.array_equal(lab, [0, 0, 0, 1, 1, -1]),
      "实际={}".format(lab.tolist()))

files = sorted(glob.glob(os.path.join(radar_source.REAL_DIR, "*.csv")))
if files:
    rdf, _ = radar_source.load_radiocd(files[0])
    rdf = P.clean_df(rdf, subset=radar_source.CORE_COLUMNS, verbose=False)
    s2 = P.detect_threshold_anomalies(rdf.copy())
    f2 = P.detect_threshold_anomalies_fast(rdf.copy())
    check("向量化==逐行（真实）",
          s2["abnormal_type"].equals(f2["abnormal_type"])
          and s2["is_abnormal"].equals(f2["is_abnormal"]))
    cdf, info = P.filter_clutter(rdf, verbose=False)
    check("杂波滤除计数自洽",
          info["total"] == info["near"] + info["static"]
          and len(cdf) == len(rdf) - info["total"],
          "剔除{}=近场{}+静态{}，剩余{}".format(info["total"], info["near"], info["static"], len(cdf)))
    cdf = C.add_cluster_labels(cdf, eps=1.0, min_samples=3, window=5)
    n_noise = int(cdf["is_noise"].sum())
    n_clu = int(cdf.loc[cdf["cluster_id"] >= 0, "cluster_id"].nunique())
    cs = C.cluster_stats(cdf)
    check("聚类计数自洽",
          int((cdf["cluster_id"] >= 0).sum()) + n_noise == len(cdf)
          and len(cs) == n_clu and bool((cs["point_count"] >= 3).all()),
          "{}点=进簇{}+孤立{}，{}簇".format(len(cdf), len(cdf) - n_noise, n_noise, n_clu))
else:
    print("[SKIP] 真实数据未下载：跳过 5/6 项（python fetch_real_data.py 获取）")

import micro_doppler as M
check("微多普勒人/车合成分类", M.selftest())

t0 = time.perf_counter()
for _ in range(5):
    P.detect_threshold_anomalies(raw.copy())
t_slow = (time.perf_counter() - t0) / 5
t0 = time.perf_counter()
for _ in range(5):
    P.detect_threshold_anomalies_fast(raw.copy())
t_fast = (time.perf_counter() - t0) / 5
print("[INFO] 性能（{}点×5次平均）：逐行 {:.1f} ms vs 向量化 {:.1f} ms，提速 {:.1f} 倍".format(
    len(raw), t_slow * 1000, t_fast * 1000, t_slow / max(t_fast, 1e-9)))

passed = sum(RESULTS)
print("\n自检汇总：{}/{} 项通过".format(passed, len(RESULTS)))
sys.exit(0 if passed == len(RESULTS) else 1)
