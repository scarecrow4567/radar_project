import contextlib
import io
import os
import tempfile

import numpy as np
import pandas as pd

import radar_source
import process_data as P
from tests._util import check, info


def _sim():
    df, _ = radar_source.load_sim(os.path.join("data", "radar_data.csv"))
    return P.clean_df(df, verbose=False)


def _real():
    files = sorted(os.listdir(radar_source.REAL_DIR))
    df, _ = radar_source.load_radiocd(os.path.join(radar_source.REAL_DIR, files[0]))
    return P.clean_df(df, subset=radar_source.CORE_COLUMNS, verbose=False)


def _small(n=6):
    return pd.DataFrame({
        "frame_id": [1, 1, 2, 2, 3, 3][:n],
        "timestamp": [0.0, 0.0, 0.05, 0.05, 0.10, 0.10][:n],
        "range": [10.0, 200.0, 10.5, 11.0, 10.2, 10.3][:n],
        "doppler": [5.0, 5.0, -60.0, 6.0, 5.5, 5.2][:n],
        "azimuth": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0][:n],
        "snr": [20.0, 20.0, 20.0, 20.0, 20.0, 20.0][:n],
        "is_anomaly": [0, 1, 1, 0, 0, 0][:n],
    })


def _raises(exc_type, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except exc_type as exc:
        return str(exc)
    except Exception as exc:
        return "WRONG_EXC:{}:{}".format(type(exc).__name__, exc)
    return "NO_EXC"


def _capture(fn, *args, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args, **kw)
    return buf.getvalue()


def run():
    sim = _sim()
    result = P.detect_all(sim.copy())
    df = result["df"]
    missed = int(((df["is_anomaly"] == 1) & (df["is_abnormal"] == 0)).sum())
    extra = int(((df["is_anomaly"] == 0) & (df["is_abnormal"] == 1)).sum())
    check("仿真基线：10 个异常、漏检 0、额外 0",
          result["total_abnormal"] == 10 and missed == 0 and extra == 0
          and result["threshold_count"] == 10,
          "总={} 阈值={} 统计={} 漏检={} 额外={}".format(
              result["total_abnormal"], result["threshold_count"], result["sigma_count"], missed, extra))

    empty = sim.iloc[0:0].copy()
    cleaned = P.clean_df(empty, verbose=False)
    gs = P.global_stats(cleaned)
    fs = P.frame_stats(cleaned)
    res = P.detect_all(cleaned.copy())
    text = _capture(P.print_anomaly_report, res["df"], 0, 0, "global")
    check("空数据：清洗/统计/检测/报表均不报错",
          len(cleaned) == 0 and gs["每帧平均点数"] == 0.0 and list(fs.columns) == [
              "frame_id", "point_count", "avg_range", "avg_doppler", "avg_snr"]
          and res["total_abnormal"] == 0 and "异常占比" in text,
          "全局统计={}".format(gs))
    out, cinfo = P.filter_clutter(cleaned, verbose=False)
    check("空数据：杂波滤除计数自洽", len(out) == 0 and cinfo == {"near": 0, "static": 0, "total": 0})

    slow = P.detect_threshold_anomalies(sim.copy())
    fast = P.detect_threshold_anomalies_fast(sim.copy())
    check("向量化==逐行（仿真）",
          slow["abnormal_type"].equals(fast["abnormal_type"])
          and slow["is_abnormal"].equals(fast["is_abnormal"]))

    real = _real()
    slow = P.detect_threshold_anomalies(real.copy())
    fast = P.detect_threshold_anomalies_fast(real.copy())
    check("向量化==逐行（真实）",
          slow["abnormal_type"].equals(fast["abnormal_type"])
          and slow["is_abnormal"].equals(fast["is_abnormal"]))

    no_snr = sim.drop(columns=["snr"])
    slow = P.detect_threshold_anomalies(no_snr.copy())
    fast = P.detect_threshold_anomalies_fast(no_snr.copy())
    flags = P.detect_sigma_anomalies(no_snr.copy())
    check("缺 snr 列：阈值检测不报错且两版一致，3σ 仍可运行",
          slow["abnormal_type"].equals(fast["abnormal_type"])
          and slow["is_abnormal"].sum() == 10 and "doppler_sigma_bad" in flags.columns)

    no_dop = sim.drop(columns=["doppler"])
    flags = P.detect_sigma_anomalies(no_dop.copy())
    only_thr = P.detect_threshold_anomalies_fast(no_dop.copy())
    merged = P.merge_sigma_results(only_thr.copy(), flags)
    loop = P._merge_sigma_results_loop(only_thr.copy(), flags)
    check("缺 doppler 列：3σ 跳过该字段，合并结果与逐行版一致",
          "doppler_sigma_bad" not in flags.columns and "range_sigma_bad" in flags.columns
          and int(only_thr["is_abnormal"].sum()) == 5
          and merged["abnormal_type"].equals(loop["abnormal_type"])
          and merged["is_abnormal"].equals(loop["is_abnormal"]),
          "阈值异常={} 合并后={}".format(int(only_thr["is_abnormal"].sum()), int(merged["is_abnormal"].sum())))

    with_nan = sim.copy()
    with_nan.loc[0:2, "snr"] = np.nan
    with_nan.loc[3, "range"] = np.inf
    slow = P.detect_threshold_anomalies(with_nan.copy())
    fast = P.detect_threshold_anomalies_fast(with_nan.copy())
    check("含 NaN/inf：两版一致，NaN 不误判为超限",
          slow["abnormal_type"].equals(fast["abnormal_type"]) and slow.loc[0, "is_abnormal"] == 0)

    dirty = sim.iloc[:5].copy()
    dirty["range"] = ["10", "abc", "12", "13", "14"]
    dirty["doppler"] = ["1.5", "2.5", "bad", "3.5", "4.5"]
    cleaned = P.clean_df(dirty, verbose=False)
    check("非数值内容：转为 NaN 后被清洗，保留有效行",
          len(cleaned) == 3 and cleaned["range"].tolist() == [10.0, 13.0, 14.0]
          and cleaned["doppler"].tolist() == [1.5, 3.5, 4.5])

    dup = pd.concat([sim.iloc[:3], sim.iloc[:1]], ignore_index=True)
    cleaned = P.clean_df(dup, verbose=False)
    check("重复行：只删除完全相同的行", len(cleaned) == 3)

    keep = sim.iloc[:3].copy()
    keep.loc[1, "snr"] = keep.loc[0, "snr"] + 5.0
    keep.loc[1, "range"] = keep.loc[0, "range"]
    keep.loc[1, "doppler"] = keep.loc[0, "doppler"]
    keep.loc[1, "azimuth"] = keep.loc[0, "azimuth"]
    cleaned = P.clean_df(keep, verbose=False)
    check("仅 snr 不同的两行不会被当作重复删除", len(cleaned) == 3)

    msg = _raises(ValueError, P.clean_df, sim.drop(columns=["doppler"]), verbose=False)
    check("缺必需列：清洗时报出缺失字段", "缺少必需列：doppler" in msg, msg)
    msg = _raises(ValueError, P.clean_df, sim, ["x_m"], False)
    check("清洗子集含不存在的列：报出缺失字段", "缺少必需列：x_m" in msg, msg)

    rows = []
    for f in (1, 2):
        for i in range(14):
            rows.append({"frame_id": f, "timestamp": 0.05 * (f - 1), "range": 10.0 + 0.01 * i,
                         "doppler": 5.0 + 0.01 * i, "azimuth": 0.0, "snr": 20.0, "is_anomaly": 0})
    mix = pd.DataFrame(rows)
    mix.loc[0, "range"] = 20.0
    mix.loc[14, "doppler"] = 15.0
    mix.loc[15, "range"] = 200.0
    base = P.detect_threshold_anomalies_fast(mix.copy())
    flags = P.detect_sigma_anomalies(base, mode="frame")
    loop = P._merge_sigma_results_loop(base.copy(), flags)
    vec = P.merge_sigma_results(base.copy(), flags)
    expect = [""] * 28
    expect[0] = "距离统计异常"
    expect[14] = "速度统计异常"
    expect[15] = "距离超限、距离统计异常"
    check("合并结果：向量化==逐行（阈值+统计混合）",
          loop["abnormal_type"].equals(vec["abnormal_type"])
          and loop["is_abnormal"].equals(vec["is_abnormal"])
          and vec["abnormal_type"].tolist() == expect,
          "类型={}".format([t for t in vec["abnormal_type"].tolist() if t]))

    sim_flags = P.detect_sigma_anomalies(P.detect_threshold_anomalies_fast(sim.copy()))
    loop = P._merge_sigma_results_loop(
        P.detect_threshold_anomalies_fast(sim.copy()), sim_flags)
    vec = P.merge_sigma_results(P.detect_threshold_anomalies_fast(sim.copy()), sim_flags)
    check("合并结果：仿真数据上向量化==逐行",
          loop["abnormal_type"].equals(vec["abnormal_type"])
          and loop["is_abnormal"].equals(vec["is_abnormal"]))

    s = _small()
    f = P.detect_threshold_anomalies_fast(s.copy())
    check("阈值边界：区间端点算正常，区间外算异常",
          f["abnormal_type"].tolist() == ["", "距离超限", "速度超限", "", "", ""],
          f["abnormal_type"].tolist())
    f2 = P.detect_threshold_anomalies_fast(s.copy(), {"range": (0.0, 10.1)})
    check("自定义阈值生效",
          f2["abnormal_type"].tolist() == ["", "距离超限", "距离超限", "距离超限", "距离超限", "距离超限"],
          f2["abnormal_type"].tolist())

    msg = _raises(ValueError, P.detect_sigma_anomalies, sim.copy(), "median")
    check("3σ 模式非法：报错并说明可选值", "frame" in msg and "global" in msg, msg)

    const = _small().copy()
    const["range"] = 10.0
    const["doppler"] = 5.0
    flags = P.detect_sigma_anomalies(const)
    check("3σ 常数列（std=0）：不产生误报", not bool(flags.any(axis=1).any()))

    frame_flags = P.detect_sigma_anomalies(_small(), mode="frame")
    global_flags = P.detect_sigma_anomalies(_small(), mode="global")
    check("3σ 帧内/全局模式均返回布尔标记",
          frame_flags.shape == (6, 2) and global_flags.shape == (6, 2)
          and frame_flags.dtypes.apply(lambda d: d == bool).all())

    unlabeled = real.copy()
    res = P.detect_all(unlabeled)
    text = _capture(P.print_anomaly_report, res["df"], res["threshold_count"], res["sigma_count"], "global")
    check("无人工标注：报表走真实数据分支", "真实数据无人工异常标签" in text)

    many = pd.concat([sim] * 3, ignore_index=True)
    many.loc[many.index[:120], "range"] = 500.0
    res = P.detect_all(many)
    text = _capture(P.print_anomaly_report, res["df"], res["threshold_count"], res["sigma_count"], "global")
    check("异常点很多时报表截断并提示",
          res["total_abnormal"] == 150 and "其余 100 个异常点" in text and "异常最多的帧" in text,
          "异常总数={}".format(res["total_abnormal"]))

    stat = P.anomaly_summary(res["df"])
    check("异常摘要：占比与分类计数自洽",
          stat["total"] == 150 and stat["points"] == len(many)
          and sum(stat["by_type"].values()) >= 150 and len(stat["top_frames"]) == 3)

    tmp = tempfile.mkdtemp(prefix="radar_proc_")
    out = P.export_clean_csv(sim, os.path.join(tmp, "sub", "clean.csv"))
    with open(out, "rb") as fh:
        head = fh.read(3)
    check("清洗数据导出：自动建目录并写 UTF-8 BOM", os.path.exists(out) and head == b"\xef\xbb\xbf")
    try:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    except Exception:
        pass

    big = pd.concat([sim] * 4, ignore_index=True)
    import time
    t0 = time.perf_counter()
    for _ in range(3):
        P.detect_threshold_anomalies(big.copy())
    t_slow = (time.perf_counter() - t0) / 3
    t0 = time.perf_counter()
    for _ in range(3):
        P.detect_threshold_anomalies_fast(big.copy())
    t_fast = (time.perf_counter() - t0) / 3
    info("性能（{} 点×3 次平均）：逐行 {:.1f} ms vs 向量化 {:.1f} ms，提速 {:.1f} 倍".format(
        len(big), t_slow * 1000, t_fast * 1000, t_slow / max(t_fast, 1e-9)))


if __name__ == "__main__":
    run()