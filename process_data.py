# -*- coding: utf-8 -*-
"""
process_data.py —— 雷达点云数据清洗、统计与异常检测。

包含：数据清洗、全局/按帧统计、物理阈值异常检测、3σ 统计异常检测、杂波滤除。

直接运行：python process_data.py
依赖：pandas、numpy
"""

import pandas as pd
import numpy as np

CSV_PATH = "data/radar_data.csv"

# 车载雷达标称量程（物理阈值）：字段 -> (下限, 上限)
THRESHOLDS = {
    "range":   (0.5, 120.0),
    "doppler": (-40.0, 40.0),
    "azimuth": (-60.0, 60.0),
    "snr":     (5.0, 30.0),
}

THRESHOLD_TYPE_NAMES = {
    "range": "距离超限",
    "doppler": "速度超限",
    "azimuth": "方位角超限",
    "snr": "信噪比超限",
}

# 3σ 统计检测配置：frame 按帧模式 / global 全局模式
SIGMA_MODE = "global"
SIGMA_K = 3
SIGMA_FIELDS = ("range", "doppler")
STAT_TYPE_NAMES = {"range": "距离统计异常", "doppler": "速度统计异常"}


def clean_df(df, subset=None, verbose=True):
    """基础清洗：删除空值行、删除重复行、重置索引。

    subset=None 时对所有列查空值；真实数据可能缺 snr 等字段，
    传入 subset=CORE_COLUMNS 只查核心列，避免误删整表。
    """
    raw_count = len(df)
    df = df.dropna(subset=subset)
    df = df.drop_duplicates()
    df = df.reset_index(drop=True)
    if verbose:
        print("【数据清洗】读取 {} 行 -> 清洗后 {} 行（删除空值/重复 {} 行），索引已重置".format(
            raw_count, len(df), raw_count - len(df)))
    return df


def load_and_clean(csv_path=CSV_PATH, verbose=True, subset=None):
    """读取 CSV 并做基础清洗。"""
    df = pd.read_csv(csv_path)
    return clean_df(df, subset=subset, verbose=verbose)


def filter_clutter(df, min_range=0.15, remove_static=True, static_eps=0.01, verbose=True):
    """滤除近场耦合杂波与零速静态杂波，返回 (滤除后的表, 统计字典)。"""
    near_mask = df["range"] < min_range
    if remove_static:
        static_mask = df["doppler"].abs() < static_eps
    else:
        static_mask = pd.Series(False, index=df.index)
    drop_mask = near_mask | static_mask
    info = {
        "near": int(near_mask.sum()),
        "static": int((static_mask & ~near_mask).sum()),
        "total": int(drop_mask.sum()),
    }
    out = df[~drop_mask].reset_index(drop=True)
    if verbose:
        print("【杂波滤除】剔除 {} 点（近场 {} + 静态 {}），剩余 {} 点参与检测".format(
            info["total"], info["near"], info["static"], len(out)))
    return out, info


def global_stats(df):
    """计算全局统计指标：总帧数、总点数、每帧平均点数、全量平均信噪比。"""
    frame_num = int(df["frame_id"].nunique())
    point_num = int(len(df))
    stats = {
        "总帧数": frame_num,
        "总点数": point_num,
        "每帧平均点数": round(point_num / frame_num, 2),
        "全量平均信噪比(dB)": round(float(df["snr"].mean()), 2),
    }
    return stats


def frame_stats(df):
    """按 frame_id 分组，统计每帧的点数量、平均距离、平均速度、平均信噪比。"""
    fstats = df.groupby("frame_id").agg(
        point_count=("range", "size"),
        avg_range=("range", "mean"),
        avg_doppler=("doppler", "mean"),
        avg_snr=("snr", "mean"),
    ).reset_index()
    for col in ("avg_range", "avg_doppler", "avg_snr"):
        fstats[col] = fstats[col].round(2)
    return fstats


def _check_row_threshold(row, thresholds):
    """检查单个点是否超出阈值，返回异常类型描述（正常返回空字符串）。"""
    types = []
    for field, (low, high) in thresholds.items():
        value = row[field]
        if pd.isna(value):
            continue
        if value < low or value > high:
            types.append(THRESHOLD_TYPE_NAMES[field])
    return "、".join(types)


def detect_threshold_anomalies(df, thresholds=None):
    """逐行阈值检测，新增 is_abnormal(0/1) 与 abnormal_type(类型描述) 两列。"""
    if thresholds is None:
        thresholds = THRESHOLDS
    df["abnormal_type"] = df.apply(_check_row_threshold, axis=1, thresholds=thresholds)
    df["is_abnormal"] = (df["abnormal_type"] != "").astype(int)
    return df


def detect_threshold_anomalies_fast(df, thresholds=None):
    """向量化阈值检测，结果与逐行版一致。"""
    if thresholds is None:
        thresholds = THRESHOLDS
    s = pd.Series("", index=df.index)
    for field, (low, high) in thresholds.items():
        v = df[field]
        bad = (v < low) | (v > high)
        name = THRESHOLD_TYPE_NAMES[field]
        add = pd.Series(np.where(bad, name, ""), index=df.index)
        sep = np.where((s != "") & (add != ""), "、", "")
        s = s + sep + add
    df["abnormal_type"] = s
    df["is_abnormal"] = (s != "").astype(int)
    return df


def detect_sigma_anomalies(df, mode=None, k=SIGMA_K):
    """3σ 统计检测：超出「均值 ± k 倍标准差」判为统计异常。

    mode="frame" 按帧计算均值/标准差；mode="global" 使用全局均值/标准差。
    返回与 df 索引对齐的布尔标记表。
    """
    if mode is None:
        mode = SIGMA_MODE
    if mode not in ("frame", "global"):
        raise ValueError("SIGMA_MODE 只能是 'frame' 或 'global'，当前为：{}".format(mode))

    flags = pd.DataFrame(index=df.index)
    for field in SIGMA_FIELDS:
        if mode == "frame":
            grouped = df.groupby("frame_id")[field]
            mean = grouped.transform("mean")
            std = grouped.transform("std").fillna(0.0)
        else:
            mean = df[field].mean()
            std = df[field].std()
            if pd.isna(std):
                std = 0.0
        bad = (std > 0) & ((df[field] - mean).abs() > k * std)
        flags[field + "_sigma_bad"] = bad
    return flags


def merge_sigma_results(df, sigma_flags):
    """把统计异常并入 abnormal_type，与阈值异常合并去重并更新 is_abnormal。"""
    stat_mask = sigma_flags.any(axis=1)
    for idx in df.index[stat_mask]:
        types = [t for t in str(df.at[idx, "abnormal_type"]).split("、") if t]
        for field in SIGMA_FIELDS:
            if sigma_flags.at[idx, field + "_sigma_bad"]:
                name = STAT_TYPE_NAMES[field]
                if name not in types:
                    types.append(name)
        df.at[idx, "abnormal_type"] = "、".join(types)
        df.at[idx, "is_abnormal"] = 1
    return df


def count_anomaly_types(df):
    """统计各类异常的出现次数（一个点可能同时命中多种类型）。"""
    counter = {}
    for text in df.loc[df["is_abnormal"] == 1, "abnormal_type"]:
        for t in text.split("、"):
            if t:
                counter[t] = counter.get(t, 0) + 1
    return counter


def print_anomaly_report(df, threshold_count, sigma_count, mode):
    """打印异常检测汇总与完整异常清单。"""
    total = int(df["is_abnormal"].sum())
    ratio = total / len(df) * 100.0
    print("\n【异常检测汇总】（3σ 模式：{}）".format(mode))
    print("  阈值异常点数 ：{}".format(threshold_count))
    print("  统计异常点数 ：{}".format(sigma_count))
    print("  总异常点数   ：{}（合并去重后）".format(total))
    print("  异常占比     ：{}/{} = {:.2f}%".format(total, len(df), ratio))
    print("  各类异常数量：")
    for name, cnt in count_anomaly_types(df).items():
        print("    - {}：{} 个".format(name, cnt))
    if not bool(df["is_anomaly"].isna().all()):
        missed = int(((df["is_anomaly"] == 1) & (df["is_abnormal"] == 0)).sum())
        extra = int(((df["is_anomaly"] == 0) & (df["is_abnormal"] == 1)).sum())
        print("  与人工标注对比：漏检 {} 个，额外检出 {} 个（统计检测的补充发现）".format(missed, extra))
    else:
        print("  与人工标注对比：真实数据无人工异常标签，跳过漏检/额外对比（检测结果仍有效）")
    abnormal_df = df[df["is_abnormal"] == 1]
    cols = ["frame_id", "timestamp", "range", "doppler", "azimuth", "snr", "abnormal_type"]
    print("\n【异常点清单】（共 {} 个）".format(len(abnormal_df)))
    print(abnormal_df[cols].to_string(index=False))


def run_analysis(csv_path=CSV_PATH, thresholds=None, sigma_mode=None, verbose=True, clean_subset=None):
    """串联读取清洗、统计、阈值检测、3σ 检测与合并，返回结果字典。"""
    if sigma_mode is None:
        sigma_mode = SIGMA_MODE
    df = load_and_clean(csv_path, verbose=verbose, subset=clean_subset)
    gstats = global_stats(df)
    fstats = frame_stats(df)
    df = detect_threshold_anomalies(df, thresholds)
    threshold_count = int(df["is_abnormal"].sum())
    sigma_flags = detect_sigma_anomalies(df, mode=sigma_mode)
    sigma_count = int(sigma_flags.any(axis=1).sum())
    df = merge_sigma_results(df, sigma_flags)

    if verbose:
        print("\n【全局统计】")
        for name, value in gstats.items():
            print("  {}：{}".format(name, value))
        print("\n【按帧统计】（每帧点数 / 平均距离 / 平均速度 / 平均信噪比）")
        print(fstats.to_string(index=False))
        print_anomaly_report(df, threshold_count, sigma_count, sigma_mode)

    return {
        "df": df,
        "global_stats": gstats,
        "frame_stats": fstats,
        "sigma_flags": sigma_flags,
        "threshold_count": threshold_count,
        "sigma_count": sigma_count,
        "total_abnormal": int(df["is_abnormal"].sum()),
        "sigma_mode": sigma_mode,
    }


if __name__ == "__main__":
    run_analysis()
