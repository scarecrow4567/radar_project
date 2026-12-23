import os

import pandas as pd
import numpy as np

import radar_source

CSV_PATH = "data/radar_data.csv"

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

SIGMA_MODE = "global"
SIGMA_K = 3
SIGMA_FIELDS = ("range", "doppler")
STAT_TYPE_NAMES = {"range": "距离统计异常", "doppler": "速度统计异常"}

REQUIRED_COLUMNS = ("frame_id", "timestamp", "range", "doppler", "azimuth")
NUMERIC_COLUMNS = ("frame_id", "timestamp", "range", "doppler", "azimuth", "snr",
                   "x_m", "y_m", "z_m")
REPORT_MAX_ROWS = 50


class PipelineCancelled(Exception):
    pass


def clean_df(df, subset=None, verbose=True):
    raw_count = len(df)
    if isinstance(subset, str):
        subset = [subset]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if subset is not None:
        missing += [c for c in subset if c not in df.columns and c not in missing]
    if missing:
        raise ValueError("数据缺少必需列：{}；实际列：{}".format("、".join(missing), list(df.columns)))
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=subset)
    df = df.drop_duplicates()
    df = df.reset_index(drop=True)
    if verbose:
        print("【数据清洗】读取 {} 行 -> 清洗后 {} 行（删除空值/非数值/重复 {} 行），索引已重置".format(
            raw_count, len(df), raw_count - len(df)))
    return df


def load_and_clean(csv_path=CSV_PATH, verbose=True, subset=None):
    df = radar_source.read_csv_robust(csv_path)
    return clean_df(df, subset=subset, verbose=verbose)


def export_clean_csv(df, out_path):
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def filter_clutter(df, min_range=0.15, remove_static=True, static_eps=0.01, verbose=True):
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
    frame_num = int(df["frame_id"].nunique())
    point_num = int(len(df))
    snr_mean = float(df["snr"].mean()) if "snr" in df.columns else float("nan")
    return {
        "总帧数": frame_num,
        "总点数": point_num,
        "每帧平均点数": round(point_num / frame_num, 2) if frame_num else 0.0,
        "全量平均信噪比(dB)": round(snr_mean, 2),
    }


def frame_stats(df):
    if len(df) == 0:
        return pd.DataFrame(columns=["frame_id", "point_count", "avg_range", "avg_doppler", "avg_snr"])
    spec = {"point_count": ("range", "size"),
            "avg_range": ("range", "mean"),
            "avg_doppler": ("doppler", "mean")}
    if "snr" in df.columns:
        spec["avg_snr"] = ("snr", "mean")
    fstats = df.groupby("frame_id").agg(**spec).reset_index()
    if "avg_snr" not in fstats.columns:
        fstats["avg_snr"] = np.nan
    for col in ("avg_range", "avg_doppler", "avg_snr"):
        fstats[col] = fstats[col].round(2)
    return fstats


def _check_row_threshold(row, thresholds):
    types = []
    for field, (low, high) in thresholds.items():
        value = row[field]
        if pd.isna(value):
            continue
        if value < low or value > high:
            types.append(THRESHOLD_TYPE_NAMES[field])
    return "、".join(types)


def detect_threshold_anomalies(df, thresholds=None):
    if thresholds is None:
        thresholds = THRESHOLDS
    thresholds = {k: v for k, v in thresholds.items() if k in df.columns}
    if len(df) == 0:
        df["abnormal_type"] = pd.Series("", index=df.index).astype(str)
        df["is_abnormal"] = pd.Series(0, index=df.index, dtype=int)
        return df
    df["abnormal_type"] = df.apply(_check_row_threshold, axis=1, thresholds=thresholds).astype(str)
    df["is_abnormal"] = (df["abnormal_type"] != "").astype(int)
    return df


def detect_threshold_anomalies_fast(df, thresholds=None):
    if thresholds is None:
        thresholds = THRESHOLDS
    acc = np.full(len(df), "", dtype=object)
    for field, (low, high) in thresholds.items():
        if field not in df.columns:
            continue
        v = df[field]
        bad = ((v < low) | (v > high)).to_numpy(dtype=bool, na_value=False)
        sep = np.where((acc != "") & bad, "、", "")
        acc = acc + sep + np.where(bad, THRESHOLD_TYPE_NAMES[field], "")
    s = pd.Series(acc, index=df.index).astype(str)
    df["abnormal_type"] = s
    df["is_abnormal"] = (s != "").astype(int)
    return df


def detect_sigma_anomalies(df, mode=None, k=SIGMA_K):
    if mode is None:
        mode = SIGMA_MODE
    if mode not in ("frame", "global"):
        raise ValueError("SIGMA_MODE 只能是 'frame' 或 'global'，当前为：{}".format(mode))
    flags = pd.DataFrame(index=df.index)
    for field in SIGMA_FIELDS:
        if field not in df.columns:
            continue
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


def _merge_sigma_results_loop(df, sigma_flags):
    stat_mask = sigma_flags.any(axis=1)
    for idx in df.index[stat_mask]:
        types = [t for t in str(df.at[idx, "abnormal_type"]).split("、") if t]
        for field in SIGMA_FIELDS:
            if field + "_sigma_bad" not in sigma_flags.columns:
                continue
            if sigma_flags.at[idx, field + "_sigma_bad"]:
                name = STAT_TYPE_NAMES[field]
                if name not in types:
                    types.append(name)
        df.at[idx, "abnormal_type"] = "、".join(types)
        df.at[idx, "is_abnormal"] = 1
    return df


def merge_sigma_results(df, sigma_flags):
    base = df["abnormal_type"].fillna("").astype(str).to_numpy()
    add = np.full(len(df), "", dtype=object)
    for field in SIGMA_FIELDS:
        col = field + "_sigma_bad"
        if col not in sigma_flags.columns:
            continue
        flag = sigma_flags[col].to_numpy(dtype=bool, na_value=False)
        sep = np.where((add != "") & flag, "、", "")
        add = add + sep + np.where(flag, STAT_TYPE_NAMES[field], "")
    merged = base + np.where((base != "") & (add != ""), "、", "") + add
    df["abnormal_type"] = pd.Series(merged, index=df.index).astype(df["abnormal_type"].dtype)
    df["is_abnormal"] = (df["abnormal_type"] != "").astype(int)
    return df


def detect_all(df, thresholds=None, sigma_mode=None, sigma_k=SIGMA_K):
    if sigma_mode is None:
        sigma_mode = SIGMA_MODE
    df = detect_threshold_anomalies_fast(df, thresholds)
    threshold_count = int(df["is_abnormal"].sum())
    sigma_flags = detect_sigma_anomalies(df, mode=sigma_mode, k=sigma_k)
    sigma_count = int(sigma_flags.any(axis=1).sum())
    df = merge_sigma_results(df, sigma_flags)
    return {"df": df, "sigma_flags": sigma_flags,
            "threshold_count": threshold_count, "sigma_count": sigma_count,
            "total_abnormal": int(df["is_abnormal"].sum()), "sigma_mode": sigma_mode}


def count_anomaly_types(df):
    counter = {}
    for text in df.loc[df["is_abnormal"] == 1, "abnormal_type"]:
        for t in text.split("、"):
            if t:
                counter[t] = counter.get(t, 0) + 1
    return counter


def anomaly_summary(df, top_n=3):
    total = int(df["is_abnormal"].sum()) if len(df) else 0
    top_frames = []
    if total:
        per_frame = df.groupby("frame_id")["is_abnormal"].sum()
        for frame, cnt in per_frame[per_frame > 0].sort_values(ascending=False).head(top_n).items():
            top_frames.append((int(frame), int(cnt)))
    return {"total": total, "points": int(len(df)),
            "ratio": round(total / len(df) * 100.0, 2) if len(df) else 0.0,
            "by_type": count_anomaly_types(df), "top_frames": top_frames}


def print_anomaly_report(df, threshold_count, sigma_count, mode, max_rows=REPORT_MAX_ROWS):
    stat = anomaly_summary(df)
    total, ratio = stat["total"], stat["ratio"]
    print("\n【异常检测汇总】（3σ 模式：{}）".format(mode))
    print("  阈值异常点数 ：{}".format(threshold_count))
    print("  统计异常点数 ：{}".format(sigma_count))
    print("  总异常点数   ：{}（合并去重后）".format(total))
    print("  异常占比     ：{}/{} = {:.2f}%".format(total, stat["points"], ratio))
    print("  各类异常数量：")
    for name, cnt in stat["by_type"].items():
        print("    - {}：{} 个".format(name, cnt))
    if stat["top_frames"]:
        print("  异常最多的帧：{}".format("，".join(
            "帧{}（{}个）".format(f, c) for f, c in stat["top_frames"])))
    if "is_anomaly" in df.columns and not bool(df["is_anomaly"].isna().all()):
        missed = int(((df["is_anomaly"] == 1) & (df["is_abnormal"] == 0)).sum())
        extra = int(((df["is_anomaly"] == 0) & (df["is_abnormal"] == 1)).sum())
        print("  与人工标注对比：漏检 {} 个，额外检出 {} 个（统计检测的补充发现）".format(missed, extra))
    else:
        print("  与人工标注对比：真实数据无人工异常标签，跳过漏检/额外对比（检测结果仍有效）")
    abnormal_df = df[df["is_abnormal"] == 1]
    cols = [c for c in ["frame_id", "timestamp", "range", "doppler", "azimuth", "snr",
                        "abnormal_type"] if c in df.columns]
    print("\n【异常点清单】（共 {} 个）".format(len(abnormal_df)))
    if len(abnormal_df) > max_rows:
        print(abnormal_df[cols].head(max_rows).to_string(index=False))
        print("  …… 其余 {} 个异常点见 Excel 报表「异常清单」".format(len(abnormal_df) - max_rows))
    else:
        print(abnormal_df[cols].to_string(index=False))


def run_analysis(csv_path=CSV_PATH, thresholds=None, sigma_mode=None, verbose=True, clean_subset=None):
    if sigma_mode is None:
        sigma_mode = SIGMA_MODE
    df = load_and_clean(csv_path, verbose=verbose, subset=clean_subset)
    gstats = global_stats(df)
    fstats = frame_stats(df)
    result = detect_all(df, thresholds=thresholds, sigma_mode=sigma_mode)
    df = result["df"]
    if verbose:
        print("\n【全局统计】")
        for name, value in gstats.items():
            print("  {}：{}".format(name, value))
        print("\n【按帧统计】（每帧点数 / 平均距离 / 平均速度 / 平均信噪比）")
        print(fstats.to_string(index=False))
        print_anomaly_report(df, result["threshold_count"], result["sigma_count"], sigma_mode)
    result.update({"global_stats": gstats, "frame_stats": fstats})
    return result


if __name__ == "__main__":
    run_analysis()
