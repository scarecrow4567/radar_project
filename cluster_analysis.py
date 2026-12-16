# -*- coding: utf-8 -*-
"""
cluster_analysis.py —— 按时间窗空间聚类（自实现 DBSCAN，无额外依赖）。

将检测点在 X-Y 平面按时间窗聚成簇，进不了任何簇的点（label=-1）记为空间孤立点。
聚类结果只用于簇统计、俯视图与概览，不并入 is_abnormal。
室内单帧点数过少，故累积 window 帧一起聚类。

直接运行：python cluster_analysis.py   （合成数据演示 + 真实数据聚类预览）
依赖：numpy、pandas
"""

import numpy as np
import pandas as pd


def dbscan_labels(xy, eps=0.6, min_samples=2):
    """DBSCAN 聚类：xy 为 (N,2) 坐标数组，返回长度 N 的标签数组（-1=噪声，0..k-1=簇号）。"""
    n = len(xy)
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return labels
    diff = xy[:, None, :] - xy[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    neighbors = [np.where(dist[i] <= eps)[0] for i in range(n)]
    core = np.array([len(nb) >= min_samples for nb in neighbors])
    visited = np.zeros(n, dtype=bool)
    cid = 0
    for i in range(n):
        if visited[i] or not core[i]:
            continue
        labels[i] = cid
        visited[i] = True
        seeds = list(neighbors[i])
        for j in seeds:
            if labels[j] == -1:
                labels[j] = cid
            if not visited[j]:
                visited[j] = True
                if core[j]:
                    seeds.extend(neighbors[j])
        cid += 1
    return labels


def xy_of(df):
    """取 X-Y 平面坐标 (N,2)：优先使用 x_m/y_m，缺列时由 range/azimuth 反算。"""
    if "x_m" in df.columns and "y_m" in df.columns:
        return df[["x_m", "y_m"]].to_numpy(dtype=float)
    az = np.radians(df["azimuth"].to_numpy(dtype=float))
    r = df["range"].to_numpy(dtype=float)
    return np.column_stack([r * np.sin(az), r * np.cos(az)])


def frame_blocks(df, window=1):
    """把排序后的帧号按连续 window 帧切成不重叠的时间窗。"""
    frames = sorted(df["frame_id"].unique())
    return [frames[i:i + window] for i in range(0, len(frames), window)]


def add_cluster_labels(df, eps=0.6, min_samples=2, window=1):
    """按时间窗聚类，新增 cluster_id（跨窗唯一，-1=噪声）与 is_noise(0/1) 两列。"""
    out = df.copy()
    out["cluster_id"] = -1
    out["is_noise"] = 0
    gid = 0
    for blk in frame_blocks(out, window):
        idx = out.index[out["frame_id"].isin(blk)]
        sub = out.loc[idx]
        lab = dbscan_labels(xy_of(sub), eps, min_samples)
        out.loc[idx, "cluster_id"] = np.where(lab >= 0, lab + gid, -1)
        out.loc[idx, "is_noise"] = (lab == -1).astype(int)
        if len(lab) and lab.max() >= 0:
            gid += int(lab.max()) + 1
    return out


def cluster_stats(df):
    """簇统计表：每簇一行（簇号/起止帧/点数/质心XY/平均速度/平均信噪比），噪声不入表。"""
    rows = []
    clustered = df[df["cluster_id"] >= 0]
    for cid, sub in clustered.groupby("cluster_id"):
        xy = xy_of(sub)
        rows.append({
            "cluster_id": int(cid),
            "frame_start": int(sub["frame_id"].min()),
            "frame_end": int(sub["frame_id"].max()),
            "point_count": int(len(sub)),
            "cx_m": round(float(xy[:, 0].mean()), 3),
            "cy_m": round(float(xy[:, 1].mean()), 3),
            "avg_doppler": round(float(sub["doppler"].mean()), 2),
            "avg_snr": round(float(sub["snr"].mean()), 2),
        })
    return pd.DataFrame(rows, columns=["cluster_id", "frame_start", "frame_end",
                                       "point_count", "cx_m", "cy_m",
                                       "avg_doppler", "avg_snr"])


if __name__ == "__main__":
    xy = np.array([[0, 0], [0.1, 0], [0, 0.1],
                   [5, 5], [5.1, 5],
                   [20, 20]])
    lab = dbscan_labels(xy, eps=0.6, min_samples=2)
    print("合成演示标签：", lab, "（期望 [0 0 0 1 1 -1]）")
    import glob
    import os
    files = sorted(glob.glob(os.path.join("data", "real", "radiocd", "*.csv")))
    if files:
        import radar_source
        df, _ = radar_source.load_radiocd(files[0])
        df = add_cluster_labels(df, eps=1.0, min_samples=3, window=5)
        print("真实数据：{} 点 -> {} 簇，空间孤立点 {} 个".format(
            len(df), df.loc[df["cluster_id"] >= 0, "cluster_id"].nunique(),
            int(df["is_noise"].sum())))
    else:
        print("真实数据未下载：先运行 python fetch_real_data.py")
