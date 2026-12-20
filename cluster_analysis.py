import numpy as np
import pandas as pd


def dbscan_labels(xy, eps=0.6, min_samples=2):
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
    if "x_m" in df.columns and "y_m" in df.columns:
        return df[["x_m", "y_m"]].to_numpy(dtype=float)
    az = np.radians(df["azimuth"].to_numpy(dtype=float))
    r = df["range"].to_numpy(dtype=float)
    return np.column_stack([r * np.sin(az), r * np.cos(az)])


def frame_blocks(df, window=1):
    frames = sorted(df["frame_id"].unique())
    return [frames[i:i + window] for i in range(0, len(frames), window)]


def add_cluster_labels(df, eps=0.6, min_samples=2, window=1):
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