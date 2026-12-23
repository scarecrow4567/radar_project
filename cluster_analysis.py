import numpy as np
import pandas as pd

DEFAULT_CLUSTER = {"eps": 1.0, "min_samples": 3, "window": 5}


def _as_xy(xy):
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("坐标必须是 N×2 的二维数组，实际形状：{}".format(xy.shape))
    if len(xy) and not np.isfinite(xy).all():
        raise ValueError("坐标中存在 NaN/inf，无法聚类（请先清洗数据）")
    return xy


def _check_params(eps, min_samples):
    if not (eps > 0):
        raise ValueError("eps 必须大于 0，当前为：{}".format(eps))
    if min_samples < 1:
        raise ValueError("min_samples 必须 >= 1，当前为：{}".format(min_samples))


def brute_force_neighbors(xy, eps):
    diff = xy[:, None, :] - xy[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    return [np.flatnonzero(dist[i] <= eps) for i in range(len(xy))]


def grid_neighbors(xy, eps):
    cell = np.floor(xy / eps).astype(np.int64)
    buckets = {}
    for i, key in enumerate(map(tuple, cell)):
        buckets.setdefault(key, []).append(i)
    neighbors = []
    for i, (cx, cy) in enumerate(map(tuple, cell)):
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                lst = buckets.get((cx + dx, cy + dy))
                if lst:
                    cand.extend(lst)
        cand = np.asarray(cand, dtype=np.int64)
        dist = np.sqrt(((xy[cand] - xy[i]) ** 2).sum(axis=1))
        neighbors.append(cand[dist <= eps])
    return neighbors


def kdtree_neighbors(xy, eps):
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        raise ImportError("kdtree 邻域搜索需要 scipy：python -m pip install scipy")
    tree = cKDTree(xy)
    return [np.sort(np.asarray(nb, dtype=np.int64))
            for nb in tree.query_ball_point(xy, eps)]


def _expand(n, neighbors, min_samples):
    if n == 0:
        return np.empty(0, dtype=int)
    nb_list = [np.asarray(nb, dtype=np.int64).tolist() for nb in neighbors]
    core = [len(nb) >= min_samples for nb in nb_list]
    labels = [-1] * n
    visited = [False] * n
    cid = 0
    for i in range(n):
        if visited[i] or not core[i]:
            continue
        labels[i] = cid
        visited[i] = True
        seeds = list(nb_list[i])
        for j in seeds:
            if labels[j] == -1:
                labels[j] = cid
            if not visited[j]:
                visited[j] = True
                if core[j]:
                    seeds.extend(nb_list[j])
        cid += 1
    return np.asarray(labels, dtype=int)


def dbscan_labels(xy, eps=0.6, min_samples=2):
    xy = _as_xy(xy)
    _check_params(eps, min_samples)
    return _expand(len(xy), brute_force_neighbors(xy, eps), min_samples)


def dbscan_labels_indexed(xy, eps=0.6, min_samples=2, method="grid"):
    xy = _as_xy(xy)
    _check_params(eps, min_samples)
    if method == "brute":
        neighbors = brute_force_neighbors(xy, eps)
    elif method == "grid":
        neighbors = grid_neighbors(xy, eps)
    elif method == "kdtree":
        neighbors = kdtree_neighbors(xy, eps)
    else:
        raise ValueError("method 只能是 'brute'、'grid' 或 'kdtree'，当前为：{}".format(method))
    return _expand(len(xy), neighbors, min_samples)


def xy_of(df):
    if "x_m" in df.columns and "y_m" in df.columns:
        return df[["x_m", "y_m"]].to_numpy(dtype=float)
    az = np.radians(df["azimuth"].to_numpy(dtype=float))
    r = df["range"].to_numpy(dtype=float)
    return np.column_stack([r * np.sin(az), r * np.cos(az)])


def frame_blocks(df, window=1):
    frames = sorted(df["frame_id"].unique())
    return [frames[i:i + window] for i in range(0, len(frames), window)]


def add_cluster_labels(df, eps=0.6, min_samples=2, window=1, method="grid"):
    if window < 1:
        raise ValueError("window 必须是 >= 1 的整数，当前为：{}".format(window))
    out = df.copy()
    out["cluster_id"] = -1
    out["is_noise"] = 0
    if len(out) == 0:
        return out
    frames = np.sort(out["frame_id"].unique())
    block_of = {f: i // window for i, f in enumerate(frames)}
    block_idx = out["frame_id"].map(block_of).to_numpy()
    order = np.argsort(block_idx, kind="stable")
    cuts = np.flatnonzero(np.diff(block_idx[order])) + 1
    allxy = xy_of(out)
    cluster_ids = np.full(len(out), -1, dtype=int)
    noise = np.zeros(len(out), dtype=int)
    gid = 0
    for pos in np.split(order, cuts):
        lab = dbscan_labels_indexed(allxy[pos], eps, min_samples, method=method)
        cluster_ids[pos] = np.where(lab >= 0, lab + gid, -1)
        noise[pos] = (lab == -1).astype(int)
        if len(lab) and lab.max() >= 0:
            gid += int(lab.max()) + 1
    out["cluster_id"] = cluster_ids
    out["is_noise"] = noise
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
            "avg_snr": round(float(sub["snr"].mean()), 2) if "snr" in sub.columns else float("nan"),
        })
    return pd.DataFrame(rows, columns=["cluster_id", "frame_start", "frame_end",
                                       "point_count", "cx_m", "cy_m",
                                       "avg_doppler", "avg_snr"])
