import time

import numpy as np
import pandas as pd

import cluster_analysis as C
from tests._util import check, info, load_real, raises, skip


def _blobs(n, seed=0, k=6):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-30, 30, size=(k, 2))
    idx = rng.integers(0, k, size=n)
    xy = centers[idx] + rng.normal(0, 0.8, size=(n, 2))
    return np.vstack([xy, rng.uniform(-40, 40, size=(n // 5, 2))])


def _partitions(g):
    parts = set()
    for _, sub in g[g["cluster_id"] >= 0].groupby("cluster_id"):
        parts.add(tuple(sorted(zip(sub["frame_id"], sub["timestamp"], sub["range"],
                                   sub["doppler"], sub["azimuth"]))))
    return parts


def run():
    xy = np.array([[0, 0], [0.1, 0], [0, 0.1], [5, 5], [5.1, 5], [20, 20]])
    for name, fn in (("暴力版", C.dbscan_labels), ("网格索引版", C.dbscan_labels_indexed)):
        lab = fn(xy, eps=0.6, min_samples=2)
        check("DBSCAN 合成测试 [0 0 0 1 1 -1]（{}）".format(name),
              np.array_equal(lab, [0, 0, 0, 1, 1, -1]), "实际={}".format(lab.tolist()))

    for seed, n, eps, ms in ((0, 300, 0.6, 2), (1, 300, 1.0, 3), (2, 500, 2.5, 5), (3, 200, 0.3, 1)):
        pts = _blobs(n, seed)
        a = C.dbscan_labels(pts, eps, ms)
        b = C.dbscan_labels_indexed(pts, eps, ms, "grid")
        check("网格索引==暴力版（N={} eps={} min_samples={}）".format(n, eps, ms),
              np.array_equal(a, b),
              "簇={} 噪声={}".format(len(set(a[a >= 0])), int((a == -1).sum())))

    try:
        import scipy  # noqa: F401
        has_scipy = True
    except ImportError:
        has_scipy = False
    if has_scipy:
        for seed, n, eps, ms in ((0, 300, 0.6, 2), (2, 500, 2.5, 5)):
            pts = _blobs(n, seed)
            a = C.dbscan_labels(pts, eps, ms)
            b = C.dbscan_labels_indexed(pts, eps, ms, "kdtree")
            check("KDTree==暴力版（N={} eps={} min_samples={}）".format(n, eps, ms), np.array_equal(a, b))
    else:
        skip("KDTree 对照", "未安装 scipy（pip install scipy）")

    try:
        from sklearn.cluster import DBSCAN
        from sklearn.metrics import adjusted_rand_score
        pts = _blobs(500, 2)
        a = C.dbscan_labels(pts, 2.5, 5)
        b = DBSCAN(eps=2.5, min_samples=5, algorithm="brute").fit_predict(pts)
        check("sklearn DBSCAN 分区一致（ARI=1 且标签逐点相同）",
              adjusted_rand_score(a, b) == 1.0 and np.array_equal(a, b),
              "ARI={:.3f} 逐点相同={}".format(adjusted_rand_score(a, b), np.array_equal(a, b)))
    except ImportError:
        skip("sklearn DBSCAN 对照", "未安装 scikit-learn（pip install scikit-learn）")

    check("DBSCAN 空输入", C.dbscan_labels(np.zeros((0, 2))).shape == (0,)
          and C.dbscan_labels_indexed(np.zeros((0, 2))).shape == (0,))
    check("DBSCAN 单点：min_samples=1 归为簇，min_samples=2 判为噪声",
          C.dbscan_labels([[1.0, 1.0]], 0.5, 1).tolist() == [0]
          and C.dbscan_labels([[1.0, 1.0]], 0.5, 2).tolist() == [-1])
    same = np.tile([[2.0, 3.0]], (5, 1))
    check("DBSCAN 完全重合的 5 点归为一簇",
          C.dbscan_labels(same, 0.5, 3).tolist() == [0, 0, 0, 0, 0]
          and C.dbscan_labels_indexed(same, 0.5, 3).tolist() == [0, 0, 0, 0, 0])
    far = np.array([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]])
    check("DBSCAN eps 极小：互不相邻的点各自成簇（min_samples=1）",
          C.dbscan_labels(far, 1e-9, 1).tolist() == [0, 1, 2]
          and C.dbscan_labels_indexed(far, 1e-9, 1).tolist() == [0, 1, 2])
    check("DBSCAN min_samples 大于点数：全部为噪声",
          C.dbscan_labels(xy, 0.6, 99).tolist() == [-1] * 6)
    check("DBSCAN 距离恰好等于 eps：算邻居（闭区间）",
          C.dbscan_labels(np.array([[0.0, 0.0], [0.5, 0.0]]), 0.5, 2).tolist() == [0, 0]
          and C.dbscan_labels_indexed(np.array([[0.0, 0.0], [0.5, 0.0]]), 0.5, 2).tolist() == [0, 0])

    border = np.array([[0.0, 0], [0.125, 0], [0.25, 0], [-0.125, 0], [0.625, 0],
                       [1.0, 0], [1.125, 0], [1.25, 0], [1.375, 0]])
    expect = [0, 0, 0, 0, 0, 1, 1, 1, 1]
    check("DBSCAN 边界点归入先形成的簇",
          C.dbscan_labels(border, 0.375, 4).tolist() == expect
          and C.dbscan_labels_indexed(border, 0.375, 4).tolist() == expect,
          "实际={}".format(C.dbscan_labels(border, 0.375, 4).tolist()))

    msg = raises(ValueError, C.dbscan_labels, np.array([[0.0, np.nan]]), 0.5, 1)
    check("DBSCAN 含 NaN 坐标：明确报错", "NaN/inf" in msg, msg)
    msg = raises(ValueError, C.dbscan_labels, np.array([[0.0, np.inf]]), 0.5, 1)
    check("DBSCAN 含 inf 坐标：明确报错", "NaN/inf" in msg, msg)
    msg = raises(ValueError, C.dbscan_labels, np.zeros((3, 3)), 0.5, 1)
    check("DBSCAN 坐标形状错误：明确报错", "N×2" in msg, msg)
    msg = raises(ValueError, C.dbscan_labels, xy, 0, 1)
    check("DBSCAN eps<=0：明确报错", "eps 必须大于 0" in msg, msg)
    msg = raises(ValueError, C.dbscan_labels, xy, 0.5, 0)
    check("DBSCAN min_samples<1：明确报错", "min_samples 必须 >= 1" in msg, msg)
    msg = raises(ValueError, C.dbscan_labels_indexed, xy, 0.5, 2, "quadtree")
    check("DBSCAN 未知索引方法：明确报错", "grid" in msg and "kdtree" in msg, msg)

    small = pd.DataFrame({"frame_id": [1, 1, 2, 3, 7, 8], "range": [1.0] * 6, "azimuth": [0.0] * 6})
    blocks = C.frame_blocks(small, 2)
    check("时间窗分块：按出现顺序每 2 帧一块（帧号有跳号也成立）",
          blocks == [[1, 2], [3, 7], [8]], str(blocks))
    check("时间窗分块：窗口大于帧数时只有一块", C.frame_blocks(small, 99) == [[1, 2, 3, 7, 8]])

    try:
        real, _ = load_real("human")
    except FileNotFoundError:
        skip("真实数据聚类检查", "未下载 RadIOCD 数据")
        real = None
    if real is not None:
        cfg = C.DEFAULT_CLUSTER
        g = C.add_cluster_labels(real, eps=cfg["eps"], min_samples=cfg["min_samples"],
                                 window=cfg["window"], method="grid")
        b = C.add_cluster_labels(real, eps=cfg["eps"], min_samples=cfg["min_samples"],
                                 window=cfg["window"], method="brute")
        check("真实数据：网格索引版与暴力版聚类结果逐行相同",
              g["cluster_id"].equals(b["cluster_id"]) and g["is_noise"].equals(b["is_noise"]),
              "{} 簇 / {} 孤立点".format(int(g.loc[g["cluster_id"] >= 0, "cluster_id"].nunique()),
                                    int(g["is_noise"].sum())))
        ids = np.sort(g.loc[g["cluster_id"] >= 0, "cluster_id"].unique())
        check("真实数据：簇号从 0 连续编号",
              len(ids) == 0 or np.array_equal(ids, np.arange(len(ids))),
              "簇号范围={}..{}".format(ids.min(), ids.max()) if len(ids) else "无簇")
        check("真实数据：进簇点 + 孤立点 = 总点数，且两类互斥",
              int((g["cluster_id"] >= 0).sum()) + int(g["is_noise"].sum()) == len(g)
              and not bool(((g["cluster_id"] >= 0) & (g["is_noise"] == 1)).any()))
        cs = C.cluster_stats(g)
        check("真实数据：簇统计行数与点数自洽",
              len(cs) == len(ids) and int(cs["point_count"].sum()) == int((g["cluster_id"] >= 0).sum())
              and bool((cs["point_count"] >= cfg["min_samples"]).all()))
        no_snr = C.cluster_stats(g.drop(columns=["snr"]))
        check("真实数据：缺 snr 列时簇统计不报错", len(no_snr) == len(cs) and no_snr["avg_snr"].isna().all())

        shuffled = real.sample(frac=1.0, random_state=1)
        g2 = C.add_cluster_labels(shuffled, eps=cfg["eps"], min_samples=cfg["min_samples"],
                                  window=cfg["window"])
        check("真实数据：打乱行顺序后分区不变（簇号可能重排）",
              _partitions(g) == _partitions(g2)
              and int(g2["is_noise"].sum()) == int(g["is_noise"].sum()))

        reindexed = real.copy()
        reindexed.index = np.arange(len(real)) * 3 + 7
        r = C.add_cluster_labels(reindexed, eps=cfg["eps"], min_samples=cfg["min_samples"],
                                 window=cfg["window"])
        check("真实数据：非连续索引下结果与原顺序逐行一致",
              r["cluster_id"].tolist() == g["cluster_id"].tolist()
              and r["is_noise"].tolist() == g["is_noise"].tolist())

    empty = pd.DataFrame(columns=["frame_id", "timestamp", "range", "doppler", "azimuth", "snr"])
    out = C.add_cluster_labels(empty)
    check("空数据：聚类列存在且不报错",
          len(out) == 0 and "cluster_id" in out.columns and "is_noise" in out.columns)
    msg = raises(ValueError, C.add_cluster_labels, small, 0.6, 2, 0)
    check("window<1：明确报错", "window 必须" in msg, msg)

    pts = _blobs(1500, 5)
    t0 = time.perf_counter()
    C.dbscan_labels(pts, 1.5, 4)
    t_brute = time.perf_counter() - t0
    t0 = time.perf_counter()
    C.dbscan_labels_indexed(pts, 1.5, 4, "grid")
    t_grid = time.perf_counter() - t0
    msg = "性能（N={}）：暴力版 {:.1f} ms（理论内存约 {:.0f} MB） vs 网格索引版 {:.1f} ms".format(
        len(pts), t_brute * 1000, 24 * len(pts) ** 2 / 1e6, t_grid * 1000)
    if has_scipy:
        t0 = time.perf_counter()
        C.dbscan_labels_indexed(pts, 1.5, 4, "kdtree")
        msg += " vs KDTree {:.1f} ms".format((time.perf_counter() - t0) * 1000)
    info(msg)


if __name__ == "__main__":
    run()