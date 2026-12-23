import sys
import time

import numpy as np

import cluster_analysis as C

EPS = 1.5
MIN_SAMPLES = 4
SIZES = (500, 1500, 3000)


def make_points(n, seed=0, k=8):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-30, 30, size=(k, 2))
    idx = rng.integers(0, k, size=n)
    xy = centers[idx] + rng.normal(0, 0.8, size=(n, 2))
    return np.vstack([xy, rng.uniform(-40, 40, size=(n // 5, 2))])


def _time(fn, repeat=3):
    best = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        labels = fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return labels, best * 1000.0


def _same(a, b):
    if np.array_equal(a, b):
        return "逐点相同"
    try:
        from sklearn.metrics import adjusted_rand_score
        return "ARI={:.4f}".format(adjusted_rand_score(a, b))
    except ImportError:
        return "不同"


def _row(name, n, labels, ms, ref, note=""):
    if labels is None:
        print("{:<22s}{:>8s}{:>14s}{:>14s}  {}".format(name, n, "SKIP", "-", note))
        return
    clusters = len(set(labels[labels >= 0]))
    noise = int((labels == -1).sum())
    print("{:<22s}{:>8d}{:>14.2f}{:>14s}  簇={} 噪声={} {}".format(
        name, n, ms, _same(labels, ref), clusters, noise, note))


def main():
    print("DBSCAN 邻域搜索对比（eps={}m, min_samples={}，取 3 次最快值）".format(EPS, MIN_SAMPLES))
    print("暴力版理论内存约 24*N^2 字节（N×N 距离矩阵）")
    try:
        from sklearn.cluster import DBSCAN
    except ImportError:
        DBSCAN = None
    try:
        import scipy  # noqa: F401
        has_scipy = True
    except ImportError:
        has_scipy = False
    for n in SIZES:
        xy = make_points(n, seed=n)
        ref, ms = _time(lambda: C.dbscan_labels(xy, EPS, MIN_SAMPLES))
        _row("自实现-暴力版(参考)", n, ref, ms, ref, "内存约 {:.0f} MB".format(24 * n * n / 1e6))
        labels, ms = _time(lambda: C.dbscan_labels_indexed(xy, EPS, MIN_SAMPLES, "grid"))
        _row("自实现-网格索引", n, labels, ms, ref)
        if has_scipy:
            labels, ms = _time(lambda: C.dbscan_labels_indexed(xy, EPS, MIN_SAMPLES, "kdtree"))
            _row("自实现-cKDTree", n, labels, ms, ref)
        else:
            _row("自实现-cKDTree", n, None, 0, ref, "未安装 scipy")
        if DBSCAN is not None:
            labels, ms = _time(lambda: DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit_predict(xy))
            _row("sklearn DBSCAN", n, labels, ms, ref)
        else:
            _row("sklearn DBSCAN", n, None, 0, ref, "未安装 scikit-learn")
        print("-" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
