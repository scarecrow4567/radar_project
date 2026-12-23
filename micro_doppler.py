import os
import sys

import numpy as np
import pandas as pd

import radar_source
import process_data as P
import cluster_analysis as C
from visualize import setup_fonts

EPS = 1.0
MIN_SAMPLES = 3
WINDOW = 5
LIMB_THRESH = 1.5
GAIT_BAND = (0.8, 2.5)
VEHICLE_SPEED = 15.0
RIGID_RATIO = 0.15
HUMAN_RATIO = 0.2
HUMAN_LIMB = 0.3
HUMAN_GAIT = 0.4
GAIT_GATE = 1.2

MOD_BAND = (0.5, 8.0)
STFT_NPERSEG = 32
STFT_NFFT = 64
MIN_TRACK_FRAMES = 8
MAX_SERIES_LEN = 600
PRESENCE_POSITIVE = 0.5
GAIT_Z = 2.8

VEHICLE_CSV = os.path.join("data", "radar_data_vehicle.csv")
HUMAN_CSV = os.path.join("data", "real", "radiocd", "moving_1681309012.4207432.csv")
WALL_CSV = os.path.join("data", "real", "radiocd", "moving_1681230144.2696714.csv")

FEATURE_COLUMNS = ["cluster_id", "track_id", "frame_start", "frame_end", "frames",
                   "track_frames", "point_count", "cx_m", "cy_m", "v_mean", "v_std",
                   "spread_ratio", "limb_frac", "v_p90_p10", "gait_score",
                   "mod_freq_hz", "mod_snr", "range_mean", "range_std",
                   "snr_mean", "snr_std", "z_mean", "pres_frac"]
ML_FEATURES = ["point_count", "frames", "v_mean", "v_std", "spread_ratio", "limb_frac",
               "v_p90_p10", "gait_score", "mod_freq_hz", "mod_snr", "range_mean",
               "range_std", "snr_mean", "snr_std", "z_mean"]


def gait_score(t, x):
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    if t.shape != x.shape or t.ndim != 1:
        raise ValueError("gait_score 需要等长的一维时间戳与数值序列")
    ok = np.isfinite(t) & np.isfinite(x)
    t, x = t[ok], x[ok]
    if len(x) < MIN_TRACK_FRAMES:
        return 0.0
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    ut, inv = np.unique(t, return_inverse=True)
    if len(ut) != len(t):
        x = np.bincount(inv, weights=x) / np.bincount(inv)
        t = ut
    if len(t) < MIN_TRACK_FRAMES:
        return 0.0
    if len(t) > MAX_SERIES_LEN:
        pick = np.linspace(0, len(t) - 1, MAX_SERIES_LEN).astype(int)
        t, x = t[pick], x[pick]
    dt = float(np.median(np.diff(t)))
    if not (dt > 0):
        return 0.0
    basis = np.column_stack([t, np.ones(len(t))])
    r = x - basis @ np.linalg.lstsq(basis, x, rcond=None)[0]
    var = float(np.dot(r, r) / len(r))
    if var <= 1e-12:
        return 0.0
    lo_bin = max(1, int(np.ceil(1.0 / GAIT_BAND[1] / dt - 1e-9)))
    hi_bin = int(np.floor(1.0 / GAIT_BAND[0] / dt + 1e-9))
    if hi_bin - lo_bin < 2:
        return 0.0
    lags = np.rint((t[None, :] - t[:, None]) / dt).astype(np.int64)
    prod = r[:, None] * r[None, :]
    mask = (lags >= 0) & (lags <= hi_bin + 1)
    num = np.bincount(lags[mask], weights=prod[mask], minlength=hi_bin + 2)
    cnt = np.bincount(lags[mask], minlength=hi_bin + 2)
    acf = np.where(cnt > 0, num / np.maximum(cnt, 1) / var, 0.0)
    need = max(3, int(0.3 * np.median(cnt[lo_bin:hi_bin + 1])))
    best = 0.0
    for k in range(lo_bin + 1, hi_bin):
        if cnt[k] < need or cnt[k - 1] < need or cnt[k + 1] < need:
            continue
        if acf[k] < acf[k - 1] or acf[k] < acf[k + 1]:
            continue
        if acf[k] <= acf[k - 1] and acf[k] <= acf[k + 1]:
            continue
        if acf[k] >= GAIT_Z / np.sqrt(min(len(t), cnt[k])):
            best = max(best, float(acf[k]))
    return float(np.clip(best, 0.0, 1.0))


def resample_uniform(t, x, dt=None):
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(t) & np.isfinite(x)
    t, x = t[ok], x[ok]
    if len(t) < 2:
        return None
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    ut, inv = np.unique(t, return_inverse=True)
    if len(ut) != len(t):
        x = np.bincount(inv, weights=x) / np.bincount(inv)
        t = ut
    if len(t) < 2:
        return None
    if dt is None:
        dt = float(np.median(np.diff(t)))
    if not (dt > 0):
        return None
    n = int(np.floor((t[-1] - t[0]) / dt + 1e-9)) + 1
    if n < 2:
        return None
    tu = t[0] + dt * np.arange(n)
    return tu, np.interp(tu, t, x), 1.0 / dt


def _detrend(x):
    n = len(x)
    basis = np.column_stack([np.arange(n, dtype=float), np.ones(n)])
    return x - basis @ np.linalg.lstsq(basis, x, rcond=None)[0]


def doppler_fft(x, fs):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < MIN_TRACK_FRAMES or not (fs > 0):
        return None
    x = _detrend(x)
    win = np.hanning(n)
    if win.sum() <= 0:
        return None
    amp = np.abs(np.fft.rfft(x * win)) * 2.0 / win.sum()
    return np.fft.rfftfreq(n, d=1.0 / fs), amp


def doppler_stft(t, x, nperseg=None, noverlap=None, nfft=STFT_NFFT):
    rs = resample_uniform(t, x)
    if rs is None:
        return None
    tu, xu, fs = rs
    n = len(xu)
    if n < MIN_TRACK_FRAMES:
        return None
    xu = _detrend(xu)
    if nperseg is None:
        nperseg = int(np.clip(n // 3, 8, STFT_NPERSEG))
    nperseg = int(min(nperseg, n))
    if nperseg < 8:
        return None
    if noverlap is None:
        noverlap = int(nperseg * 0.75)
    noverlap = int(min(noverlap, nperseg - 1))
    hop = max(1, nperseg - noverlap)
    nfft = int(max(nfft, nperseg))
    win = np.hanning(nperseg)
    starts = np.arange(0, n - nperseg + 1, hop)
    if len(starts) == 0:
        starts = np.array([0])
    cols = []
    for s in starts:
        seg = xu[s:s + nperseg]
        cols.append(np.abs(np.fft.rfft((seg - seg.mean()) * win, nfft)) * 2.0 / win.sum())
    spec = np.column_stack(cols)
    peak = float(spec.max())
    db = 20.0 * np.log10(spec / peak + 1e-12) if peak > 0 else np.full_like(spec, -240.0)
    return {"times": tu[starts] + (nperseg - 1) / (2.0 * fs),
            "freqs": np.fft.rfftfreq(nfft, d=1.0 / fs),
            "db": db, "fs": fs, "nperseg": nperseg, "hop": hop, "nfft": nfft}


def modulation_features(t, x):
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(t) & np.isfinite(x)
    t, x = t[ok], x[ok]
    if len(t) < MIN_TRACK_FRAMES:
        return 0.0, 0.0
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    dt = float(np.median(np.diff(np.unique(t))))
    res = doppler_fft(x, 1.0 / dt) if dt > 0 else None
    if res is None:
        return 0.0, 0.0
    freqs, amp = res
    band = (freqs >= MOD_BAND[0]) & (freqs <= MOD_BAND[1])
    if not band.any():
        return 0.0, 0.0
    fb, ab = freqs[band], amp[band]
    if float(ab.max()) <= 1e-9 * max(1.0, float(np.max(np.abs(x)))):
        return 0.0, 0.0
    k = int(np.argmax(ab))
    med = float(np.median(ab))
    return float(fb[k]), (float(ab[k] / med) if med > 0 else 0.0)


def link_tracks(feats, gate=GAIT_GATE, window=WINDOW):
    track = np.full(len(feats), -1, dtype=int)
    tracks = []
    for i in feats.sort_values(["frame_start", "cluster_id"]).index.tolist():
        cx = float(feats.at[i, "cx_m"])
        cy = float(feats.at[i, "cy_m"])
        f0 = int(feats.at[i, "frame_start"])
        f1 = int(feats.at[i, "frame_end"])
        best, bd = None, gate
        for tr in tracks:
            if f0 <= tr["frame_end"] or f0 - tr["frame_end"] > window + 1:
                continue
            d = float(np.hypot(cx - tr["cx"], cy - tr["cy"]))
            if d <= bd:
                best, bd = tr, d
        if best is None:
            tracks.append({"id": len(tracks), "cx": cx, "cy": cy, "frame_end": f1})
            track[i] = len(tracks) - 1
        else:
            best.update(cx=cx, cy=cy, frame_end=max(best["frame_end"], f1))
            track[i] = best["id"]
    return track


def track_series(df, feats, gate=GAIT_GATE):
    out = {}
    if len(feats) == 0 or len(df) == 0:
        return out
    xy = C.xy_of(df)
    fid = df["frame_id"].to_numpy()
    cid = df["cluster_id"].to_numpy()
    ts = df["timestamp"].to_numpy(dtype=float)
    dop = df["doppler"].to_numpy(dtype=float)
    taken = np.zeros(len(df), dtype=bool)
    for tid, grp in feats.groupby("track_id"):
        parts = []
        for _, m in grp.iterrows():
            sel = np.flatnonzero((fid >= m["frame_start"]) & (fid <= m["frame_end"]) & ~taken)
            if len(sel) == 0:
                continue
            own = cid[sel] == m["cluster_id"]
            d = np.sqrt(((xy[sel] - np.array([m["cx_m"], m["cy_m"]])) ** 2).sum(axis=1))
            hit = sel[own | (d <= gate)]
            taken[hit] = True
            parts.append(hit)
        if not parts:
            out[int(tid)] = None
            continue
        idx = np.concatenate(parts)
        out[int(tid)] = pd.DataFrame({"t": ts[idx], "v": dop[idx]}).groupby("t")["v"].mean().sort_index()
    return out


def _cluster_table(df):
    cols = [c for c in FEATURE_COLUMNS if c not in ("track_id", "track_frames", "gait_score",
                                                    "mod_freq_hz", "mod_snr")]
    if "cluster_id" not in df.columns or len(df) == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    rows = []
    has_snr = "snr" in df.columns
    has_z = "z_m" in df.columns
    has_pres = "presence" in df.columns
    for cid, sub in df[df["cluster_id"] >= 0].groupby("cluster_id"):
        if len(sub) < 4:
            continue
        v = sub["doppler"].to_numpy(dtype=float)
        v_mean = float(v.mean())
        v_std = float(v.std())
        med = float(np.median(v))
        xy = C.xy_of(sub)
        p10, p90 = np.percentile(v, [10, 90])
        rows.append({
            "cluster_id": int(cid),
            "frame_start": int(sub["frame_id"].min()),
            "frame_end": int(sub["frame_id"].max()),
            "frames": int(sub["frame_id"].nunique()),
            "point_count": int(len(sub)),
            "cx_m": round(float(xy[:, 0].mean()), 3),
            "cy_m": round(float(xy[:, 1].mean()), 3),
            "v_mean": round(v_mean, 2),
            "v_std": round(v_std, 2),
            "spread_ratio": round(v_std / (abs(v_mean) + 0.5), 3),
            "limb_frac": round(float((np.abs(v - med) > LIMB_THRESH).mean()), 3),
            "v_p90_p10": round(float(p90 - p10), 2),
            "range_mean": round(float(sub["range"].mean()), 2),
            "range_std": round(float(sub["range"].std(ddof=0)), 2),
            "snr_mean": round(float(sub["snr"].mean()), 2) if has_snr else float("nan"),
            "snr_std": round(float(sub["snr"].std(ddof=0)), 2) if has_snr else float("nan"),
            "z_mean": round(float(sub["z_m"].mean()), 2) if has_z else float("nan"),
            "pres_frac": round(float(sub["presence"].mean()), 3) if has_pres else float("nan"),
        })
    return pd.DataFrame(rows, columns=cols)


def _build(df, gate=GAIT_GATE, window=WINDOW):
    feats = _cluster_table(df)
    series = {}
    if len(feats) == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS), series
    feats["track_id"] = link_tracks(feats, gate=gate, window=window)
    series = track_series(df, feats, gate=gate)
    gait, mfreq, msnr, tframes = [], [], [], []
    for tid in feats["track_id"]:
        s = series.get(int(tid))
        if s is None or len(s) < MIN_TRACK_FRAMES:
            gait.append(0.0)
            mfreq.append(0.0)
            msnr.append(0.0)
            tframes.append(0 if s is None else int(len(s)))
            continue
        t = s.index.to_numpy(dtype=float)
        x = s.to_numpy(dtype=float)
        gait.append(round(gait_score(t, x), 3))
        f, r = modulation_features(t, x)
        mfreq.append(round(f, 3))
        msnr.append(round(r, 2))
        tframes.append(int(len(s)))
    feats["track_frames"] = tframes
    feats["gait_score"] = gait
    feats["mod_freq_hz"] = mfreq
    feats["mod_snr"] = msnr
    return feats[FEATURE_COLUMNS], series


def cluster_features(df, gate=GAIT_GATE, window=WINDOW):
    return _build(df, gate=gate, window=window)[0]


def classify(row):
    speed = abs(row["v_mean"])
    if speed < 0.5:
        return "静态其他", "主体速度≈0"
    if row["spread_ratio"] < RIGID_RATIO and speed >= VEHICLE_SPEED:
        return "车", "刚体窄带(ratio={})+高速{}km/h".format(row["spread_ratio"], row["v_mean"])
    if (row["spread_ratio"] >= HUMAN_RATIO or row["limb_frac"] >= HUMAN_LIMB
            or row["gait_score"] >= HUMAN_GAIT):
        return "人", "宽带ratio={}/肢体{}/步频{}".format(
            row["spread_ratio"], row["limb_frac"], row["gait_score"])
    return "未知", "特征不满足人/车判据"


def classification_metrics(y_true, y_pred, labels=None):
    y_true = list(y_true)
    y_pred = list(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("真实标签与预测标签长度不一致：{} vs {}".format(len(y_true), len(y_pred)))
    labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    total = int(cm.sum())
    per = {}
    for i, lab in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[lab] = {"precision": round(prec, 4), "recall": round(rec, 4),
                    "f1": round(f1, 4), "support": int(cm[i, :].sum())}
    used = [lab for lab in labels if per[lab]["support"] > 0]
    macro = {k: (round(float(np.mean([per[lab][k] for lab in used])), 4) if used else 0.0)
             for k in ("precision", "recall", "f1")}
    return {"accuracy": round(float(np.trace(cm) / total), 4) if total else 0.0,
            "macro": macro, "per_class": per, "n": total,
            "confusion": pd.DataFrame(cm, index=labels, columns=labels)}


def print_metrics(title, m):
    print("\n{}".format(title))
    print("  样本数={}  准确率={:.3f}  宏平均 P/R/F1={:.3f}/{:.3f}/{:.3f}".format(
        m["n"], m["accuracy"], m["macro"]["precision"], m["macro"]["recall"], m["macro"]["f1"]))
    for lab, v in m["per_class"].items():
        print("  {:<10s} P={:.3f} R={:.3f} F1={:.3f} 支持数={}".format(
            str(lab), v["precision"], v["recall"], v["f1"], v["support"]))
    print("  混淆矩阵（行=真实，列=预测）：")
    print(m["confusion"].to_string())


def plot_spectrogram(df, imgs_dir="imgs", tag=""):
    import matplotlib.pyplot as plt
    setup_fonts()
    fig, ax = plt.subplots(figsize=(11, 5), dpi=150, layout="constrained")
    mov = df[df["doppler"].abs() > 0.05] if len(df) else df
    if len(mov):
        h = ax.hist2d(mov["timestamp"], mov["doppler"], bins=[60, 40], cmap="viridis", cmin=1)
        fig.colorbar(h[3], ax=ax, label="点数")
    else:
        ax.text(0.5, 0.5, "无运动点可绘制", ha="center", va="center", fontsize=13, color="gray")
        ax.set_axis_off()
    ax.set_title("时间–速度点密度图（非 STFT，仅统计每个时间-速度格内的点数）{}".format(tag), fontsize=13)
    ax.set_xlabel("时间 t (s)", fontsize=11)
    ax.set_ylabel("速度 Doppler (km/h)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.3)
    os.makedirs(imgs_dir, exist_ok=True)
    path = os.path.join(imgs_dir, "micro_doppler{}.png".format(tag))
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_stft(t, x, path, title):
    import matplotlib.pyplot as plt
    setup_fonts()
    st = doppler_stft(t, x)
    fig, ax = plt.subplots(figsize=(11, 5), dpi=150, layout="constrained")
    if st is None:
        ax.text(0.5, 0.5, "时间序列不足，无法计算 STFT（需 ≥ {} 帧）".format(MIN_TRACK_FRAMES),
                ha="center", va="center", fontsize=13, color="gray")
        ax.set_axis_off()
    else:
        mesh = ax.pcolormesh(st["times"], st["freqs"], st["db"], shading="auto",
                             cmap="viridis", vmin=-60.0, vmax=0.0)
        fig.colorbar(mesh, ax=ax, label="归一化幅度 (dB)")
        for hz in GAIT_BAND:
            ax.axhline(hz, color="white", linestyle="--", linewidth=0.8, alpha=0.8)
        ax.set_ylim(0.0, min(MOD_BAND[1], float(st["freqs"][-1])))
        ax.set_xlabel("时间 t (s)", fontsize=11)
        ax.set_ylabel("调制频率 (Hz)", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.set_title("{}（STFT，窗长 {} 点，步进 {} 点）".format(title, st["nperseg"], st["hop"]), fontsize=13)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _stft_path(df, feats, series, imgs_dir, tag):
    path = os.path.join(imgs_dir, "micro_stft{}.png".format(tag))
    best, best_n = None, 0
    for tid, s in series.items():
        if s is not None and len(s) > best_n:
            best, best_n = tid, len(s)
    if best is None or best_n < MIN_TRACK_FRAMES:
        return plot_stft([], [], path, "微多普勒 STFT 时频图")
    s = series[best]
    return plot_stft(s.index.to_numpy(dtype=float), s.to_numpy(dtype=float), path,
                     "轨迹{}（{}帧）平均速度的 STFT 微多普勒时频图".format(best, best_n))


def analyze(df, tag="", imgs_dir="imgs", out_dir="output", cluster=True, cancel=None):
    if cancel is not None and cancel():
        raise P.PipelineCancelled("任务已取消")
    if cluster and "cluster_id" not in df.columns:
        df = C.add_cluster_labels(df, eps=EPS, min_samples=MIN_SAMPLES, window=WINDOW)
    feats, series = _build(df)
    if len(feats):
        labels = feats.apply(classify, axis=1, result_type="expand")
        feats["类别"] = labels[0]
        feats["依据"] = labels[1]
    else:
        feats["类别"] = pd.Series([], dtype=str)
        feats["依据"] = pd.Series([], dtype=str)
    if cancel is not None and cancel():
        raise P.PipelineCancelled("任务已取消")
    path = plot_spectrogram(df, imgs_dir=imgs_dir, tag=tag)
    stft_path = _stft_path(df, feats, series, imgs_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "micro_features{}.csv".format(tag))
    feats.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return feats, [path, stft_path], csv_path


def load_named(name):
    if name == "sim_vehicle":
        if not os.path.exists(VEHICLE_CSV):
            raise FileNotFoundError("先运行 python gen_data.py vehicle 生成车辆场景")
        df, meta = radar_source.load_sim(VEHICLE_CSV)
        return df, "_vehicle", meta["has_label"]
    if name == "radiocd_wall":
        df, meta = radar_source.load_radiocd(WALL_CSV)
        return df, "_wall", meta["has_label"]
    if name == "sim":
        df, meta = radar_source.load_sim(os.path.join("data", "radar_data.csv"))
        return df, "", meta["has_label"]
    df, meta = radar_source.load_radiocd(HUMAN_CSV)
    return df, "_radiocd", meta["has_label"]


def load_scene(name):
    df, tag, has_label = load_named(name)
    subset = None if has_label else radar_source.CORE_COLUMNS
    df = P.clean_df(df, subset=subset, verbose=False)
    df, _ = P.filter_clutter(df, verbose=False)
    df = C.add_cluster_labels(df, eps=EPS, min_samples=MIN_SAMPLES, window=WINDOW)
    return df, tag


def run(name="radiocd", verbose=True):
    df, tag = load_scene(name)
    feats, paths, csv_path = analyze(df, tag=tag)
    if verbose:
        print("【微多普勒分类】{}：{} 簇".format(name, len(feats)))
        if len(feats):
            print(feats[["cluster_id", "track_id", "point_count", "v_mean", "v_std",
                         "spread_ratio", "limb_frac", "gait_score", "mod_freq_hz",
                         "mod_snr", "类别"]].to_string(index=False))
            print("类别统计：", feats["类别"].value_counts().to_dict())
        print("已保存点密度图：{}".format(paths[0]))
        print("已保存 STFT 时频图：{}".format(paths[1]))
        print("已保存特征表：{}".format(csv_path))
    return feats, paths, csv_path


def synth_dataset(n_person=10, n_vehicle=10, n_static=6, seed=7, fs=10.0, frames=30):
    rows = []
    kinds = ["人"] * n_person + ["车"] * n_vehicle + ["静态其他"] * n_static
    for k, kind in enumerate(kinds):
        rng = np.random.default_rng(seed + k)
        f0 = k * (frames + WINDOW)
        if kind == "人":
            base_r, az = rng.uniform(2.5, 6.0), rng.uniform(-25, 25)
            speed, gait_hz, amp = rng.uniform(2.5, 6.0), rng.uniform(1.4, 2.0), rng.uniform(3.0, 5.0)
            groups = [(3, 0.0, 0.05, 0.15), (2, amp, 0.10, 0.0)]
        elif kind == "车":
            base_r, az = rng.uniform(25.0, 60.0), rng.uniform(-10, 10)
            speed, gait_hz, amp = rng.uniform(20.0, 38.0), 0.0, 0.0
            groups = [(4, 0.0, 0.40, 0.20)]
        else:
            base_r, az = rng.uniform(3.0, 8.0), rng.uniform(-30, 30)
            speed, gait_hz, amp = 0.0, 0.0, 0.0
            groups = [(3, 0.0, 0.08, 0.03)]
        sign = -1.0 if kind != "静态其他" else 1.0
        for f in range(frames):
            t = f / fs
            for n_pts, a, r_sigma, v_sigma in groups:
                for q in range(n_pts):
                    v = sign * speed + rng.normal(0, v_sigma)
                    if a:
                        v += a * np.sin(2 * np.pi * gait_hz * t + q)
                    rows.append({"frame_id": f0 + f, "timestamp": round((f0 + f) / fs, 3),
                                 "range": round(base_r + rng.normal(0, r_sigma), 3),
                                 "doppler": round(v, 3),
                                 "azimuth": round(az + rng.normal(0, 1.0), 3),
                                 "snr": round(rng.normal(20.0, 2.0), 2),
                                 "is_anomaly": 0, "truth": kind})
    return pd.DataFrame(rows)


def _truth_by_cluster(df):
    sub = df[df["cluster_id"] >= 0]
    return sub.groupby("cluster_id")["truth"].agg(lambda s: s.value_counts().index[0])


def evaluate_synthetic(seed=7, n_person=10, n_vehicle=10, n_static=6):
    df = synth_dataset(n_person=n_person, n_vehicle=n_vehicle, n_static=n_static, seed=seed)
    df = C.add_cluster_labels(df, eps=EPS, min_samples=MIN_SAMPLES, window=WINDOW)
    feats = cluster_features(df)
    feats["truth"] = feats["cluster_id"].map(_truth_by_cluster(df))
    feats["pred"] = feats.apply(lambda r: classify(r)[0], axis=1)
    m = classification_metrics(feats["truth"], feats["pred"], labels=["人", "车", "静态其他"])
    print("\n【合成数据评估】{} 个合成目标（人 {} / 车 {} / 静态 {}），{} 簇，规则基线".format(
        n_person + n_vehicle + n_static, n_person, n_vehicle, n_static, len(feats)))
    print_metrics("合成数据：规则基线（人/车/静态其他）", m)
    return m


def evaluate_real():
    tables = []
    for name, path in (("radiocd", HUMAN_CSV), ("radiocd_wall", WALL_CSV)):
        if not os.path.exists(path):
            print("[SKIP] 真实数据不存在：{}".format(path))
            continue
        df, _ = load_scene(name)
        feats = cluster_features(df)
        feats["scene"] = name
        tables.append(feats)
    if not tables:
        print("未找到 RadIOCD 数据，跳过真实数据评估")
        return None
    feats = pd.concat(tables, ignore_index=True)
    feats = feats[feats["pres_frac"].notna()].reset_index(drop=True)
    pos = "感兴趣物体"
    neg = "背景噪声"
    y = np.where(feats["pres_frac"] >= PRESENCE_POSITIVE, pos, neg)
    rule = np.where(feats.apply(lambda r: classify(r)[0], axis=1) == "人", pos, neg)
    print("\n【真实数据评估】RadIOCD：{} 簇（{} {} / {} {}）".format(
        len(feats), int((y == pos).sum()), pos, int((y == neg).sum()), neg))
    print("说明：数据集里目标是静态物体，没有车辆也没有行走人体；把规则分类的“人”当作“感兴趣物体”"
          "只是对照，属于域不匹配，数值不能说明人/车分类效果。")
    m_rule = classification_metrics(y, rule, labels=[pos, neg])
    print_metrics("真实数据：规则基线（域不匹配对照）", m_rule)
    out = {"rule": m_rule}
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("[SKIP] 未安装 scikit-learn，跳过逻辑回归对照（python -m pip install scikit-learn）")
        return out
    cols = [c for c in ML_FEATURES
            if feats[c].notna().any() and feats[c].nunique(dropna=True) > 1]
    X = feats[cols].to_numpy(dtype=float)
    yb = (y == pos).astype(int)
    if min(int(yb.sum()), int(len(yb) - yb.sum())) < 5:
        print("[SKIP] 正/负样本不足 5 个，跳过逻辑回归")
        return out
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    pred = cross_val_predict(pipe, X, yb, cv=cv)
    m_cv = classification_metrics(np.where(yb == 1, pos, neg), np.where(pred == 1, pos, neg),
                                  labels=[pos, neg])
    print_metrics("真实数据：逻辑回归 5 折分层交叉验证（{} 簇，{} 维特征，初步结果）".format(
        len(feats), len(cols)), m_cv)
    out["logreg_cv"] = m_cv
    scenes = feats["scene"].to_numpy()
    for a, b in (("radiocd", "radiocd_wall"), ("radiocd_wall", "radiocd")):
        tr, te = scenes == a, scenes == b
        if tr.sum() < 10 or te.sum() < 10 or len(set(yb[tr])) < 2:
            continue
        pipe.fit(X[tr], yb[tr])
        p = pipe.predict(X[te])
        m = classification_metrics(np.where(yb[te] == 1, pos, neg), np.where(p == 1, pos, neg),
                                   labels=[pos, neg])
        print_metrics("真实数据：跨场景 {} 训练 -> {} 测试（{} 簇）".format(a, b, int(te.sum())), m)
        out["cross_{}_{}".format(a, b)] = m
    return out


def selftest():
    df = synth_dataset(n_person=2, n_vehicle=2, n_static=1)
    df = C.add_cluster_labels(df, eps=EPS, min_samples=MIN_SAMPLES, window=WINDOW)
    feats = cluster_features(df)
    labs = feats.apply(classify, axis=1, result_type="expand")[0]
    ok_h = bool((labs == "人").any())
    ok_v = bool((labs == "车").any())
    print("【微多普勒自检】人簇={} 车簇={} -> {}".format(
        ok_h, ok_v, "通过" if ok_h and ok_v else "失败"))
    return ok_h and ok_v


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(0 if selftest() else 1)
    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        evaluate_synthetic()
        evaluate_real()
        sys.exit(0)
    run(sys.argv[1] if len(sys.argv) > 1 else "radiocd")
