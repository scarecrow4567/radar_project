import os
import sys
import numpy as np
import pandas as pd

import radar_source
import process_data as P
import cluster_analysis as C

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

VEHICLE_CSV = os.path.join("data", "radar_data_vehicle.csv")
HUMAN_CSV = os.path.join("data", "real", "radiocd", "moving_1681309012.4207432.csv")
WALL_CSV = os.path.join("data", "real", "radiocd", "moving_1681230144.2696714.csv")
GAIT_GATE = 1.2


def gait_score(series, fs):
    x = np.asarray(series, dtype=float)
    if len(x) < 8 or fs <= 0:
        return 0.0
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 0:
        return 0.0
    ac = np.correlate(x, x, mode="full")[len(x) - 1:] / denom
    lo = max(1, int(fs / GAIT_BAND[1]))
    hi = min(len(ac) - 1, int(fs / GAIT_BAND[0]))
    if hi <= lo:
        return 0.0
    return float(np.clip(ac[lo:hi + 1].max(), 0.0, 1.0))


def cluster_features(df):
    rows = []
    clustered = df[df["cluster_id"] >= 0]
    for cid, sub in clustered.groupby("cluster_id"):
        if len(sub) < 4:
            continue
        v = sub["doppler"].to_numpy(float)
        v_mean = float(v.mean())
        v_std = float(v.std())
        med = float(np.median(v))
        limb = float((np.abs(v - med) > LIMB_THRESH).mean())
        per_frame = sub.groupby("frame_id")["doppler"].mean()
        cxy = C.xy_of(sub).mean(axis=0)
        allxy = C.xy_of(df)
        gate = np.sqrt(((allxy - cxy) ** 2).sum(axis=1)) <= GAIT_GATE
        gated = df[gate]
        if len(gated) >= 8:
            per_frame = gated.groupby("frame_id")["doppler"].mean()
            ts = np.sort(gated["timestamp"].unique())
        else:
            ts = np.sort(sub["timestamp"].unique())
        fs = 1.0 / float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0
        rows.append({
            "cluster_id": int(cid),
            "frame_start": int(sub["frame_id"].min()),
            "frame_end": int(sub["frame_id"].max()),
            "point_count": int(len(sub)),
            "v_mean": round(v_mean, 2),
            "v_std": round(v_std, 2),
            "spread_ratio": round(v_std / (abs(v_mean) + 0.5), 3),
            "limb_frac": round(limb, 3),
            "gait_score": round(gait_score(per_frame.to_numpy(), fs), 3),
        })
    return pd.DataFrame(rows)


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


def plot_spectrogram(df, imgs_dir="imgs", tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    mov = df[df["doppler"].abs() > 0.05]
    fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
    if len(mov):
        h = ax.hist2d(mov["timestamp"], mov["doppler"], bins=[60, 40],
                      cmap="viridis", cmin=1)
        fig.colorbar(h[3], ax=ax, label="点数")
    ax.set_title("微多普勒时频图（时间×速度）{}".format(tag), fontsize=14)
    ax.set_xlabel("时间 t (s)", fontsize=11)
    ax.set_ylabel("速度 Doppler (km/h)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    os.makedirs(imgs_dir, exist_ok=True)
    path = os.path.join(imgs_dir, "micro_doppler{}.png".format(tag))
    fig.savefig(path)
    plt.close(fig)
    return path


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


def run(name="radiocd", verbose=True):
    df, tag, has_label = load_named(name)
    subset = None if has_label else radar_source.CORE_COLUMNS
    df = P.clean_df(df, subset=subset, verbose=False)
    df, _ = P.filter_clutter(df, verbose=False)
    df = C.add_cluster_labels(df, eps=EPS, min_samples=MIN_SAMPLES, window=WINDOW)
    feats = cluster_features(df)
    if len(feats):
        labels = feats.apply(classify, axis=1, result_type="expand")
        feats["类别"] = labels[0]
        feats["依据"] = labels[1]
    else:
        feats["类别"] = []
        feats["依据"] = []
    path = plot_spectrogram(df, tag=tag)
    os.makedirs("output", exist_ok=True)
    csv_path = os.path.join("output", "micro_features{}.csv".format(tag))
    feats.to_csv(csv_path, index=False, encoding="utf-8-sig")
    if verbose:
        print("【微多普勒分类】{}：{} 簇".format(name, len(feats)))
        if len(feats):
            print(feats[["cluster_id", "point_count", "v_mean", "v_std",
                         "spread_ratio", "limb_frac", "gait_score", "类别"]].to_string(index=False))
            print("类别统计：", feats["类别"].value_counts().to_dict())
        print("已保存时频图：{}".format(path))
        print("已保存特征表：{}".format(csv_path))
    return feats, path


def selftest():
    rng = np.random.default_rng(7)
    rows = []
    fs = 20.0
    for f in range(40):
        t = f / fs
        for k in range(3):
            rows.append({"frame_id": f, "timestamp": t, "range": 3.0 + rng.normal(0, 0.05),
                         "doppler": -5.0, "azimuth": rng.normal(0, 1), "snr": 20.0,
                         "is_anomaly": 0})
        for k in range(2):
            rows.append({"frame_id": f, "timestamp": t, "range": 3.0 + rng.normal(0, 0.1),
                         "doppler": -5.0 + 4.0 * np.sin(2 * np.pi * 1.8 * t + k),
                         "azimuth": rng.normal(0, 2), "snr": 15.0, "is_anomaly": 0})
        for k in range(4):
            rows.append({"frame_id": f, "timestamp": t, "range": 40.0 + rng.normal(0, 0.2),
                         "doppler": 36.0 + rng.normal(0, 0.2), "azimuth": 8.0 + rng.normal(0, 0.5),
                         "snr": 22.0, "is_anomaly": 0})
    df = pd.DataFrame(rows)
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
    run(sys.argv[1] if len(sys.argv) > 1 else "radiocd")