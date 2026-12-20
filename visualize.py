import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from process_data import run_analysis, CSV_PATH
from cluster_analysis import xy_of

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

IMGS_DIR = "imgs"


def plot_range_doppler(df, imgs_dir=IMGS_DIR, tag=""):
    normal = df[df["is_abnormal"] == 0]
    abnormal = df[df["is_abnormal"] == 1]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.scatter(normal["range"], normal["doppler"],
               c="blue", marker="o", s=18, alpha=0.6, label="正常点")
    ax.scatter(abnormal["range"], abnormal["doppler"],
               c="red", marker="x", s=90, linewidths=2.0, label="异常点")

    ax.set_title("Range-Doppler 距离-速度二维散点图", fontsize=14)
    ax.set_xlabel("距离 Range (m)", fontsize=11)
    ax.set_ylabel("速度 Doppler (km/h)", fontsize=11)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    save_path = os.path.join(imgs_dir, "range_doppler{}.png".format(tag))
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def plot_frame_anomaly_count(df, imgs_dir=IMGS_DIR, tag=""):
    counts = df.groupby("frame_id")["is_abnormal"].sum()

    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    ax.plot(counts.index, counts.values,
            color="tab:red", marker="o", markersize=4, linewidth=1.2,
            label="异常点数量")

    ax.set_title("单帧异常点数量折线图", fontsize=14)
    ax.set_xlabel("帧号 frame_id", fontsize=11)
    ax.set_ylabel("异常点数量", fontsize=11)
    ax.set_ylim(bottom=-0.5)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=10)

    fig.tight_layout()
    save_path = os.path.join(imgs_dir, "frame_anomaly_count{}.png".format(tag))
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def plot_xy_clusters(df, imgs_dir=IMGS_DIR, tag="", eps=1.0, window=5):
    from cluster_analysis import frame_blocks
    blocks = frame_blocks(df, window)
    best = max(blocks, key=lambda b: int(df["frame_id"].isin(b).sum()))
    sub = df[df["frame_id"].isin(best)]
    xy = xy_of(sub)
    lab = sub["cluster_id"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    cmap = plt.get_cmap("tab10")
    for cid in sorted(set(lab[lab >= 0])):
        m = lab == cid
        ax.scatter(xy[m, 0], xy[m, 1], color=cmap(cid % 10), s=60,
                   label="簇{}".format(cid))
        cx, cy = xy[m].mean(axis=0)
        ax.annotate(str(cid), (cx, cy), fontsize=13, weight="bold",
                    ha="center", va="center")
    m = lab == -1
    if m.any():
        ax.scatter(xy[m, 0], xy[m, 1], c="gray", marker="x", s=80,
                   linewidths=2.0, label="空间孤立点")
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_title("帧{}-{} X-Y 俯视聚类图（DBSCAN eps={}m，window={}帧）".format(
        min(best), max(best), eps, window), fontsize=13)
    ax.set_xlabel("X (m)", fontsize=11)
    ax.set_ylabel("Y (m，雷达正前方)", fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    save_path = os.path.join(imgs_dir, "xy_clusters{}.png".format(tag))
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def run_visualization(df=None, imgs_dir=IMGS_DIR, csv_path=CSV_PATH, verbose=True, tag=""):
    if df is None:
        result = run_analysis(csv_path, verbose=False)
        df = result["df"]
    os.makedirs(imgs_dir, exist_ok=True)
    path1 = plot_range_doppler(df, imgs_dir, tag)
    path2 = plot_frame_anomaly_count(df, imgs_dir, tag)
    if verbose:
        print("已保存图片：{}".format(path1))
        print("已保存图片：{}".format(path2))
    return [path1, path2]


if __name__ == "__main__":
    run_visualization()