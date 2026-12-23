import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle

from process_data import run_analysis, CSV_PATH
from cluster_analysis import xy_of, frame_blocks

IMGS_DIR = "imgs"
CJK_CANDIDATES = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                  "WenQuanYi Micro Hei", "PingFang SC", "Arial Unicode MS"]
_FONT_READY = False


def setup_fonts():
    global _FONT_READY
    if not _FONT_READY:
        names = {f.name for f in font_manager.fontManager.ttflist}
        chosen = [n for n in CJK_CANDIDATES if n in names]
        plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        _FONT_READY = True
    return plt.rcParams["font.sans-serif"]


def _need(df, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError("绘图缺少必需列：{}".format("、".join(missing)))
    return missing


def _blank(ax, text):
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=13, color="gray")
    ax.set_axis_off()


def _save(fig, imgs_dir, name):
    os.makedirs(imgs_dir, exist_ok=True)
    path = os.path.join(imgs_dir, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def _split_marks(df):
    is_ab = df["is_abnormal"] == 1
    if "abnormal_type" in df.columns:
        text = df["abnormal_type"].astype(str)
        thr = text.str.contains("超限", na=False)
        stat = text.str.contains("统计", na=False)
    else:
        thr, stat = is_ab, df.index == -1
    noise = df["is_noise"] == 1 if "is_noise" in df.columns else df.index == -1
    return {
        "正常点": df[~is_ab & ~noise],
        "空间孤立点": df[~is_ab & noise],
        "阈值异常（含3σ同时命中）": df[is_ab & thr],
        "仅统计异常(3σ)": df[is_ab & stat & ~thr],
    }


def plot_range_doppler(df, imgs_dir=IMGS_DIR, tag=""):
    setup_fonts()
    _need(df, ["range", "doppler", "is_abnormal"])
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150, layout="constrained")
    if len(df) == 0:
        _blank(ax, "无数据可绘制（清洗后点数为 0）")
        ax.set_title("Range-Doppler 距离-速度二维散点图", fontsize=14)
        return _save(fig, imgs_dir, "range_doppler{}.png".format(tag))
    parts = _split_marks(df)
    style = {
        "正常点": dict(c="tab:blue", marker="o", s=18, alpha=0.55),
        "空间孤立点": dict(c="gray", marker="+", s=70, linewidths=1.5),
        "阈值异常（含3σ同时命中）": dict(c="red", marker="x", s=90, linewidths=2.0),
        "仅统计异常(3σ)": dict(c="darkorange", marker="^", s=70, linewidths=1.0),
    }
    for name, sub in parts.items():
        if len(sub):
            ax.scatter(sub["range"], sub["doppler"], label="{}（{}）".format(name, len(sub)),
                       **style[name])
    ax.set_title("Range-Doppler 距离-速度散点图（共 {} 点，异常 {}）".format(
        len(df), int((df["is_abnormal"] == 1).sum())), fontsize=14)
    ax.set_xlabel("距离 Range (m)", fontsize=11)
    ax.set_ylabel("速度 Doppler (km/h)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=9, framealpha=0.9)
    return _save(fig, imgs_dir, "range_doppler{}.png".format(tag))


def plot_frame_anomaly_count(df, imgs_dir=IMGS_DIR, tag=""):
    setup_fonts()
    _need(df, ["frame_id", "is_abnormal"])
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150, layout="constrained")
    if len(df) == 0:
        _blank(ax, "无数据可绘制（清洗后点数为 0）")
        ax.set_title("单帧异常点数量折线图", fontsize=14)
        return _save(fig, imgs_dir, "frame_anomaly_count{}.png".format(tag))
    counts = df.groupby("frame_id")["is_abnormal"].sum().sort_index()
    ax.plot(counts.index, counts.values, color="tab:red", marker="o", markersize=4,
            linewidth=1.2, label="异常点数量")
    mean = float(counts.mean())
    ax.axhline(mean, color="tab:blue", linestyle="--", linewidth=1.0,
               label="全帧平均 {:.2f}".format(mean))
    top = int(counts.idxmax())
    ax.annotate("帧{}：{} 个".format(top, int(counts.max())), (top, counts.max()),
                textcoords="offset points", xytext=(8, 6), fontsize=10, color="tab:red")
    ax.set_title("单帧异常点数量（共 {} 帧，异常帧 {} 个）".format(
        len(counts), int((counts > 0).sum())), fontsize=14)
    ax.set_xlabel("帧号 frame_id", fontsize=11)
    ax.set_ylabel("异常点数量", fontsize=11)
    ax.set_ylim(bottom=-0.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9)
    return _save(fig, imgs_dir, "frame_anomaly_count{}.png".format(tag))


def plot_xy_clusters(df, imgs_dir=IMGS_DIR, tag="", eps=1.0, window=5):
    setup_fonts()
    _need(df, ["frame_id"])
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150, layout="constrained")
    title = "X-Y 俯视聚类图（DBSCAN eps={}m，window={}帧）".format(eps, window)
    if len(df) == 0 or "cluster_id" not in df.columns:
        _blank(ax, "无聚类结果可绘制" if len(df) else "无数据可绘制（清洗后点数为 0）")
        ax.set_title(title, fontsize=13)
        return _save(fig, imgs_dir, "xy_clusters{}.png".format(tag))
    blocks = frame_blocks(df, window)
    best = max(blocks, key=lambda b: int(df["frame_id"].isin(b).sum()))
    sub = df[df["frame_id"].isin(best)]
    xy = xy_of(sub)
    lab = sub["cluster_id"].to_numpy()
    ids = sorted(set(lab[lab >= 0]))
    cmap = plt.get_cmap("tab10")
    show_legend = len(ids) <= 12
    for cid in ids:
        m = lab == cid
        cx, cy = xy[m].mean(axis=0)
        ax.scatter(xy[m, 0], xy[m, 1], color=cmap(cid % 10), s=55,
                   label="簇{}（{}点）".format(cid, int(m.sum())) if show_legend else None)
        ax.add_patch(Circle((cx, cy), eps, fill=False, linestyle=":", linewidth=1.0,
                            edgecolor=cmap(cid % 10), alpha=0.6))
        ax.annotate(str(cid), (cx, cy), fontsize=12, weight="bold", ha="center", va="center")
    m = lab == -1
    if m.any():
        ax.scatter(xy[m, 0], xy[m, 1], c="gray", marker="x", s=80, linewidths=2.0,
                   label="空间孤立点（{}）".format(int(m.sum())))
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_title("帧{}-{} {}：{} 簇 / {} 孤立点".format(
        min(best), max(best), title, len(ids), int(m.sum())), fontsize=12)
    ax.set_xlabel("X (m)", fontsize=11)
    ax.set_ylabel("Y (m，雷达正前方)", fontsize=11)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--", alpha=0.4)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=8, framealpha=0.9)
    return _save(fig, imgs_dir, "xy_clusters{}.png".format(tag))


def run_visualization(df=None, imgs_dir=IMGS_DIR, csv_path=CSV_PATH, verbose=True, tag=""):
    if df is None:
        result = run_analysis(csv_path, verbose=False)
        df = result["df"]
    path1 = plot_range_doppler(df, imgs_dir, tag)
    path2 = plot_frame_anomaly_count(df, imgs_dir, tag)
    if verbose:
        print("已保存图片：{}".format(path1))
        print("已保存图片：{}".format(path2))
    return [path1, path2]


if __name__ == "__main__":
    run_visualization()
