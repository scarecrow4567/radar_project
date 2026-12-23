import os
import sys
from datetime import datetime

import pandas as pd

from process_data import (
    PipelineCancelled,
    clean_df,
    filter_clutter,
    global_stats,
    frame_stats,
    detect_all,
    print_anomaly_report,
    export_clean_csv,
)
from visualize import plot_range_doppler, plot_frame_anomaly_count, plot_xy_clusters
import radar_source
import cluster_analysis

CONFIG = {
    "csv_path": os.path.join("data", "radar_data.csv"),
    "imgs_dir": "imgs",
    "output_dir": "output",
    "excel_name": "radar_report.xlsx",
    "scene": "auto",
    "scene_profiles": {
        "vehicle": {
            "range":   (0.5, 120.0),
            "doppler": (-40.0, 40.0),
            "azimuth": (-60.0, 60.0),
            "snr":     (5.0, 30.0),
        },
        "indoor": {
            "range":   (0.15, 20.0),
            "doppler": (-20.0, 20.0),
            "azimuth": (-90.0, 90.0),
            "snr":     (5.0, 45.0),
        },
    },
    "clutter": {
        "enable_real": True,
        "min_range": 0.15,
        "remove_static": True,
        "static_eps": 0.01,
    },
    "cluster": dict(cluster_analysis.DEFAULT_CLUSTER, enable_real=True, method="grid"),
    "sigma_mode": "global",
    "sigma_k": 3,
    "source": "sim",
    "real_csv": os.path.join("data", "real", "radiocd",
                             "moving_1681309012.4207432.csv"),
    "ti_replay": "",
    "ti_port": "COM3",
    "ti_baud": 921600,
    "ti_frames": 200,
    "ti_timeout": 15,
}

STEPS = 5


def default_tag(source):
    return "" if source == "sim" else "_{}".format(source)


def _step(progress, cancel, index, text):
    if cancel is not None and cancel():
        raise PipelineCancelled("任务已取消")
    if progress is not None:
        progress(index, STEPS, text)
    print("\n[{}/{}] {} ...".format(index, STEPS, text))


def build_overview_sheet(gstats, threshold_count, sigma_count, df, sigma_mode, meta,
                         scene_name="", clutter_info=None, cluster_info=None):
    total_abnormal = int(df["is_abnormal"].sum())
    ratio = round(total_abnormal / len(df) * 100.0, 2) if len(df) else 0.0
    if meta["has_label"]:
        missed = int(((df["is_anomaly"] == 1) & (df["is_abnormal"] == 0)).sum())
        extra = int(((df["is_anomaly"] == 0) & (df["is_abnormal"] == 1)).sum())
    else:
        missed, extra = "无标注", "无标注"
    rows = [
        ("数据来源", meta["description"]),
        ("阈值剖面", scene_name),
        ("杂波剔除(近场/静态)",
         "{}（{}/{}）".format(clutter_info["total"], clutter_info["near"], clutter_info["static"])
         if clutter_info else "未启用"),
        ("空间聚类(DBSCAN)",
         "eps={}m/min_samples={}/window={}帧".format(
             cluster_info["eps"], cluster_info["min_samples"], cluster_info["window"])
         if cluster_info else "未启用"),
        ("空间簇数量", cluster_info["clusters"] if cluster_info else "未启用"),
        ("空间孤立点数", cluster_info["noise"] if cluster_info else "未启用"),
        ("总帧数", gstats["总帧数"]),
        ("总点数", gstats["总点数"]),
        ("每帧平均点数", gstats["每帧平均点数"]),
        ("全量平均信噪比(dB)", gstats["全量平均信噪比(dB)"]),
        ("阈值异常点数", threshold_count),
        ("统计异常点数(3σ)", sigma_count),
        ("总异常点数(合并去重)", total_abnormal),
        ("异常占比(%)", ratio),
        ("漏检数(对比人工标注)", missed),
        ("额外检出数(对比人工标注)", extra),
        ("3σ检测模式", sigma_mode),
        ("报表生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    ]
    return pd.DataFrame(rows, columns=["指标", "数值"])


def build_anomaly_sheet(df):
    cols = ["frame_id", "timestamp", "range", "doppler", "azimuth", "snr",
            "is_anomaly", "abnormal_type"]
    cols += [c for c in ("x_m", "y_m", "z_m") if c in df.columns]
    abnormal = df[df["is_abnormal"] == 1][cols].copy()
    abnormal = abnormal.rename(columns={
        "frame_id": "帧号", "timestamp": "时间戳(s)",
        "range": "距离(m)", "doppler": "速度(km/h)",
        "azimuth": "方位角(°)", "snr": "信噪比(dB)",
        "is_anomaly": "人工标注(0正常1异常)", "abnormal_type": "异常类型",
        "x_m": "X(m)", "y_m": "Y(m)", "z_m": "Z(m)",
    })
    return abnormal.reset_index(drop=True)


def build_frame_sheet(fstats, df):
    bad_count = df.groupby("frame_id")["is_abnormal"].sum().rename("anomaly_count").reset_index()
    sheet = fstats.merge(bad_count, on="frame_id", how="left")
    sheet["anomaly_count"] = sheet["anomaly_count"].fillna(0).astype(int)
    sheet = sheet.rename(columns={
        "frame_id": "帧号", "point_count": "点数量",
        "avg_range": "平均距离(m)", "avg_doppler": "平均速度(km/h)",
        "avg_snr": "平均信噪比(dB)", "anomaly_count": "异常点数量",
    })
    return sheet


def build_cluster_sheet(cstats):
    return cstats.rename(columns={
        "cluster_id": "簇号", "frame_start": "起始帧", "frame_end": "结束帧",
        "point_count": "点数",
        "cx_m": "质心X(m)", "cy_m": "质心Y(m)",
        "avg_doppler": "平均速度(km/h)", "avg_snr": "平均信噪比(dB)",
    })


def _auto_column_width(writer):
    for ws in writer.sheets.values():
        for col_cells in ws.columns:
            max_len = 0
            for cell in col_cells:
                text = str(cell.value) if cell.value is not None else ""
                width = sum(2 if ord(ch) > 127 else 1 for ch in text)
                max_len = max(max_len, width)
            letter = col_cells[0].column_letter
            ws.column_dimensions[letter].width = min(max_len + 3, 42)


def export_excel(overview, anomaly_sheet, frame_sheet, excel_path, cluster_sheet=None):
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        overview.to_excel(writer, sheet_name="数据概览", index=False)
        anomaly_sheet.to_excel(writer, sheet_name="异常清单", index=False)
        frame_sheet.to_excel(writer, sheet_name="按帧统计", index=False)
        if cluster_sheet is not None:
            cluster_sheet.to_excel(writer, sheet_name="簇统计", index=False)
        _auto_column_width(writer)
    return excel_path


def load_clean(source="sim", real_csv=None, replay_path=None, port=None, csv_path=None):
    df, meta = radar_source.load_source(
        source,
        csv_path=csv_path or CONFIG["csv_path"],
        real_csv=real_csv or CONFIG["real_csv"] or None,
        replay_path=replay_path or CONFIG["ti_replay"] or None,
        port=port or CONFIG["ti_port"],
        baud=CONFIG["ti_baud"],
        max_frames=CONFIG["ti_frames"],
        timeout=CONFIG["ti_timeout"],
    )
    subset = None if meta["has_label"] else radar_source.CORE_COLUMNS
    df = clean_df(df, subset=subset, verbose=True)
    clutter_info = None
    if CONFIG["clutter"]["enable_real"] and source != "sim":
        df, clutter_info = filter_clutter(
            df,
            min_range=CONFIG["clutter"]["min_range"],
            remove_static=CONFIG["clutter"]["remove_static"],
            static_eps=CONFIG["clutter"]["static_eps"],
        )
    return df, meta, clutter_info


def run_pipeline(source="sim", real_csv=None, replay_path=None, port=None,
                 csv_path=None, tag=None, progress=None, cancel=None):
    if tag is None:
        tag = default_tag(source)
    print("=" * 60)
    print("车载毫米波雷达点云数据异常分析与可视化系统 —— 一键运行")
    print("数据源：{}".format(source))
    print("=" * 60)

    _step(progress, cancel, 1, "读取数据并清洗")
    df, meta, clutter_info = load_clean(source, real_csv=real_csv, replay_path=replay_path,
                                        port=port, csv_path=csv_path)
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    clean_csv = export_clean_csv(
        df, os.path.join(CONFIG["output_dir"], "clean_data{}.csv".format(tag)))
    print("已保存清洗后数据：{}（{} 行）".format(clean_csv, len(df)))

    _step(progress, cancel, 2, "全局/按帧统计 + 阈值检测 + 3σ 统计检测")
    scene = CONFIG["scene"]
    if scene == "auto":
        scene = "vehicle" if source == "sim" else "indoor"
    thresholds = CONFIG["scene_profiles"][scene]
    print("阈值剖面：{}（{}）".format(scene, "车载" if scene == "vehicle" else "室内实测"))
    gstats = global_stats(df)
    fstats = frame_stats(df)
    det = detect_all(df, thresholds=thresholds, sigma_mode=CONFIG["sigma_mode"],
                     sigma_k=CONFIG["sigma_k"])
    df = det["df"]
    threshold_count = det["threshold_count"]
    sigma_count = det["sigma_count"]
    print_anomaly_report(df, threshold_count, sigma_count, CONFIG["sigma_mode"])

    cluster_info = None
    cstats = None
    if CONFIG["cluster"]["enable_real"] and source != "sim":
        df = cluster_analysis.add_cluster_labels(
            df, eps=CONFIG["cluster"]["eps"],
            min_samples=CONFIG["cluster"]["min_samples"],
            window=CONFIG["cluster"]["window"],
            method=CONFIG["cluster"]["method"])
        cstats = cluster_analysis.cluster_stats(df)
        cluster_info = {
            "clusters": int(df.loc[df["cluster_id"] >= 0, "cluster_id"].nunique()),
            "noise": int(df["is_noise"].sum()),
            "eps": CONFIG["cluster"]["eps"],
            "min_samples": CONFIG["cluster"]["min_samples"],
            "window": CONFIG["cluster"]["window"],
        }
        print("【空间聚类】{} 簇，空间孤立点 {} 个（eps={}m，min_samples={}，window={}帧）".format(
            cluster_info["clusters"], cluster_info["noise"],
            cluster_info["eps"], cluster_info["min_samples"], cluster_info["window"]))

    _step(progress, cancel, 3, "绘制可视化图表")
    os.makedirs(CONFIG["imgs_dir"], exist_ok=True)
    img1 = plot_range_doppler(df, CONFIG["imgs_dir"], tag)
    img2 = plot_frame_anomaly_count(df, CONFIG["imgs_dir"], tag)
    print("已保存图片：{}".format(img1))
    print("已保存图片：{}".format(img2))
    img3 = None
    if "cluster_id" in df.columns:
        img3 = plot_xy_clusters(df, CONFIG["imgs_dir"], tag,
                                eps=CONFIG["cluster"]["eps"],
                                window=CONFIG["cluster"]["window"])
        print("已保存图片：{}".format(img3))

    _step(progress, cancel, 4, "生成 Excel 报表")
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    excel_name = CONFIG["excel_name"].replace(".xlsx", "{}.xlsx".format(tag))
    excel_path = os.path.join(CONFIG["output_dir"], excel_name)
    overview = build_overview_sheet(gstats, threshold_count, sigma_count, df,
                                    CONFIG["sigma_mode"], meta,
                                    scene_name=scene, clutter_info=clutter_info,
                                    cluster_info=cluster_info)
    anomaly_sheet = build_anomaly_sheet(df)
    frame_sheet = build_frame_sheet(fstats, df)
    cluster_sheet = build_cluster_sheet(cstats) if cstats is not None else None
    export_excel(overview, anomaly_sheet, frame_sheet, excel_path, cluster_sheet)
    print("已保存报表：{}（含 数据概览 / 异常清单 / 按帧统计{} 共{}个工作表）".format(
        excel_path, " / 簇统计" if cluster_sheet is not None else "",
        4 if cluster_sheet is not None else 3))

    if cancel is not None and cancel():
        raise PipelineCancelled("任务已取消")
    if progress is not None:
        progress(STEPS, STEPS, "全流程运行完成")
    print("\n[{}/{}] 全流程运行完成，输出文件清单：".format(STEPS, STEPS))
    for path in [p for p in (img1, img2, img3, clean_csv, excel_path) if p]:
        print("  - {}".format(path))
    return {"source": source, "scene": scene, "tag": tag, "meta": meta,
            "imgs": [p for p in (img1, img2, img3) if p],
            "clean_csv": clean_csv,
            "excel": excel_path,
            "points": len(df),
            "abnormal": int(df["is_abnormal"].sum()),
            "cluster_info": cluster_info,
            "df": df}


def main():
    source = CONFIG["source"]
    real_csv = replay_path = port = None
    if len(sys.argv) > 1:
        source = sys.argv[1]
    if len(sys.argv) > 2:
        if source == "ti_serial":
            port = sys.argv[2]
        elif source == "ti_replay":
            replay_path = sys.argv[2]
        elif source == "radiocd":
            real_csv = sys.argv[2]
    run_pipeline(source, real_csv=real_csv, replay_path=replay_path, port=port)


if __name__ == "__main__":
    main()
