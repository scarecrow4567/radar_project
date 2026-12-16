# -*- coding: utf-8 -*-
"""
main.py —— 主程序：串联数据读取、清洗、统计与异常检测、可视化、Excel 报表全流程。

用法：
  python main.py                  默认仿真数据 sim
  python main.py radiocd          公开真实数据集 RadIOCD（data/real/radiocd 下的 CSV）
  python main.py ti_replay x.dat  回放 TI 雷达 UART 录制的 .dat/.bin 文件
  python main.py ti_serial COM5   串口实时接 TI 雷达板（需硬件 + pyserial）

输出（真实数据自动带 _源名 后缀，不覆盖仿真结果）：
  imgs/range_doppler[_源名].png / imgs/frame_anomaly_count[_源名].png
  output/radar_report[_源名].xlsx（数据概览 / 异常清单 / 按帧统计，真实源另含簇统计）
"""

import os
import sys
from datetime import datetime

import pandas as pd

from process_data import (
    clean_df,
    filter_clutter,
    global_stats,
    frame_stats,
    detect_threshold_anomalies,
    detect_threshold_anomalies_fast,
    detect_sigma_anomalies,
    merge_sigma_results,
    print_anomaly_report,
)
from visualize import plot_range_doppler, plot_frame_anomaly_count, plot_xy_clusters
import radar_source
import cluster_analysis

CONFIG = {
    "csv_path": os.path.join("data", "radar_data.csv"),
    "imgs_dir": "imgs",
    "output_dir": "output",
    "excel_name": "radar_report.xlsx",
    # auto：仿真源用 vehicle，真实源用 indoor；也可强制指定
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
    # 杂波滤除，仅真实源启用
    "clutter": {
        "enable_real": True,
        "min_range": 0.15,
        "remove_static": True,
        "static_eps": 0.01,
    },
    # 时间窗空间聚类，仅真实源启用，结果不并入 is_abnormal
    "cluster": {
        "enable_real": True,
        "eps": 1.0,
        "min_samples": 3,
        "window": 5,
    },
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


def build_overview_sheet(gstats, threshold_count, sigma_count, df, sigma_mode, meta,
                         scene_name="", clutter_info=None, cluster_info=None):
    """构建「数据概览」工作表：全局统计 + 异常检测指标 + 数据来源。"""
    total_abnormal = int(df["is_abnormal"].sum())
    ratio = round(total_abnormal / len(df) * 100.0, 2)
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
    """构建「异常清单」工作表：所有异常点的完整信息与异常类型。"""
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
    """构建「按帧统计」工作表：每帧点数、平均指标、异常点数量。"""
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
    """构建「簇统计」工作表：每簇一行，仅在聚类启用时生成。"""
    return cstats.rename(columns={
        "cluster_id": "簇号", "frame_start": "起始帧", "frame_end": "结束帧",
        "point_count": "点数",
        "cx_m": "质心X(m)", "cy_m": "质心Y(m)",
        "avg_doppler": "平均速度(km/h)", "avg_snr": "平均信噪比(dB)",
    })


def _auto_column_width(writer):
    """按内容长度自动调整 Excel 列宽（中文按 2 个字符宽度计）。"""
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
    """写出 Excel 报表；聚类启用时额外写入「簇统计」工作表。"""
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        overview.to_excel(writer, sheet_name="数据概览", index=False)
        anomaly_sheet.to_excel(writer, sheet_name="异常清单", index=False)
        frame_sheet.to_excel(writer, sheet_name="按帧统计", index=False)
        if cluster_sheet is not None:
            cluster_sheet.to_excel(writer, sheet_name="簇统计", index=False)
        _auto_column_width(writer)
    return excel_path


def run_pipeline(source="sim", real_csv=None, replay_path=None, port=None,
                 csv_path=None, tag=None):
    """主流程入口，CLI 与 GUI 共用，返回结果字典。

    tag 可强制指定输出文件名后缀（GUI 车辆场景用 "_vehicle"）。
    """
    print("=" * 60)
    print("车载毫米波雷达点云数据异常分析与可视化系统 —— 一键运行")
    print("数据源：{}".format(source))
    print("=" * 60)

    print("\n[1/5] 读取数据并清洗 ...")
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
    # 仿真数据全列查空值；真实数据可能缺 snr 等字段，只查核心列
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

    print("\n[2/5] 全局/按帧统计 + 阈值检测 + 3σ 统计检测 ...")
    scene = CONFIG["scene"]
    if scene == "auto":
        scene = "vehicle" if source == "sim" else "indoor"
    thresholds = CONFIG["scene_profiles"][scene]
    print("阈值剖面：{}（{}）".format(scene, "车载" if scene == "vehicle" else "室内实测"))
    gstats = global_stats(df)
    fstats = frame_stats(df)
    df = detect_threshold_anomalies_fast(df, thresholds)
    threshold_count = int(df["is_abnormal"].sum())
    sigma_flags = detect_sigma_anomalies(df, mode=CONFIG["sigma_mode"], k=CONFIG["sigma_k"])
    sigma_count = int(sigma_flags.any(axis=1).sum())
    df = merge_sigma_results(df, sigma_flags)
    print_anomaly_report(df, threshold_count, sigma_count, CONFIG["sigma_mode"])

    cluster_info = None
    cstats = None
    if CONFIG["cluster"]["enable_real"] and source != "sim":
        df = cluster_analysis.add_cluster_labels(
            df, eps=CONFIG["cluster"]["eps"],
            min_samples=CONFIG["cluster"]["min_samples"],
            window=CONFIG["cluster"]["window"])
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

    print("\n[3/5] 绘制可视化图表 ...")
    if tag is None:
        tag = "" if source == "sim" else "_{}".format(source)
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

    print("\n[4/5] 生成 Excel 报表 ...")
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

    print("\n[5/5] 全流程运行完成，输出文件清单：")
    for path in [p for p in (img1, img2, img3, excel_path) if p]:
        print("  - {}".format(path))
    return {"source": source, "scene": scene,
            "imgs": [p for p in (img1, img2, img3) if p],
            "excel": excel_path,
            "points": len(df),
            "abnormal": int(df["is_abnormal"].sum()),
            "cluster_info": cluster_info}


def main():
    """CLI 入口：解析命令行参数 python main.py [源] [路径/串口号]。"""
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
