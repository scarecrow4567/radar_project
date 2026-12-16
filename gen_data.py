# -*- coding: utf-8 -*-
"""
gen_data.py —— 仿真车载毫米波雷达点云数据生成。

生成 100 帧 × 50 点共 5000 个点，数值服从正态分布并截断在车载雷达标称量程内；
仅在第 50 帧注入 10 个异常点（5 个速度突跳 80 km/h + 5 个距离超限 150 m），
输出 data/radar_data.csv。

用法：
  python gen_data.py            生成基线仿真数据
  python gen_data.py vehicle    生成车辆刚体仿真场景 data/radar_data_vehicle.csv
"""

import os
import sys
import numpy as np
import pandas as pd

FRAME_NUM = 100
POINTS_PER_FRAME = 50
ANOMALY_FRAME = 50
JUMP_NUM = 5
RANGE_OUT_NUM = 5
JUMP_DOPPLER = 80.0
OUT_RANGE = 150.0
FRAME_INTERVAL = 0.05
RANDOM_SEED = 42
CSV_PATH = os.path.join("data", "radar_data.csv")


def gen_normal_points(rng, n):
    """生成 n 个正常雷达点，分布截断在标称量程内。"""
    points = {
        "range": np.clip(rng.normal(60.0, 18.0, n), 8.0, 110.0),
        "doppler": np.clip(rng.normal(0.0, 10.0, n), -28.0, 28.0),
        "azimuth": np.clip(rng.normal(0.0, 15.0, n), -55.0, 55.0),
        "snr": np.clip(rng.normal(18.0, 4.0, n), 6.0, 29.0),
    }
    return points


def main():
    """逐帧生成数据，在第 50 帧注入异常后导出 CSV。"""
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []

    for frame_id in range(1, FRAME_NUM + 1):
        timestamp = round((frame_id - 1) * FRAME_INTERVAL, 3)
        pts = gen_normal_points(rng, POINTS_PER_FRAME)
        is_anomaly = np.zeros(POINTS_PER_FRAME, dtype=int)

        if frame_id == ANOMALY_FRAME:
            idx = rng.choice(POINTS_PER_FRAME, size=JUMP_NUM + RANGE_OUT_NUM, replace=False)
            jump_idx = idx[:JUMP_NUM]
            out_idx = idx[JUMP_NUM:]
            pts["doppler"][jump_idx] = JUMP_DOPPLER
            pts["range"][out_idx] = OUT_RANGE
            is_anomaly[idx] = 1

        for i in range(POINTS_PER_FRAME):
            rows.append({
                "frame_id": frame_id,
                "timestamp": timestamp,
                "range": round(float(pts["range"][i]), 2),
                "doppler": round(float(pts["doppler"][i]), 2),
                "azimuth": round(float(pts["azimuth"][i]), 2),
                "snr": round(float(pts["snr"][i]), 2),
                "is_anomaly": int(is_anomaly[i]),
            })

    df = pd.DataFrame(rows)
    os.makedirs("data", exist_ok=True)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

    print("数据生成完成：{} 帧 × {} 点 = {} 个点".format(FRAME_NUM, POINTS_PER_FRAME, len(df)))
    print("第 {} 帧注入异常 {} 个（速度突跳 {} 个 + 距离超限 {} 个）".format(
        ANOMALY_FRAME, int(df["is_anomaly"].sum()), JUMP_NUM, RANGE_OUT_NUM))
    print("已保存到：{}".format(CSV_PATH))


def main_vehicle():
    """生成车辆刚体仿真场景：100 帧 × 8 点，速度 36±0.4 km/h，不注入异常。"""
    rng = np.random.default_rng(2026)
    rows = []
    for frame_id in range(1, 101):
        timestamp = round((frame_id - 1) * FRAME_INTERVAL, 3)
        for _ in range(8):
            rows.append({
                "frame_id": frame_id,
                "timestamp": timestamp,
                "range": round(float(np.clip(rng.normal(40, 2), 20, 80)), 2),
                "doppler": round(float(np.clip(rng.normal(36, 0.4), 30, 45)), 2),
                "azimuth": round(float(np.clip(rng.normal(8, 1.5), 0, 20)), 2),
                "snr": round(float(np.clip(rng.normal(22, 2), 10, 29)), 2),
                "is_anomaly": 0,
            })
    df = pd.DataFrame(rows)
    os.makedirs("data", exist_ok=True)
    out = os.path.join("data", "radar_data_vehicle.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print("车辆刚体场景生成完成：100 帧 × 8 点 = {} 点，已保存 {}".format(len(df), out))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "vehicle":
        main_vehicle()
    else:
        main()
