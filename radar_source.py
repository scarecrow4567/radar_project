import os
import glob
import math
import struct
import time

import numpy as np
import pandas as pd

SCHEMA_COLUMNS = ["frame_id", "timestamp", "range", "doppler", "azimuth", "snr", "is_anomaly"]
CORE_COLUMNS = ["frame_id", "timestamp", "range", "doppler", "azimuth"]
REAL_DIR = os.path.join("data", "real", "radiocd")
TI_FRAME_PERIOD = 0.05

MAGIC = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER_FMT = "<8sIIIIIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
TLV_POINTS = 1
TLV_SIDEINFO = 7


def load_sim(csv_path):
    df = pd.read_csv(csv_path)
    meta = {"source": "sim", "has_label": True,
            "description": "仿真数据（gen_data.py 生成，含人工异常标签）"}
    return df, meta


def load_radiocd(csv_path=None):
    if csv_path is None:
        files = sorted(glob.glob(os.path.join(REAL_DIR, "*.csv")))
        if not files:
            raise FileNotFoundError(
                "未找到真实数据 CSV：请先运行 python fetch_real_data.py 下载 RadIOCD，"
                "或把 CSV 放到 {} 目录".format(REAL_DIR))
        csv_path = files[0]
    raw = pd.read_csv(csv_path)

    def pick(cands, key):
        for c in cands:
            if c in raw.columns:
                return c
        for c in raw.columns:
            if key in str(c).lower():
                return c
        return None

    col_frame = pick(["Frame #", "frame_id", "frame"], "frame")
    col_dop = pick(["Doppler(m/s)", "Doppler", "doppler"], "doppler")
    col_int = pick(["Intensity", "intensity"], "intensity")
    if col_frame is None or col_dop is None:
        raise ValueError(f"RadIOCD CSV 缺少帧号/速度列，实际列: {list(raw.columns)}")
    df = pd.DataFrame()
    df["frame_id"] = raw[col_frame].astype(int)
    ts_col = None
    for col in raw.columns:
        if pd.api.types.is_numeric_dtype(raw[col]) and raw[col].min() > 1e9:
            ts_col = col
            break
    if ts_col is not None:
        df["timestamp"] = (raw[ts_col] - raw[ts_col].min()).round(3)
    else:
        df["timestamp"] = (df["frame_id"] * TI_FRAME_PERIOD).round(3)
    x, y, z = raw["X"], raw["Y"], raw["Z"]
    df["range"] = np.sqrt(x ** 2 + y ** 2 + z ** 2).round(3)
    df["doppler"] = (raw[col_dop] * 3.6).round(3)
    df["azimuth"] = np.degrees(np.arctan2(x, y)).round(3)
    if col_int is not None:
        intensity = raw[col_int].astype(float)
        df["snr"] = np.where(intensity > 0, 10 * np.log10(intensity.clip(lower=1e-12)), np.nan).round(2)
    else:
        df["snr"] = np.nan
    df["is_anomaly"] = np.nan
    df["x_m"], df["y_m"], df["z_m"] = x, y, z
    if "Presence" in raw.columns:
        df["presence"] = raw["Presence"]
    meta = {"source": "radiocd", "has_label": False,
            "description": "公开真实数据集 RadIOCD（TI IWR1443Boost 实测，Zenodo:10731407）："
                           + os.path.basename(csv_path)}
    return df, meta


def parse_ti_packets(buf):
    frames = []
    pos = 0
    while True:
        idx = buf.find(MAGIC, pos)
        if idx < 0:
            break
        if len(buf) - idx < HEADER_SIZE:
            break
        (_magic, _ver, total, _plat, frame_num, _cyc,
         n_obj, n_tlv, _sub) = struct.unpack_from(HEADER_FMT, buf, idx)
        if total < HEADER_SIZE:
            pos = idx + len(MAGIC)
            continue
        if idx + total > len(buf):
            break
        points, side = [], []
        off, end = idx + HEADER_SIZE, idx + total
        for _ in range(n_tlv):
            if off + 8 > end:
                break
            t, length = struct.unpack_from("<II", buf, off)
            off += 8
            payload = buf[off:off + length]
            off += length
            if t == TLV_POINTS:
                points = [struct.unpack_from("<4f", payload, i * 16)
                          for i in range(length // 16)]
            elif t == TLV_SIDEINFO:
                side = [struct.unpack_from("<2H", payload, i * 4)
                        for i in range(length // 4)]
        frames.append({"frame_num": frame_num, "points": points, "side": side})
        pos = idx + total
    return frames, pos


def _ti_frames_to_df(frames):
    rows = []
    for fr in frames:
        ts = round(fr["frame_num"] * TI_FRAME_PERIOD, 3)
        for i, (x, y, z, v) in enumerate(fr["points"]):
            snr = fr["side"][i][0] * 0.1 if i < len(fr["side"]) else np.nan
            rows.append({
                "frame_id": int(fr["frame_num"]),
                "timestamp": ts,
                "range": round(math.sqrt(x * x + y * y + z * z), 3),
                "doppler": round(v * 3.6, 3),
                "azimuth": round(math.degrees(math.atan2(x, y)), 3),
                "snr": snr,
                "is_anomaly": np.nan,
                "x_m": x, "y_m": y, "z_m": z,
            })
    return pd.DataFrame(rows, columns=SCHEMA_COLUMNS + ["x_m", "y_m", "z_m"])


def load_ti_replay(replay_path, max_frames=None):
    if not replay_path or not os.path.exists(replay_path):
        raise FileNotFoundError("ti_replay 需要指定存在的录制文件路径（.dat/.bin）")
    with open(replay_path, "rb") as f:
        buf = f.read()
    frames, _ = parse_ti_packets(buf)
    if max_frames:
        frames = frames[:max_frames]
    if not frames:
        raise ValueError("录制文件中未解析到 TI TLV 数据包，请确认是 mmWave demo 的 UART 输出录制")
    df = _ti_frames_to_df(frames)
    meta = {"source": "ti_replay", "has_label": False,
            "description": "TI 雷达 UART 录制回放（TLV 协议）：" + os.path.basename(replay_path)}
    return df, meta


def load_ti_serial(port, baud=921600, max_frames=200, timeout=15):
    try:
        import serial
    except ImportError:
        raise ImportError("ti_serial 需要 pyserial：python -m pip install pyserial")
    ser = serial.Serial(port, baud, timeout=1)
    buf, frames = b"", []
    t0 = time.time()
    try:
        while len(frames) < max_frames and time.time() - t0 < timeout:
            chunk = ser.read(4096)
            if chunk:
                buf += chunk
            new, consumed = parse_ti_packets(buf)
            frames += new
            buf = buf[consumed:]
    finally:
        ser.close()
    if not frames:
        raise RuntimeError("串口 {} 未收到有效 TLV 数据：确认雷达已上电运行 mmWave demo、"
                           "端口号与波特率(921600)正确".format(port))
    df = _ti_frames_to_df(frames)
    meta = {"source": "ti_serial", "has_label": False,
            "description": "TI 雷达串口实时采集（{}@{}，{} 帧）".format(port, baud, len(frames))}
    return df, meta


def _build_packet(frame_num, points, snr_list):
    payload_pts = b"".join(struct.pack("<4f", *p) for p in points)
    payload_side = b"".join(struct.pack("<2H", s, 200) for s in snr_list)
    tlvs = (struct.pack("<II", TLV_POINTS, len(payload_pts)) + payload_pts
            + struct.pack("<II", TLV_SIDEINFO, len(payload_side)) + payload_side)
    total = HEADER_SIZE + len(tlvs)
    header = struct.pack(HEADER_FMT, MAGIC, 0x03050000, total, 0x1843,
                         frame_num, frame_num * 100000, len(points), 2, 0)
    return header + tlvs


def selftest_ti_parser():
    pts = [(1.0, 2.0, 0.5, 3.0), (-0.5, 4.0, 0.0, -2.0)]
    snrs = [150, 220]
    buf = _build_packet(7, pts, snrs) + _build_packet(8, pts[:1], snrs[:1])
    buf += b"\x02\x01\x04"
    frames, consumed = parse_ti_packets(buf)
    assert len(frames) == 2, "应解析出2帧"
    assert consumed == len(buf) - 3, "半包应留在缓冲区"
    assert frames[0]["points"][0] == pts[0], "点数值应无损"
    assert frames[0]["side"][1][0] == 220, "侧信息应无损"
    df = _ti_frames_to_df(frames)
    assert abs(df.loc[0, "range"] - math.sqrt(1 + 4 + 0.25)) < 1e-3
    assert abs(df.loc[0, "doppler"] - 10.8) < 1e-6
    assert abs(df.loc[0, "snr"] - 15.0) < 1e-6
    print("【TLV 协议自检】通过：2 帧解析、残包保留、坐标/速度/snr 换算全部正确")
    return True


def load_source(source="sim", csv_path=None, real_csv=None, replay_path=None,
                port="COM3", baud=921600, max_frames=200, timeout=15):
    if source == "sim":
        return load_sim(csv_path or os.path.join("data", "radar_data.csv"))
    if source == "radiocd":
        return load_radiocd(real_csv)
    if source == "ti_replay":
        return load_ti_replay(replay_path, max_frames)
    if source == "ti_serial":
        return load_ti_serial(port, baud, max_frames, timeout)
    raise ValueError("未知数据源：{}（可选 sim/radiocd/ti_replay/ti_serial）".format(source))


if __name__ == "__main__":
    selftest_ti_parser()
    print("可用数据源：sim（仿真）/ radiocd（公开真实数据集）/ ti_replay（TI录制回放）/ ti_serial（TI串口）")
    files = sorted(glob.glob(os.path.join(REAL_DIR, "*.csv")))
    if files:
        df, meta = load_radiocd()
        print("已就绪真实数据：{}（{} 帧 / {} 点）".format(
            os.path.basename(files[0]), df["frame_id"].nunique(), len(df)))
    else:
        print("真实数据未下载：运行 python fetch_real_data.py 获取 RadIOCD")