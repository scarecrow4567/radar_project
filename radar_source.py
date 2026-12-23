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
TLV_HEADER_FMT = "<II"
TLV_HEADER_SIZE = struct.calcsize(TLV_HEADER_FMT)
TLV_POINTS = 1
TLV_SIDEINFO = 7
POINT_SIZE = 16
SIDE_SIZE = 4
MAX_PACKET_LEN = 1 << 20
MAX_TLV_COUNT = 64
MAX_POINT_COUNT = 8192


def validate_schema(df, required=None):
    required = list(required or SCHEMA_COLUMNS)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("数据缺少必需列：{}；实际列：{}".format("、".join(missing), list(df.columns)))
    return df


def read_csv_robust(csv_path):
    try:
        return pd.read_csv(csv_path)
    except FileNotFoundError:
        raise FileNotFoundError("CSV 文件不存在：{}".format(csv_path))
    except pd.errors.EmptyDataError:
        raise ValueError("CSV 文件为空（没有任何行）：{}".format(csv_path))
    except UnicodeDecodeError:
        return pd.read_csv(csv_path, encoding="gbk")


def load_sim(csv_path):
    df = read_csv_robust(csv_path)
    validate_schema(df)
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
    raw = read_csv_robust(csv_path)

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
    missing = [name for name, col in (("帧号", col_frame), ("速度", col_dop),
                                      ("X", "X" if "X" in raw.columns else None),
                                      ("Y", "Y" if "Y" in raw.columns else None),
                                      ("Z", "Z" if "Z" in raw.columns else None)) if col is None]
    if missing:
        raise ValueError("RadIOCD CSV 缺少 {} 列，实际列: {}".format("、".join(missing), list(raw.columns)))
    frame_num = pd.to_numeric(raw[col_frame], errors="coerce")
    if frame_num.isna().any():
        raise ValueError("帧号列 {} 存在非数值内容".format(col_frame))
    df = pd.DataFrame()
    df["frame_id"] = frame_num.astype(int)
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
    df["doppler"] = (pd.to_numeric(raw[col_dop], errors="coerce") * 3.6).round(3)
    df["azimuth"] = np.degrees(np.arctan2(x, y)).round(3)
    if col_int is not None:
        intensity = pd.to_numeric(raw[col_int], errors="coerce").astype(float)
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


def _reject(errors, offset, reason):
    if errors is not None:
        errors.append("偏移 {}：{}".format(offset, reason))


def _check_header(total, n_obj, n_tlv):
    if total < HEADER_SIZE:
        return "包总长度 {} 小于包头长度 {}".format(total, HEADER_SIZE)
    if total > MAX_PACKET_LEN:
        return "包总长度 {} 超过上限 {}".format(total, MAX_PACKET_LEN)
    if n_tlv > MAX_TLV_COUNT:
        return "TLV 数量 {} 超过上限 {}".format(n_tlv, MAX_TLV_COUNT)
    if n_obj > MAX_POINT_COUNT:
        return "检测点数量 {} 超过上限 {}".format(n_obj, MAX_POINT_COUNT)
    min_total = HEADER_SIZE + n_tlv * TLV_HEADER_SIZE + (n_obj * POINT_SIZE if n_obj else 0)
    if total < min_total:
        return "包总长度 {} 与 TLV 数/点数不一致（至少需要 {}）".format(total, min_total)
    return None


def _parse_tlvs(buf, idx, total, n_obj, n_tlv):
    end = idx + total
    off = idx + HEADER_SIZE
    points, side = [], []
    seen_points = False
    for k in range(n_tlv):
        if off + TLV_HEADER_SIZE > end:
            return None, "第 {} 个 TLV 的包头越界（偏移 {}，包尾 {}）".format(k + 1, off, end)
        t, length = struct.unpack_from(TLV_HEADER_FMT, buf, off)
        off += TLV_HEADER_SIZE
        if length > end - off:
            return None, "TLV 类型 {} 的长度 {} 超出剩余数据 {} 字节".format(t, length, end - off)
        if t == TLV_POINTS:
            if length % POINT_SIZE:
                return None, "检测点 TLV 长度 {} 不是 {} 的整数倍".format(length, POINT_SIZE)
            cnt = length // POINT_SIZE
            if cnt != n_obj:
                return None, "检测点数量不一致：包头 {} 个，TLV 实际 {} 个".format(n_obj, cnt)
            points = [struct.unpack_from("<4f", buf, off + i * POINT_SIZE) for i in range(cnt)]
            seen_points = True
        elif t == TLV_SIDEINFO:
            if length % SIDE_SIZE:
                return None, "侧信息 TLV 长度 {} 不是 {} 的整数倍".format(length, SIDE_SIZE)
            cnt = length // SIDE_SIZE
            if cnt != n_obj:
                return None, "侧信息数量不一致：包头 {} 个，TLV 实际 {} 个".format(n_obj, cnt)
            side = [struct.unpack_from("<2H", buf, off + i * SIDE_SIZE) for i in range(cnt)]
        off += length
    if n_obj and not seen_points:
        return None, "包头声明 {} 个检测点，但缺少检测点 TLV".format(n_obj)
    return {"points": points, "side": side}, None


def parse_ti_packets(buf, errors=None):
    frames = []
    pos = 0
    n = len(buf)
    consumed = 0
    while True:
        idx = buf.find(MAGIC, pos)
        if idx < 0:
            consumed = max(pos, n - (len(MAGIC) - 1))
            break
        if n - idx < HEADER_SIZE:
            consumed = idx
            break
        fields = struct.unpack_from(HEADER_FMT, buf, idx)
        total, frame_num, n_obj, n_tlv = fields[2], fields[4], fields[6], fields[7]
        problem = _check_header(total, n_obj, n_tlv)
        if problem:
            _reject(errors, idx, problem)
            pos = idx + len(MAGIC)
            continue
        if idx + total > n:
            consumed = idx
            break
        frame, problem = _parse_tlvs(buf, idx, total, n_obj, n_tlv)
        if problem:
            _reject(errors, idx, problem)
            pos = idx + total
            continue
        frame["frame_num"] = frame_num
        frames.append(frame)
        pos = idx + total
    return frames, consumed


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
    errors = []
    frames, _ = parse_ti_packets(buf, errors)
    if max_frames:
        frames = frames[:max_frames]
    if not frames:
        detail = "；".join(errors[:3]) if errors else "未找到魔数"
        raise ValueError("录制文件中未解析到有效 TI TLV 数据包（{}），"
                         "请确认是 mmWave demo 的 UART 输出录制".format(detail))
    df = _ti_frames_to_df(frames)
    meta = {"source": "ti_replay", "has_label": False,
            "skipped_packets": len(errors), "first_errors": errors[:5],
            "description": "TI 雷达 UART 录制回放（TLV 协议，{} 帧，跳过 {} 个非法包）：{}".format(
                len(frames), len(errors), os.path.basename(replay_path))}
    return df, meta


def load_ti_serial(port, baud=921600, max_frames=200, timeout=15):
    try:
        import serial
    except ImportError:
        raise ImportError("ti_serial 需要 pyserial：python -m pip install pyserial")
    try:
        ser = serial.Serial(port, baud, timeout=1)
    except Exception as exc:
        raise RuntimeError("无法打开串口 {}：{}".format(port, exc))
    buf, frames, errors = b"", [], []
    t0 = time.time()
    try:
        while len(frames) < max_frames and time.time() - t0 < timeout:
            chunk = ser.read(4096)
            if chunk:
                buf += chunk
            new, consumed = parse_ti_packets(buf, errors)
            frames += new
            buf = buf[consumed:]
    finally:
        ser.close()
    if not frames:
        detail = "；".join(errors[:3]) if errors else "未收到任何 TLV 包"
        raise RuntimeError("串口 {} 未收到有效 TLV 数据（{}）：确认雷达已上电运行 mmWave demo、"
                           "端口号与波特率({})正确".format(port, detail, baud))
    df = _ti_frames_to_df(frames)
    meta = {"source": "ti_serial", "has_label": False,
            "skipped_packets": len(errors), "first_errors": errors[:5],
            "description": "TI 雷达串口实时采集（{}@{}，{} 帧，跳过 {} 个非法包）".format(
                port, baud, len(frames), len(errors))}
    return df, meta


def _build_packet(frame_num, points, snr_list, n_tlv=None, total=None, n_obj=None):
    payload_pts = b"".join(struct.pack("<4f", *p) for p in points)
    payload_side = b"".join(struct.pack("<2H", s, 200) for s in snr_list)
    tlvs = (struct.pack("<II", TLV_POINTS, len(payload_pts)) + payload_pts
            + struct.pack("<II", TLV_SIDEINFO, len(payload_side)) + payload_side)
    real_total = HEADER_SIZE + len(tlvs)
    header = struct.pack(HEADER_FMT, MAGIC, 0x03050000,
                         real_total if total is None else total, 0x1843,
                         frame_num, frame_num * 100000,
                         len(points) if n_obj is None else n_obj,
                         2 if n_tlv is None else n_tlv, 0)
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
