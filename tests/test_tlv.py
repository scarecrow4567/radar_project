import os
import struct
import sys
import tempfile

import radar_source as R
from tests._util import check

PTS = [(1.0, 2.0, 0.5, 3.0), (-0.5, 4.0, 0.0, -2.0)]


def _pkt(frame, pts, snrs=None, **kw):
    if snrs is None:
        snrs = [150] * len(pts)
    return R._build_packet(frame, pts, snrs, **kw)


def _header(total, frame, n_obj, n_tlv):
    return struct.pack(R.HEADER_FMT, R.MAGIC, 0x03050000, total, 0x1843,
                       frame, frame * 100000, n_obj, n_tlv, 0)


def _tlv(t, payload):
    return struct.pack(R.TLV_HEADER_FMT, t, len(payload)) + payload


def _pts_payload(pts):
    return b"".join(struct.pack("<4f", *p) for p in pts)


def _side_payload(snrs):
    return b"".join(struct.pack("<2H", s, 200) for s in snrs)


def _feed(chunks):
    buf, frames, errors = b"", [], []
    for chunk in chunks:
        buf += chunk
        new, consumed = R.parse_ti_packets(buf, errors)
        frames += new
        buf = buf[consumed:]
    return frames, buf, errors


def _stream_chunks(buf, size):
    return [buf[i:i + size] for i in range(0, len(buf), size)]


def _raises(exc_type, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except exc_type as exc:
        return str(exc)
    except Exception as exc:
        return "WRONG_EXC:{}:{}".format(type(exc).__name__, exc)
    return "NO_EXC"


class _FakeSerial:
    def __init__(self, chunks, **kw):
        self._chunks = list(chunks)
        self.closed = False

    def read(self, size):
        return self._chunks.pop(0) if self._chunks else b""

    def close(self):
        self.closed = True
        CLOSED.append(True)


class _FakeSerialModule:
    def __init__(self, chunks):
        self._chunks = chunks
        self.last = None

    def Serial(self, port, baud, timeout=1):
        self.last = _FakeSerial(self._chunks, port=port, baud=baud, timeout=timeout)
        return self.last


CLOSED = []


def _with_fake_serial(chunks, fn):
    saved = sys.modules.get("serial")
    fake = _FakeSerialModule(chunks)
    sys.modules["serial"] = fake
    try:
        return fn()
    finally:
        if saved is None:
            sys.modules.pop("serial", None)
        else:
            sys.modules["serial"] = saved


def run():
    errors = []
    buf = _pkt(7, PTS, [150, 220]) + _pkt(8, PTS[:1], [200])
    frames, consumed = R.parse_ti_packets(buf, errors)
    check("TLV 基本解析：2 帧全部读出",
          len(frames) == 2 and consumed == len(buf) and not errors,
          "帧数={} consumed={}/{}".format(len(frames), consumed, len(buf)))
    check("TLV 点与侧信息无损",
          frames[0]["points"][0] == PTS[0] and frames[0]["side"][1][0] == 220
          and frames[0]["frame_num"] == 7 and frames[1]["frame_num"] == 8)

    frames, consumed = R.parse_ti_packets(b"")
    check("TLV 空缓冲区", frames == [] and consumed == 0)

    one = _pkt(1, PTS)
    frames, consumed = R.parse_ti_packets(one[:20])
    check("TLV 半包（包头不完整）：不产出帧且不丢字节",
          frames == [] and consumed == 0)
    frames, consumed = R.parse_ti_packets(one[:-10])
    check("TLV 半包（包体不完整）：保留整包等待后续数据",
          frames == [] and consumed == 0)
    frames, consumed = R.parse_ti_packets(one[:-10] + one[-10:])
    check("TLV 半包补齐后解析成功", len(frames) == 1 and consumed == len(one))

    sticky = b"\x00\xff\xaa" + _pkt(1, PTS) + _pkt(2, PTS) + _pkt(3, PTS) + b"\x02\x01\x04"
    errors = []
    frames, consumed = R.parse_ti_packets(sticky, errors)
    check("TLV 粘包 + 前导垃圾 + 尾部半包魔数",
          len(frames) == 3 and consumed == len(sticky) - 3 and not errors,
          "帧数={} consumed={}".format(len(frames), consumed))

    frames, left, errors = _feed(_stream_chunks(buf, 7))
    check("TLV 流式分片（每次 7 字节）结果一致",
          len(frames) == 2 and len(left) == 0 and not errors,
          "帧数={} 残留={}字节".format(len(frames), len(left)))

    frames, left, errors = _feed([b"\x11\x22" * 4096 for _ in range(50)])
    check("TLV 无魔数垃圾流：缓冲区不增长",
          frames == [] and len(left) <= len(R.MAGIC) - 1 and not errors,
          "残留={}字节".format(len(left)))

    false_magic = R.MAGIC + struct.pack("<8I", 0, 5, 0, 0, 0, 0, 0, 0)
    errors = []
    frames, consumed = R.parse_ti_packets(false_magic + _pkt(9, PTS), errors)
    check("TLV 假魔数（包总长度 5）被拒绝并继续找真包",
          len(frames) == 1 and len(errors) == 1 and "包总长度" in errors[0],
          errors[0] if errors else "无错误记录")

    inner = [(struct.unpack("<f", R.MAGIC[i:i + 4])[0],) * 4 for i in (0, 4)]
    errors = []
    frames, consumed = R.parse_ti_packets(_pkt(10, inner), errors)
    check("TLV 载荷内含魔数字节不误判",
          len(frames) == 1 and frames[0]["points"] == inner and not errors)

    errors = []
    frames, _ = R.parse_ti_packets(_pkt(11, PTS, total=20) + _pkt(12, PTS), errors)
    check("TLV 包总长度小于包头：拒绝并继续",
          len(frames) == 1 and len(errors) == 1 and "小于包头长度" in errors[0],
          errors[0] if errors else "无错误记录")

    errors = []
    frames, _ = R.parse_ti_packets(_pkt(13, PTS, total=R.MAX_PACKET_LEN + 1) + _pkt(14, PTS), errors)
    check("TLV 包总长度超过上限：拒绝并继续",
          len(frames) == 1 and len(errors) == 1 and "超过上限" in errors[0],
          errors[0] if errors else "无错误记录")

    errors = []
    frames, _ = R.parse_ti_packets(_pkt(15, PTS, n_obj=1) + _pkt(16, PTS), errors)
    check("TLV 包头点数与 TLV 实际点数不一致：拒绝",
          len(frames) == 1 and len(errors) == 1 and "检测点数量不一致" in errors[0],
          errors[0] if errors else "无错误记录")

    errors = []
    frames, _ = R.parse_ti_packets(_pkt(17, PTS, n_tlv=R.MAX_TLV_COUNT + 1) + _pkt(18, PTS), errors)
    check("TLV 数量超过上限：拒绝", len(frames) == 1 and len(errors) == 1 and "TLV 数量" in errors[0])

    errors = []
    frames, _ = R.parse_ti_packets(_pkt(19, PTS, n_obj=R.MAX_POINT_COUNT + 1) + _pkt(20, PTS), errors)
    check("TLV 检测点数量超过上限：拒绝", len(frames) == 1 and len(errors) == 1 and "检测点数量" in errors[0])

    bad = bytearray(_pkt(21, PTS))
    struct.pack_into("<I", bad, R.HEADER_SIZE + 4, 0xFFFF)
    errors = []
    frames, _ = R.parse_ti_packets(bytes(bad) + _pkt(22, PTS), errors)
    check("TLV 长度超出剩余数据：拒绝",
          len(frames) == 1 and len(errors) == 1 and "超出剩余数据" in errors[0],
          errors[0] if errors else "无错误记录")

    odd = _header(R.HEADER_SIZE + 8 + 24, 23, 1, 1) + _tlv(R.TLV_POINTS, _pts_payload(PTS)[:24])
    errors = []
    frames, _ = R.parse_ti_packets(odd + _pkt(24, PTS), errors)
    check("TLV 检测点长度不是 16 的整数倍：拒绝",
          len(frames) == 1 and len(errors) == 1 and "不是 16 的整数倍" in errors[0],
          errors[0] if errors else "无错误记录")

    side_bad = (_header(R.HEADER_SIZE + 8 + 32 + 8 + 4, 25, 2, 2)
                + _tlv(R.TLV_POINTS, _pts_payload(PTS)) + _tlv(R.TLV_SIDEINFO, _side_payload([150])))
    errors = []
    frames, _ = R.parse_ti_packets(side_bad + _pkt(26, PTS), errors)
    check("TLV 侧信息数量与点数不一致：拒绝",
          len(frames) == 1 and len(errors) == 1 and "侧信息数量不一致" in errors[0],
          errors[0] if errors else "无错误记录")

    no_pts = _header(R.HEADER_SIZE + 8 + 32, 27, 2, 1) + _tlv(2, b"\x00" * 32)
    errors = []
    frames, _ = R.parse_ti_packets(no_pts + _pkt(28, PTS), errors)
    check("TLV 包头声明有点但缺少检测点 TLV：拒绝",
          len(frames) == 1 and len(errors) == 1 and "缺少检测点 TLV" in errors[0],
          errors[0] if errors else "无错误记录")

    empty_frame = _header(R.HEADER_SIZE, 29, 0, 0)
    errors = []
    frames, consumed = R.parse_ti_packets(empty_frame + _pkt(30, PTS), errors)
    check("TLV 零目标帧合法且不丢后续包",
          len(frames) == 2 and frames[0]["points"] == [] and consumed == len(empty_frame) + len(_pkt(30, PTS))
          and not errors)

    extra = (_header(R.HEADER_SIZE + 8 + 32 + 8 + 8 + 8 + 16, 31, 2, 3)
             + _tlv(2, b"\x01" * 16) + _tlv(R.TLV_POINTS, _pts_payload(PTS))
             + _tlv(R.TLV_SIDEINFO, _side_payload([150, 220])))
    errors = []
    frames, _ = R.parse_ti_packets(extra, errors)
    check("TLV 未知类型 TLV 被跳过",
          len(frames) == 1 and frames[0]["points"] == PTS and frames[0]["side"][1][0] == 220
          and not errors)

    df = R._ti_frames_to_df(R.parse_ti_packets(_pkt(7, PTS, [150, 220]))[0])
    ok = (list(df.columns) == R.SCHEMA_COLUMNS + ["x_m", "y_m", "z_m"] and len(df) == 2
          and abs(df.loc[0, "range"] - 2.2913) < 1e-3 and abs(df.loc[0, "doppler"] - 10.8) < 1e-6
          and abs(df.loc[0, "snr"] - 15.0) < 1e-6 and abs(df.loc[1, "doppler"] + 7.2) < 1e-6
          and df["is_anomaly"].isna().all())
    check("TLV 转 DataFrame：字段与换算正确", ok,
          "range={} doppler={} snr={}".format(df.loc[0, "range"], df.loc[0, "doppler"], df.loc[0, "snr"]))

    tmp = tempfile.mkdtemp(prefix="radar_tlv_")
    good = os.path.join(tmp, "good.dat")
    with open(good, "wb") as f:
        f.write(_pkt(1, PTS) + _pkt(2, PTS) + _pkt(3, PTS))
    df, meta = R.load_ti_replay(good)
    check("录制回放：读取 3 帧", len(df) == 6 and meta["skipped_packets"] == 0 and meta["has_label"] is False)
    df2, _ = R.load_ti_replay(good, max_frames=2)
    check("录制回放：max_frames 生效", len(df2) == 4 and df2["frame_id"].max() == 2)

    mixed = os.path.join(tmp, "mixed.dat")
    with open(mixed, "wb") as f:
        f.write(_pkt(1, PTS) + _pkt(2, PTS, n_obj=1) + _pkt(3, PTS))
    df, meta = R.load_ti_replay(mixed)
    check("录制回放：跳过非法包并统计",
          len(df) == 4 and meta["skipped_packets"] == 1 and "检测点数量不一致" in meta["first_errors"][0],
          meta["first_errors"][0])

    junk = os.path.join(tmp, "junk.dat")
    with open(junk, "wb") as f:
        f.write(b"\x00" * 512)
    msg = _raises(ValueError, R.load_ti_replay, junk)
    check("录制回放：无有效包时给出明确错误", "未解析到有效 TI TLV 数据包" in msg, msg)
    msg = _raises(FileNotFoundError, R.load_ti_replay, os.path.join(tmp, "none.dat"))
    check("录制回放：文件不存在时给出明确错误", "存在的录制文件路径" in msg, msg)

    def _serial_ok():
        return R.load_ti_serial("COM_TEST", max_frames=2, timeout=1)

    CLOSED.clear()
    df, meta = _with_fake_serial(_stream_chunks(buf, 5), _serial_ok)
    check("串口采集（模拟）：分片流解析出 2 帧并正常关闭串口",
          len(df) == 3 and meta["skipped_packets"] == 0 and CLOSED == [True],
          "行数={} 已关闭={}".format(len(df), CLOSED == [True]))

    def _serial_junk():
        return R.load_ti_serial("COM_TEST", max_frames=2, timeout=0.2)

    msg = _raises(RuntimeError, _with_fake_serial, [b"\x00" * 64], _serial_junk)
    check("串口采集（模拟）：无有效数据时给出明确错误", "未收到有效 TLV 数据" in msg, msg)

    msg = _raises(ValueError, R.validate_schema,
                  R._ti_frames_to_df([]).drop(columns=["doppler"]))
    check("字段校验：缺列时指出缺失字段", "缺少必需列：doppler" in msg, msg)

    empty_csv = os.path.join(tmp, "empty.csv")
    with open(empty_csv, "w", encoding="utf-8") as f:
        f.write("")
    msg = _raises(ValueError, R.load_sim, empty_csv)
    check("仿真 CSV：空文件给出明确错误", "CSV 文件为空" in msg, msg)

    bad_csv = os.path.join(tmp, "bad.csv")
    with open(bad_csv, "w", encoding="utf-8") as f:
        f.write("frame_id,timestamp,range\n1,0.0,5.0\n")
    msg = _raises(ValueError, R.load_sim, bad_csv)
    check("仿真 CSV：缺列时指出缺失字段", "缺少必需列" in msg and "doppler" in msg, msg)

    try:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    except Exception:
        pass


if __name__ == "__main__":
    run()