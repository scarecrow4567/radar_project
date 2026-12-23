import contextlib
import io
import os
import re
import shutil
import subprocess
import tempfile

import perf_compare
import process_data as P
from tests._util import check, info, skip

C_SRC = "radar_c_demo.c"
GCC_CANDIDATES = [r"C:\Qt\Tools\mingw1510_64\bin\gcc.exe", "gcc", "cc"]
LABEL_TO_CODE = {"正常": 0, "【异常】距离超限": 1, "【异常】速度超限": 2,
                 "【异常】距离超限、速度超限": 3}


def _defines():
    with open(C_SRC, encoding="utf-8") as f:
        text = f.read()
    out = {}
    for name in ("RANGE_MIN", "RANGE_MAX", "DOPPLER_MIN", "DOPPLER_MAX",
                 "LOOPS", "BIG_N", "TEST_N"):
        m = re.search(r"#define\s+{}\s+\(?\s*(-?[0-9.]+)f?\s*\)?".format(name), text)
        out[name] = float(m.group(1)) if m else None
    return out


def _find_gcc():
    for cand in GCC_CANDIDATES:
        path = cand if os.path.isabs(cand) else shutil.which(cand)
        if path and os.path.exists(path):
            return path
    return None


def _decode(raw):
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def run():
    d = _defines()
    check("C 源码宏定义可解析", all(v is not None for v in d.values()), "实际={}".format(d))
    check("C 阈值 == perf_compare.py 阈值",
          (d["RANGE_MIN"], d["RANGE_MAX"]) == (perf_compare.RANGE_MIN, perf_compare.RANGE_MAX)
          and (d["DOPPLER_MIN"], d["DOPPLER_MAX"]) == (perf_compare.DOPPLER_MIN, perf_compare.DOPPLER_MAX))
    veh = P.THRESHOLDS
    check("C 阈值 == process_data.THRESHOLDS 的 range/doppler",
          (d["RANGE_MIN"], d["RANGE_MAX"]) == tuple(veh["range"])
          and (d["DOPPLER_MIN"], d["DOPPLER_MAX"]) == tuple(veh["doppler"]))
    check("C 与 Python 工作量一致（LOOPS / 点数 / 测试点数）",
          d["LOOPS"] == perf_compare.LOOPS and d["BIG_N"] == len(perf_compare.BIG_POINTS)
          and d["TEST_N"] == len(perf_compare.TEST_POINTS))
    check("C 与 Python 期望命中数公式一致",
          2 * (int(d["BIG_N"]) // int(d["TEST_N"])) * int(d["LOOPS"]) == 2 * 1000 * perf_compare.LOOPS)

    py_codes = [perf_compare.check_point(p) for p in perf_compare.TEST_POINTS]
    check("Python 版 5 个测试点判定码为 [0,0,0,1,2]", py_codes == [0, 0, 0, 1, 2],
          "实际={}".format(py_codes))

    with contextlib.redirect_stdout(io.StringIO()) as buf:
        perf_compare.main()
    text = buf.getvalue()
    m = re.search(r"累计检出异常次数:\s*(\d+)（理论值\s*(\d+)", text)
    ok = bool(m) and m.group(1) == m.group(2) == "2000000"
    check("Python 版累计命中数 == 理论值 2000000", ok, "实际={}".format(m.groups() if m else None))
    t_py = re.search(r"总耗时\s*:\s*([0-9.]+) ms", text)
    py_ms = float(t_py.group(1)) if t_py else 0.0

    gcc = _find_gcc()
    if gcc is None:
        skip("C 编译与一致性对照", "未找到 gcc（可安装 MinGW 或把 gcc 加入 PATH）")
        return
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "radar_c_demo.exe" if os.name == "nt" else "radar_c_demo")
        comp = subprocess.run([gcc, "-std=c99", "-Wall", "-Wextra", "-O0", C_SRC, "-o", exe],
                              capture_output=True)
        err = _decode(comp.stderr)
        check("C 编译通过且 -Wall -Wextra 无警告",
              comp.returncode == 0 and "warning:" not in err.lower(),
              "rc={} stderr={}".format(comp.returncode, err.strip()[:200]))
        if comp.returncode != 0:
            return
        env = dict(os.environ)
        env["PATH"] = os.path.dirname(gcc) + os.pathsep + env.get("PATH", "")
        proc = subprocess.run([exe], capture_output=True, env=env)
        out = _decode(proc.stdout)
        check("C 程序运行返回 0", proc.returncode == 0, "rc={}".format(proc.returncode))
        m = re.search(r"累计检出异常次数:\s*(\d+)（理论值\s*(\d+)", out)
        check("C 版累计命中数 == 理论值 2000000（与 Python 一致）",
              bool(m) and m.group(1) == m.group(2) == "2000000",
              "实际={}".format(m.groups() if m else None))
        codes = []
        for line in out.splitlines():
            if line.startswith("点") and "->" in line:
                codes.append(LABEL_TO_CODE.get(line.split("->", 1)[1].strip()))
        check("C 版 5 个测试点判定码与 Python 逐点一致", codes == py_codes,
              "C={} Python={}".format(codes, py_codes))
        t_c = re.search(r"总耗时\s*:\s*([0-9.]+) ms", out)
        c_ms = float(t_c.group(1)) if t_c else 0.0
        check("C 版计时为正且打印计时方式",
              c_ms > 0 and ("QueryPerformanceCounter" in out or "clock_gettime" in out),
              "C={:.3f}ms".format(c_ms))
        if py_ms > 0 and c_ms > 0:
            info("性能对照（{}×{} 点，-O0）：C {:.1f} ms vs Python {:.1f} ms，C 快 {:.0f} 倍".format(
                int(d["LOOPS"]), int(d["BIG_N"]), c_ms, py_ms, py_ms / c_ms))


if __name__ == "__main__":
    run()