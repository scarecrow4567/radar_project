# -*- coding: utf-8 -*-
"""
perf_compare.py —— Python 版阈值检测性能计时（与 radar_c_demo.c 同逻辑对比）。

5 个测试点（3 正常 2 异常）重复 1000 遍成 5000 点大数组；
外层循环 1000 次，每次完整遍历 5000 点做阈值判断；
用 time.perf_counter() 计时，打印总耗时与单次平均耗时（毫秒）。

运行：python perf_compare.py
"""

import time

# 与 C 版本保持一致
RANGE_MIN, RANGE_MAX = 0.5, 120.0
DOPPLER_MIN, DOPPLER_MAX = -40.0, 40.0

LOOPS = 1000
TEST_POINTS = [
    (30.0, 20.0),     # 正常
    (60.0, -15.0),    # 正常
    (100.0, 5.0),     # 正常
    (150.0, 10.0),    # 距离超限
    (50.0, 80.0),     # 速度超限
]
BIG_POINTS = TEST_POINTS * 1000


def check_point(p):
    """阈值判断：0=正常，1=距离超限，2=速度超限，3=两者都超限。"""
    r, d = p
    bad_range = 1 if (r < RANGE_MIN or r > RANGE_MAX) else 0
    bad_doppler = 1 if (d < DOPPLER_MIN or d > DOPPLER_MAX) else 0
    return bad_range + 2 * bad_doppler


def main():
    """循环 1000 次检测并统计耗时与异常次数。"""
    total_hits = 0
    start = time.perf_counter()
    for _ in range(LOOPS):
        for p in BIG_POINTS:
            if check_point(p) != 0:
                total_hits += 1
    finish = time.perf_counter()

    total_ms = (finish - start) * 1000.0
    avg_ms = total_ms / LOOPS
    expect_hits = 2 * 1000 * LOOPS

    print("==== Python 版性能计时（循环 {} 次，单次遍历 {} 点） ====".format(LOOPS, len(BIG_POINTS)))
    print("累计检出异常次数: {}（理论值 {}，二者应一致）".format(total_hits, expect_hits))
    print("总耗时        : {:.3f} ms".format(total_ms))
    print("单次平均耗时  : {:.6f} ms".format(avg_ms))
    print("对比方法: 与 radar_c_demo.c 运行输出的耗时对比，C 应远快于 Python")


if __name__ == "__main__":
    main()
