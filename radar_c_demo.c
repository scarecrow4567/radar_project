#include <stdio.h>
#include <time.h>

#define RANGE_MIN    0.5f
#define RANGE_MAX    120.0f
#define DOPPLER_MIN (-40.0f)
#define DOPPLER_MAX  40.0f

#define TEST_N 5
#define LOOPS  1000
#define BIG_N  5000

typedef struct {
    float range;
    float doppler;
} RadarPoint;

int check_point(RadarPoint p)
{
    int bad_range = 0;
    int bad_doppler = 0;
    if (p.range < RANGE_MIN || p.range > RANGE_MAX) {
        bad_range = 1;
    }
    if (p.doppler < DOPPLER_MIN || p.doppler > DOPPLER_MAX) {
        bad_doppler = 1;
    }
    return bad_range + 2 * bad_doppler;
}

int main(void)
{
    RadarPoint points[TEST_N] = {
        { 30.0f,  20.0f},
        { 60.0f, -15.0f},
        {100.0f,   5.0f},
        {150.0f,  10.0f},
        { 50.0f,  80.0f}
    };
    static RadarPoint big_points[BIG_N];
    int i;
    int loop;
    int code;
    long total_hits = 0;
    long expect_hits;
    clock_t start, finish;
    double total_ms, avg_ms;

    printf("==== 5 个测试点阈值检测 ====\n");
    for (i = 0; i < TEST_N; i++) {
        code = check_point(points[i]);
        printf("点%d: 距离=%7.2f m, 速度=%7.2f km/h -> ",
               i + 1, points[i].range, points[i].doppler);
        if (code == 0) {
            printf("正常\n");
        } else if (code == 1) {
            printf("【异常】距离超限\n");
        } else if (code == 2) {
            printf("【异常】速度超限\n");
        } else {
            printf("【异常】距离超限、速度超限\n");
        }
    }

    for (i = 0; i < BIG_N; i++) {
        big_points[i] = points[i % TEST_N];
    }

    start = clock();
    for (loop = 0; loop < LOOPS; loop++) {
        for (i = 0; i < BIG_N; i++) {
            if (check_point(big_points[i]) != 0) {
                total_hits++;
            }
        }
    }
    finish = clock();

    total_ms = (double)(finish - start) * 1000.0 / CLOCKS_PER_SEC;
    avg_ms = total_ms / LOOPS;
    expect_hits = 2L * (BIG_N / TEST_N) * LOOPS;

    printf("\n==== 性能计时（循环 %d 次，单次遍历 %d 点） ====\n", LOOPS, BIG_N);
    printf("累计检出异常次数: %ld（理论值 %ld，二者应一致）\n", total_hits, expect_hits);
    printf("总耗时        : %.3f ms\n", total_ms);
    printf("单次平均耗时  : %.6f ms\n", avg_ms);
    printf("对比方法: 运行 python perf_compare.py，查看 Python 同逻辑耗时\n");

    return 0;
}