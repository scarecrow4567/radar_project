/*
 * radar_c_demo.c —— 车载毫米波雷达点云异常检测 C 语言 Demo
 *
 * 功能：
 *   - 定义 RadarPoint 结构体 + 5 个固定测试点（3 正常 2 异常）+ 阈值判断函数 + 打印标注；
 *   - 用 clock() 计时，检测逻辑循环执行 1000 次，打印总耗时/单次平均耗时(ms)。
 *
 * 编译运行（VS Code，项目已配好 .vscode 任务）：
 *   打开本文件按 Ctrl+Shift+B 编译并运行；打断点按 F5 调试。
 *   手动命令行：将 C:\Qt\Tools\mingw1510_64\bin 加入 PATH 后
 *   gcc -Wall -g -static radar_c_demo.c -o radar_c_demo.exe，chcp 65001 后运行。
 *   本文件为 UTF-8，旧控制台手动运行前先执行 chcp 65001。
 */

#include <stdio.h>
#include <time.h>

/* 车载雷达标称量程 */
#define RANGE_MIN    0.5f
#define RANGE_MAX    120.0f
#define DOPPLER_MIN (-40.0f)
#define DOPPLER_MAX  40.0f

#define TEST_N 5
#define LOOPS  1000
#define BIG_N  5000

typedef struct {
    float range;    /* 目标距离，单位 m    */
    float doppler;  /* 目标速度，单位 km/h */
} RadarPoint;

/*
 * 阈值判断函数：逐字段判断是否超出标称量程。
 * 返回值：0=正常，1=距离超限，2=速度超限，3=距离和速度都超限
 */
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
        { 30.0f,  20.0f},    /* 点1：正常 */
        { 60.0f, -15.0f},    /* 点2：正常 */
        {100.0f,   5.0f},    /* 点3：正常 */
        {150.0f,  10.0f},    /* 点4：距离超限 */
        { 50.0f,  80.0f}     /* 点5：速度超限 */
    };
    static RadarPoint big_points[BIG_N]; /* 放全局区，避免栈溢出 */
    int i;
    int loop;
    int code;
    long total_hits = 0;
    long expect_hits;
    clock_t start, finish;
    double total_ms, avg_ms;

    printf("==== Day8：5 个测试点阈值检测 ====\n");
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

    /* 将 5 个测试点重复 1000 遍扩展为 5000 点，避免 clock() 精度导致测出 0 */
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

    printf("\n==== Day9：性能计时（循环 %d 次，单次遍历 %d 点） ====\n", LOOPS, BIG_N);
    printf("累计检出异常次数: %ld（理论值 %ld，二者应一致）\n", total_hits, expect_hits);
    printf("总耗时        : %.3f ms\n", total_ms);
    printf("单次平均耗时  : %.6f ms\n", avg_ms);
    printf("对比方法: 运行 python perf_compare.py，查看 Python 同逻辑耗时\n");

    return 0;
}
