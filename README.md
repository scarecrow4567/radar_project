# 车载毫米波雷达点云数据异常分析与可视化系统

基于 Python + C 的毫米波雷达点云处理项目：数据清洗 → 异常检测 → 空间聚类 → 微多普勒时频分析 → 报表与上位机。

## 功能

- 四种数据源：仿真 / RadIOCD 公开数据集 / TI 录制回放 / TI 串口实时
- 数据清洗、全局与按帧统计、近场与零速静态杂波滤除
- 物理阈值异常检测 + 3σ 统计异常检测（逐行与向量化双实现，结果一致）
- 时间窗 DBSCAN 空间聚类（自实现：暴力 / 网格索引 / cKDTree 三种邻域搜索）
- 跨时间窗轨迹关联、步频自相关、FFT、STFT 微多普勒时频分析
- 人 / 车 / 静态规则分类基线与评价指标（准确率、P/R/F1、混淆矩阵）
- Excel 报表、matplotlib 图表、PySide6 上位机（QThread 异步、进度、取消）
- TI mmWave TLV 二进制协议解析（半包 / 粘包 / 非法包处理）
- C 语言阈值检测 Demo 与性能对比
- 170+ 项自动化测试

## 目录结构

```
radar_project/
├── main.py               主流程入口
├── radar_source.py       数据源层与 TI TLV 解析
├── process_data.py       清洗、统计、异常检测、杂波滤除
├── cluster_analysis.py   DBSCAN 邻域搜索与时间窗聚类
├── micro_doppler.py      轨迹关联、微多普勒特征、STFT、分类与评估
├── visualize.py          图表绘制
├── gui_app.py            PySide6 上位机
├── check_project.py      自动化测试运行器
├── dbscan_compare.py     邻域搜索性能对照
├── perf_compare.py       Python 阈值检测计时
├── radar_c_demo.c        C 语言阈值检测 Demo
├── gen_data.py           仿真数据生成
├── fetch_real_data.py    下载 RadIOCD 样例
├── tests/                6 组测试模块
├── data/                 仿真与真实数据
├── imgs/  output/        运行产物
└── requirements.txt
```

## 环境

Python 3.9+：

```bash
pip install -r requirements.txt
```

可选依赖 `scipy`、`scikit-learn`：未安装时 `check_project.py` 中相关对照项显示 `[SKIP]`，主流程不受影响。

## 运行

```bash
python main.py                  # 仿真数据，全流程
python main.py radiocd          # RadIOCD 真实数据
python main.py ti_replay x.dat  # TI 录制回放
python main.py ti_serial COM5   # TI 串口实时采集
```

`main.py` 每次只处理一个数据源，不带参数时使用仿真数据。输出位于 `imgs/*.png`、`output/radar_report*.xlsx`、`output/clean_data*.csv`。

其他入口：

```bash
python micro_doppler.py [radiocd|radiocd_wall|sim_vehicle|sim]   # 微多普勒分析与分类
python micro_doppler.py --eval      # 合成数据与真实数据评估
python micro_doppler.py --selftest  # 最小自检
python gui_app.py                   # 上位机
python gui_app.py --selftest        # 上位机离屏自检
python check_project.py             # 全部测试
python dbscan_compare.py            # DBSCAN 性能对照
python gen_data.py [vehicle]        # 重新生成仿真数据
python fetch_real_data.py           # 重新下载 RadIOCD 样例
```

## 上位机

- 数据源下拉框选择 仿真 / RadIOCD / TI 回放 / TI 串口；回放会弹出文件选择框，串口可编辑 COM 口并刷新。
- “运行分析”执行完整流程，勾选“分析后自动做微多普勒分类”时追加分类；处理在工作线程中进行，界面显示进度与日志，可随时“取消”。
- 标签页：RD散点、单帧异常、俯视聚类、点密度、STFT时频、分类结果、运行日志。
- 工作线程运行期间会重定向进程级标准输出，此期间不要在主线程 `print`。

## 测试

```bash
python check_project.py
```

依次运行 6 组测试：TLV 协议解析、数据清洗与异常检测、DBSCAN 聚类、微多普勒与分类、GUI 核心逻辑、C/Python 阈值一致性。每项显示 `[PASS]` / `[FAIL]` / `[SKIP]`，末尾打印汇总；全部通过时退出码为 0，否则为 1。

## 架构

```mermaid
flowchart TD
    A[radar_source.py<br/>sim / radiocd / ti_replay / ti_serial] --> B[process_data.clean_df<br/>清洗与字段校验]
    B --> C[process_data.filter_clutter<br/>近场与静态杂波滤除]
    C --> D[process_data.detect_all<br/>阈值 + 3σ 异常检测]
    D --> E[cluster_analysis.add_cluster_labels<br/>时间窗 DBSCAN]
    D --> F[visualize.py<br/>RD 散点 / 单帧异常 / 俯视聚类]
    D --> G[main.export_excel<br/>Excel 报表]
    E --> F
    E --> H[micro_doppler.analyze<br/>轨迹关联 → 特征 → STFT → 规则分类]
    F --> I[imgs/ 与 output/]
    G --> I
    H --> I
    J[gui_app.py<br/>QThread 工作线程] -.调用.-> D
    J -.调用.-> H
```

## 算法要点

- 异常检测：阈值检测逐行版与向量化版共享同一判定逻辑；3σ 检测支持全局与分帧两种模式；合并后输出 `is_abnormal` 与 `abnormal_type`。
- 聚类：暴力版 N×N 距离矩阵仅作参考；默认使用 eps 网格索引（9 邻格候选），可选 cKDTree；三种方式结果逐点一致。
- 微多普勒：轨迹级平均速度序列 → 步频自相关（滞后分箱、去趋势、显著性门限）→ FFT / STFT → 调制频率与调制信噪比。
- TLV 解析：魔数搜索、包头与 TLV 长度边界检查、检测点数量一致性检查；无魔数时仅保留末尾 7 字节，避免缓冲区无限增长。

## 实测结果（2026-12-23，本机）

耗时随机器负载波动较大，表中同时给出空载与有负载两组数值。

| 项目 | 结果 |
|---|---|
| 仿真数据 5000 点 | 阈值异常 10、3σ 异常 10、合并 10；与人工标注对比漏检 0、额外 0 |
| RadIOCD human | 511 → 286 点（近场 140 + 静态 85）；3σ 异常 8；35 簇 / 40 孤立点 |
| 阈值检测 20000 点 | 空载：逐行约 155 ms、向量化约 9 ms；有负载：逐行 1142–1256 ms、向量化 35–40 ms（提速 18–32 倍） |
| DBSCAN N=3000 | 空载：暴力 391 ms（距离矩阵约 216 MB）、网格 124 ms、cKDTree 106 ms、sklearn 15 ms；有负载：1618 / 776 / 516 / 66 ms；结果逐点一致 |
| C 与 Python（1000×5000 点） | 空载：C 约 10 ms、Python 约 0.5 s；有负载：C 26–60 ms、Python 2.1–3.1 s；命中数均为 2,000,000 |
| 合成数据分类 | 156 簇，规则基线准确率 1.000 |
| 真实数据分类 | 66 簇（14 正 / 52 负）；规则基线 0.621；逻辑回归 5 折交叉验证 0.909；跨场景 0.892 / 0.690 |
| 自动化测试 | 174/174 通过（Python 3.13 与 Python 3.9 均通过） |

## 已知局限

- RadIOCD 样例中的目标是静态物体（志愿者佩戴雷达走向物体），没有车辆，也没有行走人体；`Presence` 是“感兴趣物体 / 背景”的逐帧标注。因此人 / 车规则分类在真实数据上只是域不匹配对照；真实数据上有标签支撑的任务是“感兴趣物体 vs 背景噪声”，且样本仅 66 簇，逻辑回归结果为初步结果。
- 真实数据的多普勒速度高度量化（约 0.53 km/h 一档），STFT 图只能作演示，不能作为微多普勒有效性的证据。
- 规则分类阈值是人工设定的基线，未经真实人 / 车数据验证；合成数据准确率 1.000 只说明生成器与规则一致。
- 轨迹关联是贪心最近邻（无运动模型、无全局最优），属于目标跟踪的前置步骤，不是完整跟踪。
- TI 串口实时采集只在模拟串口上验证了解析逻辑，未在真实雷达硬件上测试。

## C Demo

VS Code 打开本目录，在 `radar_c_demo.c` 按 `Ctrl+Shift+B` 编译并运行，`F5` 调试（MinGW 路径见 `.vscode/tasks.json`）。计时使用墙钟（Windows `QueryPerformanceCounter` / POSIX `clock_gettime`）。

## 数据引用

Kasnesis et al., *Introducing an indoor object classification dataset including sparse point clouds from mmWave radar*, Scientific Data 11, 842 (2024).

- 论文：https://www.nature.com/articles/s41597-024-03678-2
- 数据：https://zenodo.org/records/10731407
- 代码：https://github.com/ounospanas/RadIOCD
