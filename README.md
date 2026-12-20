# 车载毫米波雷达点云数据异常分析与可视化系统

Python + C 实现的毫米波雷达点云异常检测、可视化与上位机 Demo。

## 功能

- 数据清洗、全局/按帧统计
- 物理阈值异常检测 + 3σ 统计异常检测（逐行 / 向量化）
- 近场与零速静态杂波滤除
- 时间窗 DBSCAN 空间聚类、X-Y 俯视聚类图
- 微多普勒特征提取与人/车规则分类
- Excel 报表、matplotlib 图表、PySide6 上位机 GUI
- C 语言阈值检测 Demo 与性能对比
- 四种数据源：仿真 / RadIOCD 公开数据集 / TI 录制回放 / TI 串口实时

## 文件

| 文件 | 说明 |
|---|---|
| `main.py` | 主流程入口，一键串联 |
| `process_data.py` | 清洗、统计、阈值/3σ 检测、杂波滤除 |
| `visualize.py` | Range-Doppler 散点图、单帧异常折线图、X-Y 聚类图 |
| `gen_data.py` | 仿真数据生成 |
| `radar_source.py` | 数据源层（sim / radiocd / ti_replay / ti_serial） |
| `fetch_real_data.py` | 下载 RadIOCD 样例数据 |
| `cluster_analysis.py` | DBSCAN 时间窗聚类与簇统计 |
| `micro_doppler.py` | 微多普勒特征、规则分类、时频图 |
| `gui_app.py` | PySide6 上位机（五标签页） |
| `check_project.py` | 一键自检 |
| `radar_c_demo.c` | C 语言阈值检测 Demo |
| `perf_compare.py` | Python 同逻辑性能计时 |

## 运行

```bash
pip install -r requirements.txt
python main.py                  # 仿真数据
python main.py radiocd          # RadIOCD 真实数据
python main.py ti_replay x.dat  # TI 录制回放
python main.py ti_serial COM5   # TI 串口实时
python gui_app.py               # 上位机
python check_project.py         # 自检
```

结果输出到 `imgs/` 与 `output/`。

其他命令：`python gen_data.py [vehicle]`、`python micro_doppler.py [radiocd|radiocd_wall|sim_vehicle|--selftest]`、`python fetch_real_data.py`。

## C Demo

VS Code 打开本目录，在 `radar_c_demo.c` 按 `Ctrl+Shift+B` 编译并运行，`F5` 调试（MinGW 路径见 `.vscode/tasks.json`）。

## 数据引用

Kasnesis et al., *Introducing an indoor object classification dataset including sparse point clouds from mmWave radar*, Scientific Data 11, 842 (2024).

- 论文：https://www.nature.com/articles/s41597-024-03678-2
- 数据：https://zenodo.org/records/10731407
- 代码：https://github.com/ounospanas/RadIOCD