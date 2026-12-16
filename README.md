# 车载毫米波雷达点云数据异常分析与可视化系统

## 一、目录结构

```
radar_project/
├── .vscode/                       VS Code 编译/调试任务
├── data/radar_data.csv            仿真数据（100帧×50点，第50帧注入10个异常）
├── data/real/radiocd/             真实数据 CSV（RadIOCD 公开数据集，fetch_real_data.py 获取）
├── data/radar_data_vehicle.csv    车辆刚体仿真场景（python gen_data.py vehicle）
├── imgs/                          可视化图片输出目录
│   ├── range_doppler.png          距离-速度散点图
│   ├── frame_anomaly_count.png    单帧异常数量折线图
│   └── xy_clusters.png            X-Y 俯视聚类图（真实数据）
├── output/radar_report.xlsx       Excel 报表（仿真 3 个工作表；真实数据 4 个工作表含簇统计）
├── gen_data.py                    仿真数据生成
├── process_data.py                清洗、统计、阈值检测、3σ 检测、杂波滤除
├── visualize.py                   可视化图表（含 X-Y 俯视聚类图）
├── main.py                        主程序，一键串联全流程 + Excel 报表
├── radar_c_demo.c                 C 语言检测 Demo + clock() 性能计时
├── perf_compare.py                Python 同逻辑性能对比
├── radar_source.py                数据源层（sim/radiocd/ti_replay/ti_serial + TLV 解析）
├── fetch_real_data.py             下载 RadIOCD 真实数据并提取样例
├── cluster_analysis.py            自实现 DBSCAN 按时间窗聚类 + 簇统计
├── micro_doppler.py               微多普勒特征 + 人/车规则分类 + 时频图
├── gui_app.py                     PySide6 上位机 GUI（五标签页，复用 run_pipeline）
├── check_project.py               一键自检（退出码 0=全过）
└── README.md                      本说明
```

## 二、功能与文件对应

| 功能 | 所在文件 |
|---|---|
| 读取清洗、全局统计、按帧统计 | process_data.py |
| 物理阈值异常检测，is_abnormal / abnormal_type 两列 | process_data.py |
| 3σ 统计检测（按帧/全局双模式），与阈值异常合并去重 | process_data.py |
| Range-Doppler 散点图 + 单帧异常折线图 | visualize.py |
| 主程序串联 + Excel 报表 + 进度打印 | main.py |
| C 结构体 + 测试点 + 阈值函数 + 异常标注 | radar_c_demo.c |
| C 计时循环 1000 次 + Python 同逻辑对比 | radar_c_demo.c + perf_compare.py |

## 三、Python 运行步骤（Windows）

1. 在 `radar_project` 目录下打开命令行。
2. 一键运行全流程（推荐）：
   ```
   python main.py
   ```
   自动完成：读取 → 清洗 → 统计与异常检测 → 绘图 → Excel 报表。
3. 也可以分步单独运行：
   ```
   python gen_data.py        重新生成数据（已有 data/radar_data.csv 可跳过）
   python process_data.py    只看清洗、统计与异常检测的控制台结果
   python visualize.py       只生成图片
   python perf_compare.py    Python 性能计时
   ```
4. 切换 3σ 模式：
   - process_data.py 顶部 `SIGMA_MODE = "global"` 改成 `"frame"` 即按帧模式；
   - main.py 顶部 `CONFIG["sigma_mode"]` 同理。阈值也都在各自顶部配置区。

## 四、C 部分运行步骤（VS Code）

1. 打开 VS Code → 文件 → 打开文件夹 → 选 `radar_project` 文件夹。
2. 打开 radar_c_demo.c，按 **Ctrl+Shift+B**：默认任务"C: 编译并运行 radar_c_demo"
   自动编译并运行（任务自动切 UTF-8 代码页）。
3. 调试：点行号左侧打断点，按 **F5**。
4. 只编译不运行：Ctrl+Shift+P → 运行任务 → 选"C: 编译 radar_c_demo"。
5. 等效手动命令：
   ```
   set "PATH=C:\Qt\Tools\mingw1510_64\bin;%PATH%"
   gcc -Wall -g -static radar_c_demo.c -o radar_c_demo.exe
   chcp 65001
   radar_c_demo.exe
   ```
   PATH 中加入编译器目录不能省，否则 gcc 子进程找不到 DLL；
   `-static` 使 exe 不依赖 DLL，可独立运行。
6. 若 Qt 目录不存在：安装任意 MinGW-w64，把 .vscode 两个 json 中的编译器路径替换掉。
7. 性能对比：运行 C 程序后，再运行 `python perf_compare.py`。
   C 约 14 ms，Python 约 450 ms（不同机器数值不同，量级关系一致）。

## 五、真实数据（radiocd / ti_replay / ti_serial）

数据源层 radar_source.py 把 4 种来源统一成标准 7 列，下游检测/绘图/报表逻辑复用：

| 源 | 命令 | 说明 |
|---|---|---|
| sim | python main.py | 仿真数据（默认，带人工标签） |
| radiocd | python main.py radiocd | 公开真实数据集 RadIOCD（TI IWR1443Boost 实测） |
| ti_replay | python main.py ti_replay 录制.dat | 回放 TI 雷达 UART 录制文件（.dat/.bin，TLV 协议） |
| ti_serial | python main.py ti_serial COM5 | 串口实时接 TI 雷达板（需硬件 + pyserial） |

- 获取真实数据：`python fetch_real_data.py`（断点续传下载 RadIOCD.zip 约 82MB，
  只提取 2 个样例 CSV 到 data/real/radiocd/，随后删除临时包）；
- 真实数据输出自动带 `_radiocd` 等后缀，不覆盖仿真结果；
- 真实数据没有人工异常标签：is_anomaly 为空，报表自动跳过漏检/额外对比；
- 真实数据可能缺 snr：清洗只查核心列（CORE_COLUMNS），阈值检测自动跳过缺失字段；
- RadIOCD 列映射：range=√(X²+Y²+Z²)、azimuth=atan2(X,Y)、doppler=m/s×3.6、
  snr=10·log10(Intensity)；Presence 是目标类别标签，不是异常标签，不混用；
- TI TLV 协议：魔数 02 01 04 03 06 05 08 07 + 40 字节包头 + TLV
  （type1 检测点 x,y,z,velocity；type7 侧信息 snr/noise，单位 0.1dB）；
  `python radar_source.py` 可做协议自检；
- 接真实硬件：TI AWR1843/IWR1443 评估板刷 mmWave demo 固件，数据串口 921600，
  `python main.py ti_serial COMx`。

数据引用：Kasnesis et al., "Introducing an indoor object classification dataset including
sparse point clouds from mmWave radar", Scientific Data 11, 842 (2024).
论文 https://www.nature.com/articles/s41597-024-03678-2 ；
数据 https://zenodo.org/records/10731407 ；代码 https://github.com/ounospanas/RadIOCD

## 六、按场景阈值 + 杂波滤除

车载阈值直接套室内实测会把近场杂波/强反射误判为异常，因此增加场景阈值剖面与杂波滤除，
仿真基线保持不变：

1. **按场景阈值剖面**（main.py `CONFIG["scene_profiles"]`）：
   - vehicle：0.5~120m、±40km/h、±60°、5~30dB；
   - indoor：0.15~20m、±20km/h、±90°、5~45dB；
   - `CONFIG["scene"]="auto"` 按源自动选（sim=vehicle、真实=indoor），也可强制指定。
2. **杂波滤除**（process_data.py `filter_clutter`，仅真实源启用，开关 `CONFIG["clutter"]`）：
   - 近场杂波：range < 0.15m（每帧 7cm 处天线耦合/泄漏点）；
   - 静态杂波：|doppler| < 0.01km/h（墙面/桌面零速反射）；
   - 滤除发生在清洗之后、统计与检测之前，报表概览记录相关统计。

实测对比（human 场景，python main.py radiocd）：

| 指标 | 升级前 | 升级后 |
|---|---|---|
| 参与检测点数 | 511 | 286（剔除杂波 225 = 近场 140 + 静态 85） |
| 阈值异常 | 233 | 0 |
| 统计异常(3σ) | 0 | 8 |
| 异常占比 | 45.60% | 2.80% |

## 七、空间聚类 + 向量化检测 + 一键自检

1. **cluster_analysis.py（自实现 DBSCAN）**：eps 邻域定核心点、核心点密度可达扩簇、
   其余为噪声(-1)。距离矩阵用 numpy 广播一次算完。
   室内单帧点数过少，按 `window=5` 帧累积聚类；参数 eps=1.0m、min_samples=3。
   聚类结果不并入 is_abnormal，产出簇统计工作表与概览行。
2. **process_data.detect_threshold_anomalies_fast**：向量化阈值检测替代逐行 apply，
   与逐行版结果一致；main 默认使用快版，逐行版保留作对照。
3. **visualize.plot_xy_clusters**：取点数最多的时间窗，颜色=簇、灰叉=空间孤立点、
   等比例坐标、雷达原点十字线。
4. **check_project.py**：检查仿真基线、向量化等价（仿真+真实）、TLV 协议、DBSCAN 合成测试、
   杂波滤除计数、聚类计数、微多普勒分类，退出码 0=全过。

实测（human 场景）：35 簇、空间孤立点 40（14%）。
开关：`CONFIG["cluster"]`（enable_real/eps/min_samples/window）。

## 八、微多普勒人/车区分 + Qt 上位机

1. **micro_doppler.py**：每簇 5 特征 v_mean / v_std / spread_ratio / limb_frac / gait_score。
   gait_score 以簇质心 1.2m 为门跨全时段取点再逐帧平均，去均值自相关在 0.8~2.5Hz 取峰值。
   规则分类：|v|<0.5→静态其他；ratio<0.15 且 |v|>=15→车；
   ratio>=0.2 或 limb>=0.3 或 gait>=0.4→人；其余→未知。
   实测：车辆仿真 30/30 簇判车；human 9 人/20 未知；wall 17 人。
2. **gen_data.py vehicle 模式**：生成 data/radar_data_vehicle.csv（100帧×8刚体点，36±0.4km/h）。
3. **gui_app.py（PySide6 上位机）**：五标签页（RD散点/单帧异常/俯视聚类/微多普勒时频/
   分类特征表）+ 数据源下拉 + [运行分析]/[微多普勒分类] + 状态栏；
   `python gui_app.py --selftest` 无显示自检并抓 imgs/gui_preview.png。
4. 用法：`python gui_app.py`；`python micro_doppler.py [radiocd|radiocd_wall|sim_vehicle|--selftest]`。

## 九、验收自检结果

| 验收项 | 实测结果 |
|---|---|
| 统计与 CSV 一致 | 100 帧 / 5000 点 / 每帧 50 点 / 平均信噪比 17.95 dB |
| 阈值异常数量与标注一致 | 阈值异常 10 个 = 人工标注 10 个，漏检 0 |
| 3σ 检测 | 全局模式下 5 个速度突跳点带"速度统计异常"标签 |
| 可视化 | imgs 下 PNG 正常输出，中文正常显示 |
| 一键全流程 | main.py 无报错，Excel 含 3/4 个工作表 |
| C Demo | 精准标记 2 个异常；C 14.4 ms vs Python 453 ms（约 31 倍） |

## 十、注意事项

1. **用自备的 gen_data.py 时**：正常点需落在标称量程内，否则阈值检出的异常会多于 10 个人工标注点。
2. **按帧 3σ 模式的掩蔽效应**：第 50 帧被注入 10% 的突跳点，会把该帧自身均值/标准差拉高，
   突跳点可能落入该帧 3σ 区间内（仍会被阈值检测捕获）；
   全局模式用全量数据统计，因此默认使用全局模式。
