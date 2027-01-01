# 通信基站动环数据异常分析系统（课程设计）

基于 **Python 面向对象思想** 实现的通信基站动力环境（动环）监控数据异常分析系统，
覆盖 **数据输入 → 核心分析 → 结果展示** 完整链路。

## 一、系统架构（OOP 设计）

```
base_station_monitor/
├── models.py              # 领域模型层：MetricType/AlertLevel(枚举)、
│                          #   SensorRecord/Anomaly(dataclass)、AnalysisReport(聚合容器)
├── data_reader.py         # 数据输入模块：BaseDataReader(ABC) + Csv/Txt 读取器 + 工厂
├── data_generator.py      # 仿真数据源：SimulationDataSource（注入5类故障剧本）
├── anomaly_algorithms.py  # 算法层：BaseAnomalyDetector(ABC) + 2种检测器 + 独立融合编排组件
├── random_forest.py       # 机器学习层：自实现CART/随机森林 + 改进随机森林检测器(IRF)
├── data_analyzer.py       # 核心业务编排：DataAnalyzer + StationProfile（健康度评分）
├── result_exporter.py     # 结果展示模块：BaseExporter(ABC) + Console/Csv/Json/Html/Chart
└── main.py                # 外观类 BaseStationMonitorSystem（流程编排，唯一入口 run()）
```

应用的设计模式与原则：

| 模式/原则 | 体现位置 |
|---|---|
| 抽象基类 + 模板方法 | `BaseDataReader.read()`、`BaseAnomalyDetector.detect()`、`BaseExporter.export()` |
| 策略模式 | 继承 `BaseAnomalyDetector` 的检测算法（规则阈值/稳健Z-Score/IRF）可插拔组合，依赖注入进 `DataAnalyzer`；融合层为独立编排组件，不在此策略体系内 |
| 工厂模式 | `DataReaderFactory` 按扩展名注册/创建读取器（开闭原则，新增格式只加子类） |
| 外观模式 | `BaseStationMonitorSystem` 对外仅暴露 `run()` |
| 单一职责/低耦合 | 读取、分析、导出三层互不依赖实现细节，仅通过 `SensorRecord` / `AnalysisReport` 数据结构传递 |

## 二、数据结构应用

- `SensorRecord.__slots__` + `metrics: dict` —— 降低内存开销、指标 O(1) 访问；
- `AnalysisReport` 内部维护 `list[Anomaly]`（保序导出）+ `dict[str, list]`（按站点/指标分桶，检索 O(1)）+ 级别计数字典（摘要常数时间输出）；
- 分析前将记录重组为对齐的 `numpy.ndarray` 时序（缺失填 NaN），使各算法均为 O(N) 向量化处理。

## 三、核心算法（自行实现，不依赖 sklearn）

1. **RuleThreshold** —— 阈值规则（参考 YD/T 电源维护规程），含门磁/水浸离散告警；
2. **ZScore-3σ** —— 改进：用中位数/MAD 鲁棒统计量代替均值/标准差，防止异常样本污染统计量；
3. **IRF-RandomForest（改进随机森林）** —— 半监督机器学习分支（`random_forest.py`，自实现 CART + 森林，不依赖 sklearn）：
   - 特征工程：当前值、一/二阶差分、鲁棒滚动 z-score、EWMA 偏移、日内周期 sin/cos 编码；
   - 弱标签自学习：由规则阈值自动生成训练标签，免人工标注；
   - **改进A 训练样本净化**：正例须邻域越限比例达标（剔除传感器毛刺噪声标签）；
   - **改进B 类别不平衡加权投票**：叶节点类频率按逆类先验归一化后跨树平均，提升少数类（故障）召回；
   - **改进C 前向时序块（walk-forward）+ 隔离带 + out-of-fold 告警 + 严格 OOB 评估**：按时间切块后第 i 折仅用测试块之前的历史块训练（杜绝"用未来数据给过去打分"），并因滚动窗口特征回看 w=min(48, N//3) 个点而在每折训练/测试边界剔除 gap=max(w,60) 个缓冲点作隔离带（防止边界样本特征经窗口伸入测试期）；**告警概率直接取各折在其未见测试块上的 out-of-fold 打分**（不再另训全量模型给自身训练样本评分——那会让"见过样本的树"给出系统性偏乐观的概率，K 折沦为白算），首块无历史可训，由全量模型补分并按 `n_insample_first_block` 如实披露为部署口径；袋外评估采用 sklearn 同语义的逐树掩码方案——每个样本仅由"bootstrap 未抽中它的那部分树"投票打分（`predict_proba_oob`），杜绝旧实现中"全森林平均含自训练树"导致的指标虚高；置换特征重要性同样在各折未见测试段上重评估取均值，估计 P/R/F1 与关键特征贡献；
   - 输出异常概率曲线与关键判障特征解释，接入融合层参与交叉印证升级。
4. **EnsembleFusion（融合编排组件）** —— 独立编排组件：`EnsembleFusionDetector` 不继承 `BaseAnomalyDetector`（其输入是多路检测器的结果列表而非原始时序，职责是编排聚合而非单路检测），流程为时间桶去重 → 置信度加权投票 → ≥2 算法交叉印证自动升级告警级别 → 事件级压缩（起止时间/峰值）。

派生功能：基站健康度评分（扣分模型 `100 - Σ(level²·conf·3)`）、风险排名。

## 四、运行方式

```bash
pip install numpy matplotlib pandas        # pandas 可选

python -m base_station_monitor.main                       # 自动生成模拟数据并分析 CSV
python -m base_station_monitor.main --input base_station_monitor/data/motion_env_data.txt   # 读取 TXT
python -m base_station_monitor.main --no-charts           # 跳过绘图
python -m base_station_monitor.main --no-random-forest    # 禁用改进随机森林分支（对比演示）
```

## 五、结果输出（output/ 目录）

| 文件 | 说明 |
|---|---|
| 控制台 | 摘要 + 基站健康度排名条形图 + Top15 严重异常明细 + IRF 模型 OOB 评估表 |
| `anomaly_details.csv` | 异常明细（utf-8-sig，Excel 直接打开） |
| `analysis_result.json` | 结构化结果（meta 统计 + 健康表 + 异常列表 + random_forest_model 评估） |
| `analysis_report.html` | 带样式分析报告（卡片/表格/进度条 + IRF 模型质量小节） |
| `chart_timeseries.png` | 重点基站指标时序曲线 + 异常点分级标注 |
| `chart_statistics.png` | 各站异常堆叠柱状图 + 告警级别占比饼图 |
| `chart_random_forest.png` | 改进随机森林专题：异常概率曲线 + 弱标签对照 + 置换特征重要性 |
