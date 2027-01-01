# -*- coding: utf-8 -*-
"""
main.py —— 系统主控（Facade 外观模式）

BaseStationMonitorSystem 将"读取 -> 分析 -> 展示/导出"三大模块组装为
完整流水线，对外只暴露 run() 一个入口，体现外观模式与低耦合协作：

    DataReader(工厂选择) --> List[SensorRecord]
            │
        DataAnalyzer（多算法 + 融合）--> AnalysisReport
            │
   Console / CSV / JSON / HTML / Chart Exporters（并行输出）

运行方式（在项目根目录 /workspace 下）：
    python -m base_station_monitor.main                     # 默认: 自动生成数据并分析 CSV
    python -m base_station_monitor.main --input data/motion_env_data.txt   # 读取 TXT
    python -m base_station_monitor.main --no-charts         # 跳过绘图
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .data_analyzer import DataAnalyzer
from .data_generator import build_default_dataset
from .data_reader import DataReaderFactory, DataSourceError
from .models import AlertLevel
from .result_exporter import (ChartExporter, ConsoleExporter, CsvExporter,
                              HtmlExporter, JsonExporter,
                              RandomForestChartExporter)

PKG_ROOT = Path(__file__).resolve().parent


class BaseStationMonitorSystem:
    """通信基站动环数据异常分析系统（外观类，负责流程编排）"""

    def __init__(self, input_path: str | Path,
                 output_dir: str | Path = None,
                 enable_charts: bool = True,
                 enable_random_forest: bool = True):
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir or PKG_ROOT / "output")
        self.enable_charts = enable_charts
        self.reader = DataReaderFactory.create(self.input_path)
        self.analyzer = DataAnalyzer(
            include_random_forest=enable_random_forest)
        self.exporters = [ConsoleExporter(self.output_dir),
                          CsvExporter(self.output_dir),
                          JsonExporter(self.output_dir),
                          HtmlExporter(self.output_dir)]
        if enable_charts:
            self.exporters.append(ChartExporter(self.output_dir))
            if enable_random_forest:
                self.exporters.append(
                    RandomForestChartExporter(self.output_dir))

    # ------------------------------------------------------------------
    def run(self) -> int:
        print("#" * 62)
        print("#        通信基站动环数据异常分析系统 v1.0 (课程设计)")
        print("#" * 62)
        t0 = time.perf_counter()
        try:
            # ---- 阶段1：数据输入 ----
            print(f"\n>>> [1/3] 数据输入模块：读取 {self.input_path.name}")
            records = self.reader.read()

            # ---- 阶段2：核心分析 ----
            print(f"\n>>> [2/3] 核心分析模块：运行 "
                  f"{len(self.analyzer.detectors)} 种检测算法并融合")
            for det in self.analyzer.detectors:
                print(f"      · {det.name}")
            report = self.analyzer.analyze(records)

            # ---- 阶段3：结果展示与导出 ----
            print(f"\n>>> [3/3] 结果展示模块：控制台 + 文件导出 "
                  f"-> {self.output_dir}/")
            for exporter in self.exporters:
                exporter.export(report, self.analyzer)

        except DataSourceError as exc:
            print(f"[错误] 数据源问题: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:               # 兜底，保证演示不中断
            print(f"[错误] 系统运行异常: {exc}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return 2

        elapsed = time.perf_counter() - t0
        crit = report.level_summary()[AlertLevel.CRITICAL.name]
        print(f"\n✔ 分析完成，用时 {elapsed:.2f}s。共检出异常 "
              f"{report.total} 条（其中严重 {crit} 条）。")
        print("  输出文件：anomaly_details.csv / analysis_result.json / "
              "analysis_report.html"
              + (" / chart_*.png" if self.enable_charts else ""))
        return 0


# ----------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="通信基站动环数据异常分析系统")
    parser.add_argument("--input", "-i", default=None,
                        help="输入数据文件路径(.csv/.txt)；缺省时自动"
                             "生成模拟数据到 data/ 目录并读取 CSV")
    parser.add_argument("--output", "-o", default=None,
                        help="结果输出目录，默认 base_station_monitor/output")
    parser.add_argument("--no-charts", action="store_true",
                        help="不生成 PNG 可视化图表")
    parser.add_argument("--no-random-forest", action="store_true",
                        help="禁用改进随机森林检测分支（仅保留规则+统计算法）")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    input_path = args.input
    if input_path is None:                    # 无输入则先生成演示数据集
        data_dir = PKG_ROOT / "data"
        csv_path = data_dir / "motion_env_data.csv"
        if not csv_path.exists():
            print(">>> 未指定输入文件，正在生成模拟动环数据集 ...")
            paths = build_default_dataset(data_dir)
            print(f"    已生成: {paths['csv'].name}, {paths['txt'].name} "
                  f"-> {data_dir}/")
        input_path = csv_path
    system = BaseStationMonitorSystem(input_path,
                                      output_dir=args.output,
                                      enable_charts=not args.no_charts,
                                      enable_random_forest=(
                                          not args.no_random_forest))
    return system.run()


if __name__ == "__main__":
    sys.exit(main())
