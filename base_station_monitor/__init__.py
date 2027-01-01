# -*- coding: utf-8 -*-
"""
base_station_monitor —— 通信基站动环数据异常分析系统（课程设计）

对外统一导出核心类，方便以库方式使用：
    from base_station_monitor import DataReaderFactory, DataAnalyzer, ...
"""

from .models import (AlertLevel, AnalysisReport, Anomaly, MetricType,
                     SensorRecord)
from .data_reader import (BaseDataReader, CsvDataReader, DataReaderFactory,
                          DataSourceError, TxtDataReader)
from .anomaly_algorithms import (BaseAnomalyDetector, CusumDetector,
                                 EnsembleFusionDetector, EwmaDetector,
                                 IQRDetector, RuleBasedDetector,
                                 ZScoreDetector)
from .data_analyzer import DataAnalyzer, StationProfile
from .result_exporter import (BaseExporter, ChartExporter, ConsoleExporter,
                              CsvExporter, HtmlExporter, JsonExporter)
from .main import BaseStationMonitorSystem, main

__version__ = "1.0.0"
__all__ = [
    "MetricType", "AlertLevel", "SensorRecord", "Anomaly", "AnalysisReport",
    "BaseDataReader", "CsvDataReader", "TxtDataReader", "DataReaderFactory",
    "DataSourceError",
    "BaseAnomalyDetector", "RuleBasedDetector", "ZScoreDetector",
    "IQRDetector", "EwmaDetector", "CusumDetector", "EnsembleFusionDetector",
    "DataAnalyzer", "StationProfile",
    "BaseExporter", "ConsoleExporter", "CsvExporter", "JsonExporter",
    "HtmlExporter", "ChartExporter",
    "BaseStationMonitorSystem", "main",
]
