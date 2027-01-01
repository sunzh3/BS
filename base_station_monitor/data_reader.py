# -*- coding: utf-8 -*-
"""
data_reader.py —— 数据输入模块

职责（单一职责原则）：只负责"把外部文件变成内存中的 SensorRecord 列表"，
不涉及任何分析逻辑，与 DataAnalyzer 通过数据结构解耦。

面向对象设计要点：
    * 抽象基类 BaseDataReader 定义统一接口 read() -> List[SensorRecord]；
    * CsvDataReader / TxtDataReader 分别实现具体格式解析（策略模式），
      新增格式只需新增子类，无需修改既有代码（开闭原则）；
    * DataReaderFactory 依据扩展名自动选择解析器（工厂模式）。

数据清洗：缺失值剔除、非法数值剔除、时间排序，保证下游算法输入质量。
"""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Type

from .models import MetricType, SensorRecord

# 需要读取的数值指标列
NUMERIC_KEYS = [m.key for m in MetricType]
TIME_FMT = "%Y-%m-%d %H:%M:%S"


class DataSourceError(Exception):
    """数据源读取/解析异常"""


# ----------------------------------------------------------------------
# 抽象读取器
# ----------------------------------------------------------------------
class BaseDataReader(ABC):
    """所有文件格式读取器的抽象基类，统一对外接口"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise DataSourceError(f"数据文件不存在: {self.path}")

    @abstractmethod
    def _iter_rows(self) -> List[Dict[str, str]]:
        """子类实现：将文件解析为"行字典"列表"""

    # ---------------- 公共流程（模板方法） ----------------
    def read(self) -> List[SensorRecord]:
        """读取 + 清洗 + 转换为领域对象列表"""
        raw_rows = self._iter_rows()
        records: List[SensorRecord] = []
        dropped = 0
        for row in raw_rows:
            rec = self._parse_row(row)
            if rec is None:
                dropped += 1
            else:
                records.append(rec)
        if not records:
            raise DataSourceError(f"文件 {self.path.name} 中无有效数据")
        records.sort(key=lambda r: r.timestamp)   # 按时间排序，利于时序算法
        print(f"[DataReader] {self.path.name}: 有效记录 {len(records)} 条, "
              f"剔除脏数据 {dropped} 条")
        return records

    # ---------------- 行解析工具 ----------------
    @staticmethod
    def _parse_row(row: Dict[str, str]):
        ts_raw = (row.get("timestamp") or "").strip()
        sid = (row.get("station_id") or "").strip()
        try:
            ts = datetime.strptime(ts_raw, TIME_FMT)
        except ValueError:
            return None
        if not sid:
            return None
        metrics: Dict[str, float] = {}
        for key in NUMERIC_KEYS:
            val = (row.get(key) or "").strip()
            if val == "" or val.lower() == "nan":
                continue                     # 缺失值跳过该指标
            try:
                metrics[key] = float(val)
            except ValueError:
                return None                  # 整行非法则丢弃
        if len(metrics) < 3:                 # 指标过少的行视为无效
            return None
        return SensorRecord(timestamp=ts, station_id=sid, metrics=metrics)


# ----------------------------------------------------------------------
# CSV 读取器
# ----------------------------------------------------------------------
class CsvDataReader(BaseDataReader):
    """标准 CSV 文件读取器（自动兼容 UTF-8 BOM）"""

    def _iter_rows(self) -> List[Dict[str, str]]:
        with open(self.path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise DataSourceError("CSV 文件缺少表头")
            return [dict(r) for r in reader]


# ----------------------------------------------------------------------
# TXT 读取器（竖线分隔，首行为表头，允许 # 注释行）
# ----------------------------------------------------------------------
class TxtDataReader(BaseDataReader):
    """自定义分隔符 TXT 读取器，分隔符自动探测（| 或 , 或 制表符）"""

    def _detect_delimiter(self, header: str) -> str:
        for d in ("|", ",", "\t"):
            if d in header:
                return d
        return ","

    def _iter_rows(self) -> List[Dict[str, str]]:
        rows: List[Dict[str, str]] = []
        with open(self.path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f
                     if ln.strip() and not ln.startswith("#")]
        if not lines:
            raise DataSourceError("TXT 文件为空")
        delim = self._detect_delimiter(lines[0])
        header = [h.strip() for h in lines[0].split(delim)]
        for ln in lines[1:]:
            parts = [p.strip() for p in ln.split(delim)]
            if len(parts) != len(header):
                continue
            rows.append(dict(zip(header, parts)))
        return rows


# ----------------------------------------------------------------------
# 读取器工厂
# ----------------------------------------------------------------------
class DataReaderFactory:
    """根据文件扩展名创建对应读取器（注册表便于扩展新格式）"""

    _registry: Dict[str, Type[BaseDataReader]] = {
        ".csv": CsvDataReader,
        ".txt": TxtDataReader,
    }

    @classmethod
    def register(cls, ext: str, reader_cls: Type[BaseDataReader]) -> None:
        cls._registry[ext.lower()] = reader_cls

    @classmethod
    def create(cls, path: str | Path) -> BaseDataReader:
        ext = Path(path).suffix.lower()
        reader_cls = cls._registry.get(ext)
        if reader_cls is None:
            supported = ", ".join(cls._registry)
            raise DataSourceError(
                f"暂不支持的文件格式 '{ext}'（当前支持: {supported}）")
        return reader_cls(path)
