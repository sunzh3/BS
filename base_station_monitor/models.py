# -*- coding: utf-8 -*-
"""
models.py —— 数据模型层（领域对象定义）

本模块采用面向对象思想定义系统的核心领域对象：
    * MetricType   : 动环监测指标枚举（温度/湿度/电压/电流/门磁/水浸等）
    * SensorRecord : 单条采集记录（自定义对象，封装一条遥测数据及其属性）
    * Anomaly      : 单条异常检测结果（封装异常类型、级别、置信度等）
    * AnalysisReport: 分析报告（聚合容器，内部使用列表+字典保证查询效率）

设计说明（数据结构应用）：
    - SensorRecord 使用 __slots__ 减少内存开销，适合大规模数据；
    - AnalysisReport 内部用 dict[str, list[Anomaly]] 按基站索引异常，
      将"按站点检索"的时间复杂度从 O(n) 降为 O(1)；
    - 同时维护 Counter 统计字典，使汇总信息可在常数时间输出。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional


# ----------------------------------------------------------------------
# 1. 指标类型枚举
# ----------------------------------------------------------------------
class MetricType(Enum):
    """通信基站动环监测指标类型"""

    TEMPERATURE = ("temperature", "机房温度", "℃")
    HUMIDITY = ("humidity", "相对湿度", "%RH")
    AC_VOLTAGE = ("ac_voltage", "交流输入电压", "V")
    DC_VOLTAGE = ("dc_voltage", "直流输出电压", "V")
    LOAD_CURRENT = ("load_current", "负荷电流", "A")
    BATTERY_TEMP = ("battery_temp", "蓄电池温度", "℃")
    DOOR_CONTACT = ("door_contact", "门禁状态", "0/1")
    WATER_LEAK = ("water_leak", "水浸状态", "0/1")

    def __init__(self, key: str, cn_name: str, unit: str):
        self.key = key          # CSV 列名 / 程序内标识
        self.cn_name = cn_name  # 中文显示名
        self.unit = unit        # 计量单位

    @classmethod
    def from_key(cls, key: str) -> Optional["MetricType"]:
        """根据字符串键查找枚举成员（字典式 O(1) 查找）"""
        for member in cls:
            if member.key == key:
                return member
        return None


# ----------------------------------------------------------------------
# 2. 告警级别
# ----------------------------------------------------------------------
class AlertLevel(Enum):
    """异常告警级别（数值越大越严重，便于排序与比较）"""

    INFO = (1, "提示", "INFO")
    WARNING = (2, "警告", "WARNING")
    CRITICAL = (3, "严重", "CRITICAL")

    def __init__(self, weight: int, cn_name: str, tag: str):
        self.weight = weight
        self.cn_name = cn_name
        self.tag = tag

    def __lt__(self, other: "AlertLevel") -> bool:
        return self.weight < other.weight


# ----------------------------------------------------------------------
# 3. 传感器采集记录（自定义对象）
# ----------------------------------------------------------------------
@dataclass
class SensorRecord:
    """
    一条动环遥测采集记录。

    Attributes
    ----------
    timestamp : datetime  采集时刻
    station_id : str      基站编号（如 BS-001）
    metrics : dict        {指标key: 数值}，字典结构支持 O(1) 指标访问
    """

    __slots__ = ("timestamp", "station_id", "metrics")

    timestamp: datetime
    station_id: str
    metrics: Dict[str, float]

    def get(self, metric: MetricType, default: float = float("nan")) -> float:
        """安全获取某一指标值"""
        return self.metrics.get(metric.key, default)

    def to_row(self) -> dict:
        """转换为扁平字典（便于写入 DataFrame / CSV）"""
        row = {"timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
               "station_id": self.station_id}
        row.update(self.metrics)
        return row

    def __repr__(self) -> str:  # pragma: no cover
        return (f"SensorRecord({self.timestamp:%m-%d %H:%M}, "
                f"{self.station_id}, {len(self.metrics)}项指标)")


# ----------------------------------------------------------------------
# 4. 异常检测结果对象
# ----------------------------------------------------------------------
@dataclass
class Anomaly:
    """
    单条异常检测结果。

    Attributes
    ----------
    station_id : 发生异常的基站
    metric : 异常指标类型
    timestamp : 异常发生时刻
    value : 异常时刻的观测值
    algorithm : 检出该异常的算法名称
    level : 告警级别
    confidence : 置信度得分（不同算法归一化到 0~1）
    reason : 人类可读的异常原因描述
    """

    station_id: str
    metric: MetricType
    timestamp: datetime
    value: float
    algorithm: str
    level: AlertLevel
    confidence: float
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "station_id": self.station_id,
            "metric_key": self.metric.key,
            "metric": self.metric.cn_name,
            "unit": self.metric.unit,
            "timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "value": round(float(self.value), 3),
            "algorithm": self.algorithm,
            "level": self.level.cn_name,
            "level_tag": self.level.tag,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
        }

    def __repr__(self) -> str:  # pragma: no cover
        return (f"[{self.level.tag}] {self.station_id} {self.metric.cn_name} "
                f"@{self.timestamp:%m-%d %H:%M} value={self.value:.2f} "
                f"by {self.algorithm}")


# ----------------------------------------------------------------------
# 5. 分析报告（聚合容器）
# ----------------------------------------------------------------------
class AnalysisReport:
    """
    分析结果汇总容器。

    内部使用"列表 + 字典"组合结构：
        _anomalies        : list[Anomaly]           —— 保持检出顺序，便于遍历导出
        _by_station       : dict[str, list[Anomaly]]—— 按基站分桶，O(1) 检索
        _by_metric        : dict[str, list[Anomaly]]—— 按指标分桶
        _level_counter    : dict[str, int]          —— 级别计数，避免重复统计
    """

    def __init__(self) -> None:
        self.created_at: datetime = datetime.now()
        self._anomalies: List[Anomaly] = []
        self._by_station: Dict[str, List[Anomaly]] = {}
        self._by_metric: Dict[str, List[Anomaly]] = {}
        self._level_counter: Dict[str, int] = {lv.name: 0 for lv in AlertLevel}

    # ---------- 写入 ----------
    def add(self, anomaly: Anomaly) -> None:
        """添加一条异常（同时更新各索引，摊销 O(1)）"""
        self._anomalies.append(anomaly)
        self._by_station.setdefault(anomaly.station_id, []).append(anomaly)
        self._by_metric.setdefault(anomaly.metric.key, []).append(anomaly)
        self._level_counter[anomaly.level.name] += 1

    def extend(self, anomalies) -> None:
        for a in anomalies:
            self.add(a)

    # ---------- 读取 ----------
    @property
    def anomalies(self) -> List[Anomaly]:
        return self._anomalies

    def by_station(self, station_id: str) -> List[Anomaly]:
        """按基站检索异常：哈希表 O(1)"""
        return self._by_station.get(station_id, [])

    def by_metric(self, metric_key: str) -> List[Anomaly]:
        """按指标检索异常：哈希表 O(1)"""
        return self._by_metric.get(metric_key, [])

    @property
    def stations(self) -> List[str]:
        return sorted(self._by_station.keys())

    @property
    def total(self) -> int:
        return len(self._anomalies)

    def level_summary(self) -> Dict[str, int]:
        """各级别数量摘要（预先计数，无需重新遍历）"""
        return dict(self._level_counter)

    def top_stations(self, n: int = 5) -> List[tuple]:
        """异常最多的前 n 个基站（按数量降序）"""
        ranked = sorted(self._by_station.items(),
                        key=lambda kv: len(kv[1]), reverse=True)
        return [(sid, len(lst)) for sid, lst in ranked[:n]]

    def summary_text(self) -> str:
        """生成控制台友好的摘要文本"""
        lines = [
            "=" * 62,
            "            通信基站动环数据异常分析 —— 结果摘要",
            "=" * 62,
            f"分析时间          : {self.created_at:%Y-%m-%d %H:%M:%S}",
            f"涉及基站数        : {len(self._by_station)}",
            f"检出异常总数      : {self.total}",
            f"  ├─ 严重(CRITICAL): {self._level_counter['CRITICAL']}",
            f"  ├─ 警告(WARNING) : {self._level_counter['WARNING']}",
            f"  └─ 提示(INFO)    : {self._level_counter['INFO']}",
            "-" * 62,
            "异常最多的基站(Top5):",
        ]
        for sid, cnt in self.top_stations(5):
            lines.append(f"    {sid:<10s} 异常 {cnt} 条")
        lines.append("=" * 62)
        return "\n".join(lines)
