# -*- coding: utf-8 -*-
"""
anomaly_algorithms.py —— 异常检测算法层

每个算法封装为一个类，统一继承 BaseAnomalyDetector 并实现 detect()，
便于组合、替换与扩展（策略模式）。所有算法自行实现核心逻辑，
不依赖 sklearn，体现对原理的理解。

算法清单：
    1. RuleBasedDetector      阈值规则检测（含离散告警量：门磁/水浸）
    2. ZScoreDetector         稳健 z-score 离群点检测（中位数/MAD 估计）
    3. EnsembleFusionDetector 多算法结果融合去重 + 置信度加权 + 级别提升
                              —— 独立编排组件（不继承 BaseAnomalyDetector），
                                 输入为各检测器的候选异常列表；
                              —— 改进点：同一(站点,指标,时间窗)内被多个
                                 算法交叉印证的异常，级别自动上调

时间复杂度均为 O(N)（N 为单站单指标样本数），适合流式增量扩展。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import AlertLevel, Anomaly, MetricType, SensorRecord


# ======================================================================
# 抽象检测器基类
# ======================================================================
class BaseAnomalyDetector(ABC):
    """异常检测器统一接口"""

    name: str = "Base"

    @abstractmethod
    def detect(self,
               station_id: str,
               timestamps: Sequence[datetime],
               series: np.ndarray,
               metric: MetricType) -> List[Anomaly]:
        """
        针对某基站某指标的时序数组进行异常检测。

        Returns: list[Anomaly]
        """

    # ---- 公共工具：生成异常对象 ----
    def _make(self, sid, metric, ts, value, level, conf, reason) -> Anomaly:
        return Anomaly(station_id=sid, metric=metric, timestamp=ts,
                       value=float(value), algorithm=self.name,
                       level=level, confidence=float(conf), reason=reason)


def _valid_mask(series: np.ndarray) -> np.ndarray:
    return ~np.isnan(series)


# ======================================================================
# 1. 阈值规则检测
# ======================================================================
class RuleBasedDetector(BaseAnomalyDetector):
    """
    专家规则/阈值越限检测。
    连续量：超出 [low, high] 即告警，超限幅度决定级别；
    离散量：门磁、水浸置 1 直接告警（安全类事件一律 CRITICAL）。
    """

    name = "RuleThreshold"

    RULES: Dict[str, Tuple[float, float]] = {
        # metric_key: (下限, 上限)  —— 依据 YD/T 通信局站电源维护规程经验值
        MetricType.TEMPERATURE.key:   (5.0, 35.0),
        MetricType.HUMIDITY.key:      (20.0, 80.0),
        MetricType.AC_VOLTAGE.key:    (187.0, 242.0),
        MetricType.DC_VOLTAGE.key:    (46.0, 57.5),
        MetricType.LOAD_CURRENT.key:  (0.0, 60.0),
        MetricType.BATTERY_TEMP.key:  (5.0, 45.0),
        MetricType.DOOR_CONTACT.key:  (0.0, 0.0),   # 离散：只允许 0
        MetricType.WATER_LEAK.key:    (0.0, 0.0),   # 离散：只允许 0
    }
    DISCRETE = {MetricType.DOOR_CONTACT, MetricType.WATER_LEAK}

    def detect(self, sid, ts, series, metric):
        out: List[Anomaly] = []
        lo, hi = self.RULES.get(metric.key, (-np.inf, np.inf))
        mask = _valid_mask(series)
        if metric in self.DISCRETE:
            idx = np.where((series > 0.5) & mask)[0]
            for i in idx:
                out.append(self._make(
                    sid, metric, ts[i], series[i], AlertLevel.CRITICAL, 1.0,
                    f"{metric.cn_name}状态置位（越限>{hi}），疑似安全事件"))
            return out
        over_hi = (series > hi) & mask
        under_lo = (series < lo) & mask
        span = max(hi - lo, 1e-9)
        for i in np.where(over_hi | under_lo)[0]:
            v = series[i]
            exceed = (v - hi) if v > hi else (lo - v)
            ratio = exceed / span                     # 超限幅度比例
            level = (AlertLevel.CRITICAL if ratio > 0.15
                     else AlertLevel.WARNING if ratio > 0.05
                     else AlertLevel.INFO)
            conf = min(1.0, 0.6 + ratio * 2)
            out.append(self._make(
                sid, metric, ts[i], v, level, conf,
                f"{metric.cn_name}={v:.2f}{metric.unit} 越限"
                f"（正常区间[{lo}, {hi}]，超幅{exceed:.2f}）"))
        return out


# ======================================================================
# 2. 3σ z-score 离群检测
# ======================================================================
class ZScoreDetector(BaseAnomalyDetector):
    """统计离群点检测：|x-μ|/σ > k 判为异常（默认 k=3）"""

    name = "ZScore-3sigma"

    def __init__(self, k: float = 3.0):
        self.k = k

    def detect(self, sid, ts, series, metric):
        mask = _valid_mask(series)
        x = series[mask]
        if len(x) < 10 or metric in RuleBasedDetector.DISCRETE:
            return []
        # 改进点：用中位数/MAD 代替均值/标准差（鲁棒 z-score），
        # 避免异常样本自身"污染"统计量导致漏检或误报
        mu = float(np.median(x))
        sigma = float(1.4826 * np.median(np.abs(x - mu)))  # MAD->σ 换算
        if sigma < 1e-9:
            sigma = float(np.std(x))
        if sigma < 1e-9:
            return []
        out = []
        for pos, i in enumerate(np.where(mask)[0]):
            z = abs(series[i] - mu) / sigma
            if z > self.k:
                level = (AlertLevel.WARNING if z > 5 else AlertLevel.INFO)
                conf = min(1.0, (z - self.k) / 4 + 0.5)
                out.append(self._make(
                    sid, metric, ts[i], series[i], level, conf,
                    f"{metric.cn_name}偏离均值 {z:.1f}σ "
                    f"(μ={mu:.2f}, σ={sigma:.2f})"))
        return out


# ======================================================================
# 3. 多算法融合器（独立编排组件，不继承 BaseAnomalyDetector）
# ======================================================================
class EnsembleFusionDetector:
    """
    融合策略：
      (1) 按 (station, metric, 时间桶) 聚合各算法的候选异常；
      (2) 置信度加权投票：score = Σ(conf_i · weight_i)，权重按算法先验可靠性设定；
      (3) 交叉印证升级：≥2 个独立算法命中同一时间桶 → 级别上调一级；
      (4) 输出唯一、可解释的综合异常列表（记录全部佐证算法）。
    """

    name = "Ensemble"

    def __init__(self, detectors: List[BaseAnomalyDetector],
                 weights: Dict[str, float] = None,
                 bucket_minutes: int = 120,
                 max_events_per_metric: int = 8):
        self.detectors = detectors
        self.weights = weights or {}
        self.bucket = timedelta(minutes=bucket_minutes)
        self.max_events = max_events_per_metric

    def fuse(self, candidates: List[Anomaly]) -> List[Anomaly]:
        # ---- 第一层：按 (站点, 指标, 时间桶) 聚合去重 ----
        groups: Dict[Tuple[str, str, int], List[Anomaly]] = defaultdict(list)
        for a in candidates:
            key = (a.station_id, a.metric.key,
                    int(a.timestamp.timestamp() // self.bucket.total_seconds()))
            groups[key].append(a)

        merged_all: List[Anomaly] = []
        for key, lst in groups.items():
            lst.sort(key=lambda a: a.confidence, reverse=True)
            # 同一时间桶内每个算法只保留置信度最高的一条，抑制逐点刷屏
            dedup: Dict[str, Anomaly] = {}
            for a in lst:
                base = a.algorithm.split("+")[0]
                if base not in dedup:
                    dedup[base] = a
            lst = sorted(dedup.values(),
                         key=lambda a: a.confidence, reverse=True)
            best = lst[0]
            algos = sorted({a.algorithm for a in lst})
            score = sum(a.confidence * self.weights.get(a.algorithm, 1.0)
                        for a in lst)
            level = best.level
            reason_extra = ""
            if len(algos) >= 2:                      # 交叉印证 → 升级
                if level == AlertLevel.INFO:
                    level = AlertLevel.WARNING
                elif level == AlertLevel.WARNING:
                    level = AlertLevel.CRITICAL
                reason_extra = f"；经 {'+'.join(algos)} 多算法交叉印证"
            merged = Anomaly(
                station_id=best.station_id, metric=best.metric,
                timestamp=min(a.timestamp for a in lst),
                value=max(lst, key=lambda a: abs(a.value)).value,
                algorithm="+".join(algos), level=level,
                confidence=min(1.0, score / max(len(algos), 1) +
                               0.1 * (len(algos) - 1)),
                reason=best.reason + reason_extra)
            merged_all.append(merged)

        # ---- 第二层：事件级压缩（改进点）----
        # 同一 (站点, 指标) 的连续告警桶合并为"一次异常事件"，
        # 记录起止时间与峰值；仅保留严重度最高的前 max_events 个事件，
        # 避免长时间故障刷屏、突出运维重点。
        by_metric: Dict[Tuple[str, str], List[Anomaly]] = defaultdict(list)
        for m in sorted(merged_all, key=lambda a: a.timestamp):
            by_metric[(m.station_id, m.metric.key)].append(m)

        fused: List[Anomaly] = []
        for (sid, mkey), evs in by_metric.items():
            events: List[Anomaly] = []
            cur: Optional[Anomaly] = None
            gap = self.bucket * 2          # 超过 2 个桶视为新事件
            for m in evs:
                if cur is not None and \
                        (m.timestamp - cur.timestamp) <= gap:
                    # 扩展当前事件区间（记录起止时间与峰值）
                    hours = int((m.timestamp - cur.timestamp)
                                .total_seconds() // 3600)
                    cur.reason = (cur.reason.split("（事件区间")[0]
                                  + f"（事件区间 {cur.timestamp:%m-%d %H:%M}"
                                    f"~{m.timestamp:%m-%d %H:%M}，"
                                    f"已持续约{hours}小时）")
                    peak = max((cur.value, m.value), key=abs)
                    cur.value = float(peak)
                    cur.confidence = min(1.0, max(cur.confidence,
                                                  m.confidence) + 0.02)
                    if m.level.weight > cur.level.weight:
                        cur.level = m.level
                else:
                    cur = m
                    events.append(cur)
            events.sort(key=lambda a: (a.level.weight, a.confidence),
                        reverse=True)
            fused.extend(events[:self.max_events])

        fused.sort(key=lambda a: (a.level.weight, a.confidence), reverse=True)
        return fused


# ======================================================================
# 便捷函数：将 SensorRecord 列表转为 (时间戳, 指标数组) 结构
# ======================================================================
def records_to_series(records: List[SensorRecord]
                      ) -> Dict[str, Tuple[List[datetime],
                                           Dict[str, np.ndarray]]]:
    """
    按 station_id 分桶，返回:
        {station: (timestamps, {metric_key: np.ndarray})}
    缺失采样点以 NaN 填充，保证时间轴对齐。
    """
    by_station: Dict[str, List[SensorRecord]] = defaultdict(list)
    for r in records:
        by_station[r.station_id].append(r)

    result = {}
    for sid, recs in by_station.items():
        recs.sort(key=lambda r: r.timestamp)
        ts = [r.timestamp for r in recs]
        arrays: Dict[str, np.ndarray] = {}
        for m in MetricType:
            arrays[m.key] = np.array(
                [r.metrics.get(m.key, np.nan) for r in recs], dtype=float)
        result[sid] = (ts, arrays)
    return result
