# -*- coding: utf-8 -*-
"""
anomaly_algorithms.py —— 异常检测算法层

每个算法封装为一个类，统一继承 BaseAnomalyDetector 并实现 detect()，
便于组合、替换与扩展（策略模式）。所有算法自行实现核心逻辑，
不依赖 sklearn，体现对原理的理解。

算法清单：
    1. RuleBasedDetector      阈值规则检测（含离散告警量：门磁/水浸）
    2. ZScoreDetector         基于均值/标准差的离群点检测（3σ 原则）
    3. IQRDetector            四分位距箱线图离群检测（对偏态更稳健）
    4. EwmaDetector           指数加权移动平均 + 控制限，检出"持续小幅漂移"
                              —— 改进点：控制限随窗口自适应，抑制误报
    5. CusumDetector          累积和(SPC)突变检测，对缓变趋势最灵敏
                              —— 创新点：以滑动基线 μ0 替代固定目标值，
                                 适应基站昼夜负载差异
    6. EnsembleFusionDetector 多算法结果融合去重 + 置信度加权 + 级别提升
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
# 3. IQR 箱线图离群检测
# ======================================================================
class IQRDetector(BaseAnomalyDetector):
    """四分位距法：超出 [Q1-1.5IQR, Q3+1.5IQR] 判为离群（对偏态稳健）"""

    name = "IQR-Boxplot"

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def detect(self, sid, ts, series, metric):
        mask = _valid_mask(series)
        x = series[mask]
        if len(x) < 10 or metric in RuleBasedDetector.DISCRETE:
            return []
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        if iqr < 1e-9:
            return []
        lo, hi = q1 - self.factor * iqr, q3 + self.factor * iqr
        out = []
        for i in np.where(mask)[0]:
            v = series[i]
            if v < lo or v > hi:
                dist = (v - hi) if v > hi else (lo - v)
                rel = dist / iqr
                conf = min(1.0, 0.5 + rel / 3)
                out.append(self._make(
                    sid, metric, ts[i], v, AlertLevel.INFO, conf,
                    f"{metric.cn_name}={v:.2f} 超出箱线图围栏 "
                    f"[{lo:.2f}, {hi:.2f}]"))
        return out


# ======================================================================
# 4. EWMA 指数加权移动平均控制图
# ======================================================================
class EwmaDetector(BaseAnomalyDetector):
    """
    EWMA:  e_t = λ·x_t + (1-λ)·e_{t-1}
    控制限: μ ± L·σ·sqrt( λ²/(1-(1-λ)²⁽ᵗ⁺¹⁾) / 2 )  （随时间收敛的精确方差）

    相对简单固定限 EWMA 的改进：使用与稳态无关的"自适应启动方差"，
    避免序列初期因方差估计不足造成误报；并要求连续 m 点越限才报警，
    滤除单点噪声。
    """

    name = "EWMA-Adaptive"

    def __init__(self, lam: float = 0.2, L: float = 2.7, consec: int = 3):
        self.lam, self.L, self.consec = lam, L, consec

    @staticmethod
    def _robust_sigma(x: np.ndarray) -> float:
        """MAD 鲁棒标准差估计，退化时用样本方差"""
        med = np.median(x)
        s = 1.4826 * np.median(np.abs(x - med))
        return float(s) if s > 1e-9 else float(np.std(x))

    def detect(self, sid, ts, series, metric):
        mask = _valid_mask(series)
        x = series.copy().astype(float)
        if np.sum(mask) < 20 or metric in RuleBasedDetector.DISCRETE:
            return []
        head = x[:max(20, len(x) // 4)]                # 前段作为基线
        mu = float(np.median(head[~np.isnan(head)]))
        sigma = self._robust_sigma(head[~np.isnan(head)])
        if sigma < 1e-9:
            return []
        e = mu
        alerts, run = [], 0
        first_idx = None
        for t, v in enumerate(x):
            if not mask[t]:
                continue
            e = self.lam * v + (1 - self.lam) * e
            var_scale = np.sqrt(self.lam ** 2 /
                                (1 - (1 - self.lam) ** (t + 1)) / 2)
            upper = mu + self.L * sigma * var_scale
            lower = mu - self.L * sigma * var_scale
            if e > upper or e < lower:
                run += 1
                first_idx = t if first_idx is None else first_idx
                if run == self.consec:      # 达到连续确认长度才报警一次
                    dev = abs(e - mu) / sigma
                    level = (AlertLevel.CRITICAL if dev > 4
                             else AlertLevel.WARNING)
                    alerts.append(self._make(
                        sid, metric, ts[first_idx], series[first_idx],
                        level, min(1.0, 0.55 + dev / 8),
                        f"{metric.cn_name}自第{first_idx}点起 EWMA 均值漂移"
                        f"（偏移≈{dev:.1f}σ，持续越限≥{self.consec}点）"))
            else:
                run, first_idx = 0, None
        return alerts


# ======================================================================
# 5. CUSUM 累积和突变检测（滑动基线改进版）
# ======================================================================
class CusumDetector(BaseAnomalyDetector):
    """
    双向 CUSUM:
        S⁺_t = max(0, S⁺_{t-1} + (x_t - μ0) - K)
        S⁻_t = max(0, S⁻_{t-1} - (x_t - μ0) - K)
        当 S > H 时报突变。

    参数取经典经验值 K=0.5σ, H=4σ（允许检测约 1σ 的小漂移）。
    创新点：μ0 采用"滚动历史基线"（前 w 个样本的中位数）而非全序列均值，
    使算法能跟踪昼夜正常波动，只对真正的水平跳变敏感——
    相比传统固定基线 CUSUM，在含周期性负载的基站场景误报显著降低。
    """

    name = "CUSUM-Slide"

    def __init__(self, baseline_window: int = 48, k_sigma: float = 0.5,
                 h_sigma: float = 4.0, reset_after_alarm: bool = True):
        self.w = baseline_window
        self.k_sigma, self.h_sigma = k_sigma, h_sigma
        self.reset = reset_after_alarm

    def detect(self, sid, ts, series, metric):
        mask = _valid_mask(series)
        x = series.astype(float)
        n = len(x)
        if np.sum(mask) < self.w + 10 or metric in RuleBasedDetector.DISCRETE:
            return []
        head = x[:self.w][mask[:self.w]]
        sigma = EwmaDetector._robust_sigma(head) or 1e-6   # MAD 鲁棒估计
        K, H = self.k_sigma * sigma, self.h_sigma * sigma
        s_pos = s_neg = 0.0
        out, run_start = [], None
        for t in range(n):
            if not mask[t]:
                continue
            mu0 = float(np.median(x[max(0, t - self.w):t])) \
                if t >= 10 else float(np.median(head))
            d = x[t] - mu0
            s_pos = max(0.0, s_pos + d - K)
            s_neg = max(0.0, s_neg - d - K)
            if s_pos > H or s_neg > H:
                mag = max(s_pos, s_neg) / sigma
                if run_start is None:
                    run_start = t
                    direction = "上抬" if s_pos > s_neg else "下探"
                    out.append(self._make(
                        sid, metric, ts[run_start], x[run_start],
                        AlertLevel.WARNING, min(1.0, mag / 15 + 0.5),
                        f"{metric.cn_name}自该点起发生均值{direction}突变"
                        f"（CUSUM 统计量={mag:.1f}σ）"))
                else:   # 事件延续：更新峰值/置信度/级别与结束时刻
                    last = out[-1]
                    last.value = float(max((last.value, x[t]), key=abs))
                    last.confidence = min(1.0, last.confidence + 0.01)
                    if mag > 12:
                        last.level = AlertLevel.CRITICAL
                    head_txt = last.reason.split("（CUSUM")[0]
                    last.reason = (head_txt
                                   + f"（CUSUM 统计量={mag:.1f}σ，"
                                     f"持续至 {ts[t]:%m-%d %H:%M}）")
            else:
                run_start, s_pos, s_neg = None, 0.0, 0.0
        return out


# ======================================================================
# 6. 多算法融合器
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
