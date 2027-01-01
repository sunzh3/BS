# -*- coding: utf-8 -*-
"""
data_analyzer.py —— 核心分析模块（业务编排层）

DataAnalyzer 是系统的"大脑"，负责编排：
    数据分组 -> 多算法并行检测 -> 结果融合 -> 生成 AnalysisReport

低耦合体现：
    * DataAnalyzer 不关心数据来自 CSV/TXT/网络——只接收 List[SensorRecord]；
    * DataAnalyzer 不关心结果如何展示——只输出 AnalysisReport 对象；
    * 检测算法以列表注入（依赖倒置），更换算法组合无需改动本类。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .anomaly_algorithms import (BaseAnomalyDetector, CusumDetector,
                                 EnsembleFusionDetector, EwmaDetector,
                                 IQRDetector, RuleBasedDetector,
                                 ZScoreDetector, records_to_series)
from .models import AlertLevel, AnalysisReport, Anomaly, MetricType, \
    SensorRecord
from .random_forest import ImprovedRandomForestDetector


def default_detector_pipeline(
        include_random_forest: bool = True
) -> List[BaseAnomalyDetector]:
    """默认算法流水线：规则 + 统计 + 时序突变检测 (+ 改进随机森林)"""
    detectors: List[BaseAnomalyDetector] = [
        RuleBasedDetector(),
        ZScoreDetector(k=3.0),
        IQRDetector(factor=1.5),
        EwmaDetector(lam=0.2, L=2.7, consec=3),
        CusumDetector(baseline_window=48, k_sigma=0.5, h_sigma=4.0),
    ]
    if include_random_forest:
        # 机器学习分支：半监督改进随机森林（弱标签自学习，无需人工标注）
        detectors.append(ImprovedRandomForestDetector(
            n_estimators=40, max_depth=6, prob_threshold=0.55))
    return detectors


class StationProfile:
    """单基站的健康画像（供报告与可视化使用的派生统计量）"""

    def __init__(self, station_id: str,
                 timestamps: List, arrays: Dict[str, np.ndarray]):
        self.station_id = station_id
        self.timestamps = timestamps
        self.arrays = arrays
        self._stats: Dict[str, dict] = {}
        for key, arr in arrays.items():
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                continue
            self._stats[key] = {
                "mean": float(np.mean(valid)),
                "std": float(np.std(valid)),
                "min": float(np.min(valid)),
                "max": float(np.max(valid)),
                "p95": float(np.percentile(valid, 95)),
                "count": int(len(valid)),
            }

    def stat(self, metric_key: str) -> Optional[dict]:
        return self._stats.get(metric_key)

    @property
    def sample_count(self) -> int:
        return len(self.timestamps)


class DataAnalyzer:
    """动环数据异常分析器（核心功能模块）"""

    def __init__(self,
                 detectors: Optional[List[BaseAnomalyDetector]] = None,
                 fusion_weights: Optional[Dict[str, float]] = None,
                 include_random_forest: bool = True):
        # 依赖注入：允许外部传入自定义算法集合
        self.detectors = detectors or default_detector_pipeline(
            include_random_forest=include_random_forest)
        # 先验可靠性权重：规则最可靠 > CUSUM/EWMA > IQR/z-score；
        # 改进随机森林经交叉验证评估后给予较高权重（模型自学习证据）
        self.fusion_weights = fusion_weights or {
            "RuleThreshold": 1.2,
            "CUSUM-Slide": 1.1,
            "EWMA-Adaptive": 1.05,
            "ZScore-3sigma": 0.9,
            "IQR-Boxplot": 0.8,
            "IRF-RandomForest": 1.15,
        }
        # 事件压缩参数（可由外部调整）
        self.bucket_minutes = 120      # 融合时间桶
        self.max_events_per_metric = 4  # 每站每指标最多保留的异常事件数
        self.profiles: Dict[str, StationProfile] = {}
        self.candidate_count: int = 0     # 融合前候选异常数（用于评估去重效果）

    # ------------------------------------------------------------------
    @property
    def rf_detector(self) -> Optional[ImprovedRandomForestDetector]:
        """返回流水线中的改进随机森林检测器（若存在），供读取模型评估"""
        for det in self.detectors:
            if isinstance(det, ImprovedRandomForestDetector):
                return det
        return None

    def model_evaluation(self) -> Dict[str, dict]:
        """改进随机森林的训练质量报告：{站点/指标: OOB指标+特征重要性}"""
        det = self.rf_detector
        return dict(det.last_metrics) if det else {}

    # ------------------------------------------------------------------
    def analyze(self, records: List[SensorRecord]) -> AnalysisReport:
        """
        主入口：对全部记录执行多算法异常分析。

        Step1 按基站重组为对齐的 numpy 时序（数据结构优化）
        Step2 逐站逐指标运行所有检测器，收集候选异常
        Step3 时间桶融合去重、置信度加权、交叉印证升级
        Step4 汇总为 AnalysisReport
        """
        series_map = records_to_series(records)
        self.profiles = {
            sid: StationProfile(sid, ts, arrays)
            for sid, (ts, arrays) in series_map.items()
        }

        candidates: List[Anomaly] = []
        for sid, (ts, arrays) in series_map.items():
            for metric in MetricType:
                arr = arrays.get(metric.key)
                if arr is None or np.all(np.isnan(arr)):
                    continue
                for det in self.detectors:
                    try:
                        found = det.detect(sid, ts, arr, metric)
                        candidates.extend(found)
                    except Exception as exc:   # 单算法失败不影响整体
                        print(f"[Warn] {det.name} 分析 {sid}/"
                              f"{metric.key} 失败: {exc}")

        self.candidate_count = len(candidates)

        # ---- 融合（时间桶去重 + 加权投票 + 事件级压缩）----
        fusion = EnsembleFusionDetector(
            self.detectors, weights=self.fusion_weights,
            bucket_minutes=self.bucket_minutes,
            max_events_per_metric=self.max_events_per_metric)
        fused = fusion.fuse(candidates)

        report = AnalysisReport()
        report.extend(fused)
        print(f"[Analyzer] 候选异常 {self.candidate_count} 条 -> "
              f"融合后 {report.total} 条（去重率 "
              f"{(1 - report.total / max(self.candidate_count, 1)):.1%}）")
        return report

    # ------------------------------------------------------------------
    def health_score(self, report: AnalysisReport,
                     station_id: str) -> int:
        """
        基站健康度评分（0~100）：
        扣分模型 score = 100 - Σ(level_weight² × confidence × 3)，下限 0。
        体现"严重且高置信"异常对健康度的更大影响。
        """
        score = 100.0
        for a in report.by_station(station_id):
            score -= (a.level.weight ** 2) * a.confidence * 3.0
        return max(0, int(round(score)))

    def station_health_table(self,
                             report: AnalysisReport) -> List[Tuple]:
        """返回 [(站点, 健康分, 异常数, 严重数, 主要风险)] 排序表"""
        rows = []
        for sid in self.profiles:
            anomalies = report.by_station(sid)
            critical = sum(1 for a in anomalies
                           if a.level == AlertLevel.CRITICAL)
            risks = sorted({a.metric.cn_name for a in anomalies})
            main_risk = "、".join(risks[:3]) if risks else "无"
            rows.append((sid, self.health_score(report, sid),
                         len(anomalies), critical, main_risk))
        rows.sort(key=lambda r: r[1])          # 健康分低的排前面
        return rows
