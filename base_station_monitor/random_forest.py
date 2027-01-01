# -*- coding: utf-8 -*-
"""
random_forest.py —— 改进随机森林异常检测模块（自实现，不依赖 sklearn）

包含两部分：
    1. 轻量级 CART 决策树 + 随机森林分类器（RandomForestClassifierLite）
       * 基尼系数分裂准则；
       * 特征列采样（colsample）+ 行内子采样，保证树间多样性；
       * max_depth / min_samples_leaf 复杂度控制。
    2. ImprovedRandomForestDetector —— 面向动环监控场景的"改进随机森林"
       异常分析器，继承 BaseAnomalyDetector 策略接口，可直接注入
       DataAnalyzer 流水线参与多算法融合。

针对经典随机森林在本场景下的三点改进：
    改进A 训练样本净化（label denoising）：
        弱标签由规则引擎产生后，仅保留落在"稳定异常段"内的样本作为正例
        （要求邻域越限比例 >= anomaly_ratio_min），剔除传感器单点毛刺等
        噪声标签，避免模型把瞬时抖动学成故障模式。
    改进B 类别不平衡自适应加权投票：
        正常样本远多于故障样本。叶节点记录类频率向量，预测时按训练集
        类先验做逆频率归一化（balanced weighting），再跨树取平均，
        显著改善少数类（故障）的召回率。
    改进C 前向时序块（walk-forward）+ 隔离带 + OOB 式评估：
        按时间顺序将样本切分为 K 个互斥块，第 i 折仅用测试块之前的历史
        块训练（严禁"用未来数据训练、给过去打分"）；且因滚动窗口特征
        （基线/EWMA 回看 w=min(48, N//3) 个点）会跨越块边界，训练块与
        测试块之间再剔除 gap=max(w,60) 个缓冲点作隔离带，防止测试样本
        的特征经窗口"看到"测试期标签。每折保证正负两类均非空。泛化
        指标与特征重要性由袋外(OOB)样本估计，无需额外留出集。

特征工程（体现对动环数据特征的理解）：
    x_t            当前值
    Δx_t, Δ²x_t    一阶/二阶差分（变化速率与加速度）
    r_t            相对滚动基线的偏离度 (x-mu_w)/sigma_w（鲁棒 MAD 基线）
    ewma_dev       EWMA 平滑值相对基线的偏移（刻画持续性趋势）
    hour_sin/cos   日内周期编码（区分昼夜正常波动与真实故障）
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .anomaly_algorithms import BaseAnomalyDetector, RuleBasedDetector
from .models import AlertLevel, Anomaly, MetricType


# ======================================================================
# 1. CART 决策树（基尼系数，二叉回归式结构、叶存类频率向量）
# ======================================================================
class _Node:
    """决策树节点：内部节点存分裂条件，叶节点存类别频率分布"""

    __slots__ = ("feature", "threshold", "left", "right", "class_freq")

    def __init__(self):
        self.feature: Optional[int] = None
        self.threshold: Optional[float] = None
        self.left: Optional["_Node"] = None
        self.right: Optional["_Node"] = None
        self.class_freq: Optional[np.ndarray] = None   # 叶节点概率分布


class DecisionTreeClassifierLite:
    """简易 CART 分类树（gini 准则），支持 max_depth/min_samples_leaf"""

    def __init__(self, max_depth: int = 6, min_samples_leaf: int = 5,
                 n_classes: int = 2):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_classes = n_classes
        self.root: Optional[_Node] = None

    # ---------------- 训练 ----------------
    def fit(self, X: np.ndarray, y: np.ndarray,
            feature_ids: Sequence[int]) -> "DecisionTreeClassifierLite":
        self._X, self._y = X, y
        self._rng = random.Random(getattr(self, "_seed", 42))
        self.root = self._grow(np.arange(len(y)), 0, list(feature_ids))
        return self

    def _gini(self, labels: np.ndarray) -> float:
        cnt = Counter(labels.tolist())
        n = len(labels)
        if n == 0:
            return 0.0
        return 1.0 - sum((c / n) ** 2 for c in cnt.values())

    def _best_split(self, idx: np.ndarray,
                    cand_feats: Sequence[int]) -> Tuple[Optional[int],
                                                        Optional[float]]:
        y = self._y[idx]
        parent_gini = self._gini(y)
        best_gain, bf, bt = 1e-12, None, None
        n = len(idx)
        for f in cand_feats:
            col = self._X[idx, f]
            order = np.argsort(col, kind="mergesort")
            ys, xs = y[order], col[order]
            # 增量统计左右子节点的类计数 -> O(n) 扫描求最优阈值
            left_cnt = np.zeros(self.n_classes)
            right_cnt = np.bincount(ys, minlength=self.n_classes).astype(float)
            for i in range(1, n):
                if xs[i] == xs[i - 1]:
                    continue
                left_cnt[ys[i - 1]] += 1
                right_cnt[ys[i - 1]] -= 1
                nl, nr = i, n - i
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                gl = 1.0 - sum((c / nl) ** 2 for c in left_cnt if c > 0)
                gr = 1.0 - sum((c / nr) ** 2 for c in right_cnt if c > 0)
                gain = parent_gini - (nl * gl + nr * gr) / n
                if gain > best_gain:
                    best_gain, bf, bt = gain, f, (xs[i - 1] + xs[i]) / 2.0
        return bf, bt

    def _leaf(self, idx: np.ndarray) -> _Node:
        node = _Node()
        freq = np.bincount(self._y[idx], minlength=self.n_classes).astype(float)
        node.class_freq = freq / max(freq.sum(), 1.0)
        return node

    def _grow(self, idx: np.ndarray, depth: int,
              feat_pool: List[int]) -> _Node:
        y = self._y[idx]
        if (depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf
                or len(np.unique(y)) == 1):
            return self._leaf(idx)
        # 每节点随机抽取 sqrt(F)~F 个候选特征（列采样，降低方差）
        k = max(2, int(math.sqrt(len(feat_pool))) + 1)
        cand = self._rng.sample(feat_pool, min(k, len(feat_pool)))
        f, t = self._best_split(idx, cand)
        if f is None:
            return self._leaf(idx)
        mask = self._X[idx, f] <= t
        node = _Node()
        node.feature, node.threshold = f, t
        node.left = self._grow(idx[mask], depth + 1, list(feat_pool))
        node.right = self._grow(idx[~mask], depth + 1, list(feat_pool))
        return node

    # ---------------- 预测 ----------------
    def predict_proba_row(self, x: np.ndarray) -> np.ndarray:
        node = self.root
        while node.class_freq is None:
            node = node.left if x[node.feature] <= node.threshold \
                else node.right
        return node.class_freq


# ======================================================================
# 2. 随机森林（含类平衡加权投票 + 置换特征重要性）
# ======================================================================
class RandomForestClassifierLite:
    """
    随机森林分类器（自实现核心逻辑）：
      * bootstrap 行采样训练多棵 CART 树；
      * 预测时对叶节点类频率做"逆类先验"归一化（改进B），再平均投票；
      * OOB 袋外评估给出准确率/召回/F1 与置换(permutation)特征重要性。
    """

    def __init__(self, n_estimators: int = 60, max_depth: int = 6,
                 min_samples_leaf: int = 5, colsample: float = 0.7,
                 seed: int = 2027):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.colsample = colsample
        self.seed = seed
        self.trees: List[DecisionTreeClassifierLite] = []
        # 每棵树的袋外掩码：trees[t] 对应的 oob_masks[t][i]=True 表示样本 i
        # 未被第 t 棵树的 bootstrap 抽中，第 t 棵树对它的打分才是"无泄漏"的
        self.oob_masks: List[np.ndarray] = []
        self.class_prior: Optional[np.ndarray] = None
        self.n_features: int = 0
        self._train_X: Optional[np.ndarray] = None
        self._train_y: Optional[np.ndarray] = None

    # ---------------- 训练 ----------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifierLite":
        rng = random.Random(self.seed)
        n, self.n_features = X.shape
        self.class_prior = np.bincount(y, minlength=2).astype(float) / n
        self._train_X, self._train_y = X, y
        self.trees, self.oob_masks = [], []
        feat_pool = list(range(self.n_features))
        for _ in range(self.n_estimators):
            boot = np.fromiter((rng.randrange(n) for _ in range(n)),
                               dtype=int, count=n)
            oob_mask = np.ones(n, dtype=bool)
            oob_mask[boot] = False
            tree = DecisionTreeClassifierLite(self.max_depth,
                                              self.min_samples_leaf)
            tree._seed = rng.randrange(1 << 30)
            k = max(2, int(self.colsample * self.n_features))
            cols = rng.sample(feat_pool, k)
            tree.fit(X[boot], y[boot], cols)
            self.trees.append(tree)
            self.oob_masks.append(oob_mask)
        return self

    # ---------------- 预测 ----------------
    @staticmethod
    def _normalize(p: np.ndarray) -> np.ndarray:
        s = p.sum()
        return p / s if s > 0 else np.array([0.5, 0.5])

    def _row_proba(self, x: np.ndarray,
                   trees: Optional[Sequence[DecisionTreeClassifierLite]] = None
                   ) -> np.ndarray:
        """
        改进B：叶频率按训练类先验做逆频率归一化后再平均。
        trees=None 时对全森林平均（用于新样本推理）；传入子集时只对
        子集平均——OOB 场景必须传"未见过该样本的树"，否则样本会被
        "见过它的树"打分，指标系统性虚高。
        """
        acc = np.zeros(2)
        prior = self.class_prior if self.class_prior is not None \
            else np.array([0.5, 0.5])
        prior = np.maximum(prior, 1e-3)
        for tree in (self.trees if trees is None else trees):
            acc += self._normalize(tree.predict_proba_row(x) / prior)
        return self._normalize(acc)

    def _oob_trees_for(self, i: int) -> List[DecisionTreeClassifierLite]:
        """仅返回把样本 i 留在袋外的树（样本从未参与其训练）"""
        return [t for t, m in zip(self.trees, self.oob_masks) if m[i]]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.vstack([self._row_proba(x) for x in X])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_proba_oob(self, X: Optional[np.ndarray] = None) -> np.ndarray:
        """
        严格的袋外概率：样本 i 只由"没见过它的那部分树"投票，
        与 sklearn 的 oob_decision_function_ 语义一致。
        """
        Xm = self._train_X if X is None else X
        n = Xm.shape[0]
        out = np.full((n, 2), np.nan)
        for i in range(n):
            trees = self._oob_trees_for(i)
            if trees:
                out[i] = self._row_proba(Xm[i], trees)
        return out

    # ---------------- OOB 评估 ----------------
    def oob_metrics(self) -> dict:
        """
        袋外混淆矩阵 -> 以"异常类"为正类的 P/R/F1/Acc。
        每个样本的 OOB 预测由其专属"未见树子集"投票产生，杜绝自评分泄漏。
        """
        if not self.trees or self._train_y is None:
            return {}
        y_true = self._train_y
        proba = self.predict_proba_oob()
        tp = fp = fn = tn = 0
        n_eval = 0
        for i in range(len(y_true)):
            if np.isnan(proba[i]).any():
                continue                     # 极少数样本被所有树抽中，跳过
            n_eval += 1
            pred = int(np.argmax(proba[i]))
            truth = int(y_true[i])
            if pred == 1 and truth == 1:
                tp += 1
            elif pred == 1 and truth == 0:
                fp += 1
            elif pred == 0 and truth == 1:
                fn += 1
            else:
                tn += 1
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        acc = (tp + tn) / n_eval if n_eval else 0.0
        return {"oob_accuracy": round(acc, 4), "precision": round(prec, 4),
                "recall": round(rec, 4), "f1": round(f1, 4),
                "n_oob": n_eval}

    def permutation_importance(self, n_repeats: int = 5) -> np.ndarray:
        """
        置换特征重要性：打乱某列后 OOB 正确率的下降量均值。
        相比 Gini 重要性无偏，能真实反映各特征对判障的贡献。
        注意：必须用"当前森林"对袋外样本重新预测（训练期逐树投票的
        历史记录无法反映整列扰动的影响，会得到全零的错误结果）；
        且每个样本仍只允许由没见过它的树打分，保持 OOB 无泄漏语义。
        """
        if not self.trees or self._train_y is None:
            return np.zeros(self.n_features)
        rng = np.random.default_rng(self.seed)
        eval_idx = np.where(self.predict_proba_oob()[:, 0] >= 0)[0]
        y_true = {i: int(self._train_y[i]) for i in eval_idx}

        def _oob_accuracy(Xm: np.ndarray) -> float:
            correct = 0
            for i in eval_idx:
                trees = self._oob_trees_for(i)
                pred = int(np.argmax(self._row_proba(Xm[i], trees)))
                if pred == y_true[i]:
                    correct += 1
            return correct / max(len(eval_idx), 1)

        base = _oob_accuracy(self._train_X)
        imp = np.zeros(self.n_features)
        for f in range(self.n_features):
            drops = []
            for _ in range(n_repeats):
                Xp = self._train_X.copy()
                Xp[eval_idx, f] = rng.permutation(Xp[eval_idx, f])
                drops.append(base - _oob_accuracy(Xp))
            imp[f] = float(np.mean(drops))
        return imp


# ======================================================================
# 3. 特征工程
# ======================================================================
FEATURE_NAMES = ["value", "diff1", "diff2", "robust_z",
                 "ewma_dev", "hour_sin", "hour_cos"]


def build_features(ts: Sequence, series: np.ndarray) -> np.ndarray:
    """
    为单站单指标时序构造特征矩阵 (N, F)。缺失点各行填 0（不参与训练）。
    全部使用 numpy 向量化计算，整体 O(N)。
    """
    x = series.astype(float)
    n = len(x)
    filled = _ffill_bfill(x)

    diff1 = np.diff(filled, prepend=filled[0])
    diff2 = np.diff(diff1, prepend=diff1[0])

    # 鲁棒滚动基线（窗口中位数/MAD），刻画相对局部常态的偏离
    w = min(48, max(8, n // 3))
    mu_w = np.full(n, np.nan)
    sd_w = np.full(n, np.nan)
    for i in range(n):
        seg = filled[max(0, i - w):i + 1]
        mu_w[i] = np.median(seg)
        mad = 1.4826 * np.median(np.abs(seg - mu_w[i]))
        sd_w[i] = mad if mad > 1e-9 else max(seg.std(), 1e-6)
    robust_z = (filled - mu_w) / sd_w

    # EWMA 偏移（lambda=0.25）
    e = filled.copy()
    lam = 0.25
    for i in range(1, n):
        e[i] = lam * filled[i] + (1 - lam) * e[i - 1]
    ewma_dev = (e - mu_w) / sd_w

    hours = np.array([t.hour + t.minute / 60.0 for t in ts])
    feats = np.column_stack([
        filled, diff1, diff2,
        np.clip(robust_z, -20, 20), np.clip(ewma_dev, -20, 20),
        np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24),
    ])
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _ffill_bfill(x: np.ndarray) -> np.ndarray:
    """NaN 前向+后向填充（保持序列连续，供差分/EWMA 使用）"""
    out = x.copy()
    n = len(out)
    last = np.nan
    for i in range(n):
        if np.isnan(out[i]):
            out[i] = last
        else:
            last = out[i]
    nxt = np.nan
    for i in range(n - 1, -1, -1):
        if np.isnan(out[i]):
            out[i] = nxt if not np.isnan(nxt) else 0.0
        else:
            nxt = out[i]
    return out


# ======================================================================
# 4. 改进随机森林异常检测器（接入统一策略接口）
# ======================================================================
class ImprovedRandomForestDetector(BaseAnomalyDetector):
    """
    半监督改进随机森林异常检测：
      Step1 用规则阈值生成弱标签（免人工标注）；
      Step2 改进A：邻域一致性过滤，只保留"稳定异常段"的正例，去标签噪声；
      Step3 前向时序块（改进C）：第 i 折只用测试块之前、且隔出隔离带
            的历史块训练，在未参与训练的后续时段上推理，得到无自评分
            泄漏的 out-of-fold 概率，直接作为告警判定依据；首块无历史
            可训，由全量模型补分（部署口径，单独计数披露）；
      Step4 概率 > prob_threshold 判为异常，输出带置信度的 Anomaly，
            并保存模型评估指标（OOB 指标 / 折间置换重要性）供报告展示。

    特征重要性同样走无泄漏路径：在各折的未来测试段上置换重评估取均值，
    不再用全量模型给自己的训练样本打分。
    """

    name = "IRF-RandomForest"

    def __init__(self, n_estimators: int = 40, max_depth: int = 6,
                 min_samples_leaf: int = 5, prob_threshold: float = 0.55,
                 n_blocks: int = 4, ratio_min: float = 0.34,
                 min_train_pos: int = 6, min_total: int = 60,
                 seed: int = 2027):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.prob_threshold = prob_threshold
        self.n_blocks = n_blocks
        self.ratio_min = ratio_min          # 改进A：邻域越限比例下限
        self.min_train_pos = min_train_pos  # 正例不足时跳过（避免过拟合）
        self.min_total = min_total
        self.seed = seed
        # 运行后可读取的诊断信息
        self.last_metrics: Dict[str, dict] = {}     # station/metric -> OOB指标
        self.feature_names = FEATURE_NAMES

    # ------------------------------------------------------------------
    @staticmethod
    def _weak_labels(series: np.ndarray, metric: MetricType,
                     lo: float, hi: float) -> np.ndarray:
        """规则引擎弱标签：越限记 1，否则 0（离散量交由规则处理）"""
        y = ((series > hi) | (series < lo)).astype(int)
        y[np.isnan(series)] = 0
        return y

    def _denoise_labels(self, y: np.ndarray, win: int = 5) -> np.ndarray:
        """改进A：正例需其 ±win 邻域内越限比例达标，剔除孤立毛刺标签"""
        cleaned = y.copy()
        n = len(y)
        for i in np.where(y == 1)[0]:
            seg = y[max(0, i - win): min(n, i + win + 1)]
            if seg.mean() < self.ratio_min:
                cleaned[i] = 0        # 孤立尖峰视为噪声，不作为故障样本
        return cleaned

    # ------------------------------------------------------------------
    def detect(self, sid, ts, series, metric):
        if metric in RuleBasedDetector.DISCRETE:
            return []                       # 门磁/水浸由规则直接判定
        mask = ~np.isnan(series)
        if int(mask.sum()) < self.min_total:
            return []
        lo, hi = RuleBasedDetector.RULES.get(metric.key, (-np.inf, np.inf))
        y_raw = self._weak_labels(series, metric, lo, hi)
        y = self._denoise_labels(y_raw)
        if int(y[mask].sum()) < self.min_train_pos:
            return []                       # 该站此指标无明显故障证据

        X = build_features(ts, series)

        # ---- 改进C：前向时序块（walk-forward）+ 隔离带 ----
        # 泄漏点1（时间方向）：轮转 K 折会让靠前的测试块被"未来数据"训练，
        #   违背时序因果。修正为第 i 折仅用 blocks[0..i-1] 训练；首块无
        #   历史可训，仅作种子/弱标签来源，不参与概率评估。
        # 泄漏点2（特征跨界）：滚动基线/EWMA 特征回看 w=min(48, N//3) 个
        #   点，紧邻边界的测试样本其窗口会覆盖上一训练块末尾。修正为在
        #   每个测试块前沿剔除 gap=max(w,60) 个缓冲点不入训练集，形成
        #   隔离带，保证训练样本的窗口内不含任何测试期数据。
        valid_idx = np.where(mask)[0]
        blocks = np.array_split(valid_idx, self.n_blocks)
        feat_window = min(48, max(8, len(series) // 3))   # 与 build_features 一致
        gap = max(feat_window, 60)

        # ---- walk-forward 折：概率评估与统计共用同一批折模型 ----
        # 每折只允许用"测试块之前的历史"训练（且隔 gap 隔离带），
        # 产出的 out-of-fold 概率天然无自评分泄漏，直接作为告警依据；
        # 不再另训全量模型给训练样本自己打分（那会让见过样本的树
        # 给出系统性偏乐观的概率，K 折也沦为白算）。
        fold_models: List[Tuple[np.ndarray, "RandomForestClassifierLite"]] = []
        oof_proba = np.full(len(series), np.nan)          # out-of-fold 概率
        fold_metrics = []
        for b_i in range(1, len(blocks)):                 # b_i=0 为首块，跳过
            test_block = blocks[b_i]
            hist = np.concatenate(blocks[:b_i])           # 只用过去块训练
            if len(hist) == 0:
                continue
            # 隔离带：剔除距测试块起点 < gap 的历史点（其窗口伸入测试期）。
            # 按全局位置差计算，对缺失导致的非连续索引同样成立。
            cut = test_block[0] - gap
            train_idx = hist[hist < cut] if cut > hist[0] else hist
            n_pos, n_neg = int(y[train_idx].sum()), int((1 - y[train_idx]).sum())
            if n_pos < self.min_train_pos or n_neg < self.min_train_pos:
                continue                                  # 正负任一类不足则弃折
            clf = RandomForestClassifierLite(
                n_estimators=max(12, self.n_estimators // self.n_blocks),
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                seed=self.seed + b_i)
            clf.fit(X[train_idx], y[train_idx])
            oof_proba[test_block] = clf.predict_proba(X[test_block])[:, 1]
            fold_metrics.append(clf.oob_metrics())
            fold_models.append((train_idx, clf))

        if not fold_models:
            return []                                     # 无任何有效折，放弃该序列

        # ---- 首块概率补齐：部署态用"全部有效点"训练的模型 ----
        # 首块没有更早的历史可训，walk-forward 无法覆盖；用全量模型补
        # 分属部署口径（in-sample，可能偏乐观），如实标记并单独计数，
        # 不计入下方统计，避免污染泛化评估。
        first_block = blocks[0]
        full = RandomForestClassifierLite(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf, seed=self.seed)
        full.fit(X[valid_idx], y[valid_idx])
        final_proba = oof_proba.copy()
        final_proba[first_block] = full.predict_proba(X[first_block])[:, 1]
        n_insample = int(len(first_block))

        # ---- 特征重要性：基于各折"未见数据"的置换下降量平均 ----
        # 不能用 full 模型对自己训练集做置换（同属自评分泄漏）；改为
        # 每个折模型只在其测试段（从未参与该折训练）上重评估，取均值。
        imp = self._fold_permutation_importance(fold_models, X, y,
                                                n_repeats=3)
        # 重要性可能因特征冗余出现小幅负值，截断到 [0, +∞) 便于展示排序
        imp = np.maximum(imp, 0.0)
        agg = self._aggregate_metrics(fold_metrics)
        agg["n_folds"] = len(fold_metrics)     # walk-forward 有效折数（首块除外）
        agg["embargo_gap"] = gap               # 隔离带宽度，供报告如实披露口径
        # 首块由全量模型补分（部署态 in-sample 口径），单独计数披露，
        # 与无泄漏的 out-of-fold 段区分开，避免"全部概率都无泄漏"的误导。
        agg["n_insample_first_block"] = n_insample
        agg["feature_importance"] = {
            name: round(float(v), 4) for name, v in
            sorted(zip(self.feature_names, imp), key=lambda kv: -kv[1])}
        self.last_metrics[f"{sid}/{metric.key}"] = agg

        # ---- 输出异常（连续命中压缩为事件区间，抑制刷屏）----
        out: List[Anomaly] = []
        run_start, prev_hit = None, False
        for t in valid_idx:
            hit = final_proba[t] >= self.prob_threshold
            if hit and not prev_hit:
                run_start = t
            if (not hit or t == valid_idx[-1]) and prev_hit:
                end = t if not hit else t
                seg_p = final_proba[run_start:end + 1]
                peak = int(run_start + np.argmax(seg_p))
                pmax = float(seg_p.max())
                level = (AlertLevel.CRITICAL if pmax > 0.85
                         else AlertLevel.WARNING)
                span_txt = (f"，持续 {ts[run_start]:%H:%M}~{ts[end]:%H:%M}"
                            if end > run_start else "")
                top_feat = self.feature_names[int(np.argmax(imp))]
                out.append(self._make(
                    sid, metric, ts[run_start], series[peak], level,
                    min(1.0, pmax),
                    f"{metric.cn_name}经改进随机森林判定异常"
                    f"（P={pmax:.2f}，OOB-F1≈{agg.get('f1', 0):.2f}，"
                    f"关键特征:{top_feat}{span_txt}）"))
            prev_hit = hit
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _fold_permutation_importance(
            fold_models: List[Tuple[np.ndarray, "RandomForestClassifierLite"]],
            X: np.ndarray, y: np.ndarray, n_repeats: int = 3) -> np.ndarray:
        """
        无泄漏的置换特征重要性：对每个 walk-forward 折模型，仅在其测试段
        （从未参与该折训练的样本）上打乱某列并重新全森林投票，取正确率
        下降量；各折平均。若改用全量模型对其自身训练集做置换，样本被
        "见过它的树"打分，基线与扰动后准确率同步虚高，重要性失真。
        """
        n_feat = X.shape[1]
        accs = np.zeros((0, n_feat))
        for train_idx, clf in fold_models:
            test_idx = np.setdiff1d(np.arange(len(y)), train_idx)
            test_idx = test_idx[~np.isnan(y[test_idx])]
            if len(test_idx) < 8:
                continue
            rng = np.random.default_rng(clf.seed + 7919)

            def _acc(Xm: np.ndarray) -> float:
                pred = np.argmax(clf.predict_proba(Xm), axis=1)
                return float((pred == y[test_idx]).mean())

            base = _acc(X[test_idx])
            drops = np.zeros(n_feat)
            for f in range(n_feat):
                vals = []
                for _ in range(n_repeats):
                    Xp = X[test_idx].copy()
                    Xp[:, f] = rng.permutation(Xp[:, f])
                    vals.append(base - _acc(Xp))
                drops[f] = float(np.mean(vals))
            accs = np.vstack([accs, drops])
        if accs.shape[0] == 0:
            return np.zeros(n_feat)
        return accs.mean(axis=0)

    # ------------------------------------------------------------------
    @staticmethod
    def _aggregate_metrics(folds: List[dict]) -> dict:
        folds = [f for f in folds if f]
        if not folds:
            return {}
        keys = ("oob_accuracy", "precision", "recall", "f1")
        agg = {k: round(float(np.mean([f[k] for f in folds])), 4)
               for k in keys}
        agg["n_oob"] = int(sum(f["n_oob"] for f in folds))
        agg["n_folds"] = len(folds)
        return agg
