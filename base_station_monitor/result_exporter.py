# -*- coding: utf-8 -*-
"""
result_exporter.py —— 结果展示与导出模块

抽象基类 BaseExporter 定义统一导出接口 export(report, ...)，
具体子类分别输出：
    * ConsoleExporter   控制台表格（清晰、对齐的文本展示）
    * CsvExporter       异常明细 CSV（供 Excel 二次处理）
    * JsonExporter      JSON 结构化结果（供系统间交换）
    * HtmlExporter      HTML 分析报告（可直接浏览器打开，含样式）
    * ChartExporter     matplotlib 可视化图（时序曲线 + 异常标注 + 统计图）

低耦合：所有导出器只依赖 AnalysisReport / DataAnalyzer 的公开接口。
"""

from __future__ import annotations

import csv
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

import numpy as np

from .data_analyzer import DataAnalyzer
from .models import AlertLevel, AnalysisReport, MetricType

LEVEL_COLOR = {"CRITICAL": "#d9534f", "WARNING": "#f0ad4e",
               "INFO": "#5bc0de"}


# ----------------------------------------------------------------------
class BaseExporter(ABC):
    """导出器抽象基类"""

    def __init__(self, output_dir: str | Path = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def export(self, report: AnalysisReport,
               analyzer: Optional[DataAnalyzer] = None) -> Optional[Path]:
        ...


# ----------------------------------------------------------------------
class ConsoleExporter(BaseExporter):
    """控制台格式化输出：摘要 + 基站健康表 + Top 异常明细"""

    def export(self, report, analyzer=None):
        print("\n" + report.summary_text())

        if analyzer is not None:
            print("\n【基站健康度排名】(分数越低风险越高)")
            header = (f"{'基站':<8}{'健康分':>6}{'异常数':>7}"
                      f"{'严重':>5}  主要风险指标")
            print("-" * 62)
            print(header)
            for sid, score, n, crit, risk in \
                    analyzer.station_health_table(report):
                bar = "█" * max(1, score // 10)
                print(f"{sid:<10}{score:>5} {n:>6} {crit:>5}  "
                      f"{risk}  [{bar}]")
            print("-" * 62)

        print("\n【严重/高置信异常 Top15 明细】")
        top = sorted(report.anomalies,
                     key=lambda a: (a.level.weight, a.confidence),
                     reverse=True)[:15]
        for i, a in enumerate(top, 1):
            print(f"{i:>2}. [{a.level.tag:<8}] {a.station_id} "
                  f"{a.metric.cn_name:<6} {a.timestamp:%m-%d %H:%M} "
                  f"值={a.value:>8.2f} 置信={a.confidence:.2f} "
                  f"算法={a.algorithm}")
            print(f"      原因: {a.reason}")
        return None


# ----------------------------------------------------------------------
class CsvExporter(BaseExporter):
    """导出异常明细 CSV（utf-8-sig 便于 Excel 直接打开中文）"""

    filename = "anomaly_details.csv"

    def export(self, report, analyzer=None):
        path = self.output_dir / self.filename
        rows = [a.to_dict() for a in report.anomalies]
        if not rows:
            rows = [{"note": "未检出异常"}]
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[Exporter] 异常明细 CSV -> {path}")
        return path


# ----------------------------------------------------------------------
class JsonExporter(BaseExporter):
    """导出结构化 JSON（含摘要统计，便于其他系统消费）"""

    filename = "analysis_result.json"

    def export(self, report, analyzer=None):
        payload = {
            "meta": {
                "title": "通信基站动环数据异常分析结果",
                "generated_at": report.created_at.strftime(
                    "%Y-%m-%d %H:%M:%S"),
                "station_count": len(report.stations),
                "anomaly_total": report.total,
                "level_summary": report.level_summary(),
                "top_stations": report.top_stations(5),
            },
            "station_health": [],
            "anomalies": [a.to_dict() for a in report.anomalies],
        }
        if analyzer is not None:
            for sid, score, n, crit, risk in \
                    analyzer.station_health_table(report):
                payload["station_health"].append({
                    "station_id": sid, "health_score": score,
                    "anomaly_count": n, "critical_count": crit,
                    "main_risks": risk})
        path = self.output_dir / self.filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[Exporter] 结构化 JSON -> {path}")
        return path


# ----------------------------------------------------------------------
class HtmlExporter(BaseExporter):
    """导出带样式的 HTML 分析报告"""

    filename = "analysis_report.html"

    def export(self, report, analyzer=None):
        lv_counts = report.level_summary()
        health_rows = ""
        if analyzer is not None:
            for sid, score, n, crit, risk in \
                    analyzer.station_health_table(report):
                color = ("#d9534f" if score < 50 else
                         "#f0ad4e" if score < 80 else "#5cb85c")
                health_rows += (
                    f"<tr><td>{sid}</td>"
                    f"<td><div class='bar'><span style='width:{score}%;"
                    f"background:{color}'>{score}</span></div></td>"
                    f"<td>{n}</td><td>{crit}</td><td>{risk}</td></tr>")

        anomaly_rows = ""
        for a in sorted(report.anomalies,
                        key=lambda x: (x.level.weight, x.confidence),
                        reverse=True):
            tag = a.level.tag
            anomaly_rows += (
                f"<tr><td><span class='lv' style='background:"
                f"{LEVEL_COLOR[tag]}'>{tag}</span></td>"
                f"<td>{a.station_id}</td><td>{a.metric.cn_name}"
                f"({a.metric.unit})</td><td>{a.timestamp:%Y-%m-%d %H:%M}</td>"
                f"<td>{a.value:.2f}</td><td>{a.algorithm}</td>"
                f"<td>{a.confidence:.2f}</td><td class='rs'>{a.reason}</td>"
                f"</tr>")

        html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>基站动环异常分析报告</title>
<style>
 body{{font-family:"Microsoft YaHei",Arial,sans-serif;margin:24px;
      background:#f6f8fa;color:#24292f}}
 h1{{font-size:22px;border-bottom:3px solid #1f6feb;padding-bottom:8px}}
 h2{{font-size:17px;margin-top:28px;color:#1f6feb}}
 table{{border-collapse:collapse;width:100%;background:#fff;
       box-shadow:0 1px 3px rgba(0,0,0,.12);font-size:13px}}
 th,td{{border:1px solid #d0d7de;padding:6px 9px;text-align:left}}
 th{{background:#1f6feb;color:#fff}}
 tr:nth-child(even){{background:#f2f6fb}}
 .cards{{display:flex;gap:14px;margin:16px 0}}
 .card{{flex:1;background:#fff;border-radius:8px;padding:14px;
       box-shadow:0 1px 3px rgba(0,0,0,.12);text-align:center}}
 .card b{{font-size:26px;display:block;margin-top:4px}}
 .lv{{color:#fff;border-radius:4px;padding:2px 7px;font-size:12px}}
 .bar{{background:#eee;border-radius:4px;width:140px}}
 .bar span{{display:block;border-radius:4px;color:#fff;font-size:12px;
           padding:1px 4px;text-align:right}}
 .rs{{max-width:420px}}
 footer{{margin-top:24px;color:#888;font-size:12px}}
</style></head><body>
<h1>通信基站动环数据异常分析系统 · 运行报告</h1>
<p>生成时间：{report.created_at:%Y-%m-%d %H:%M:%S} ｜ 涉及基站：
{len(report.stations)} 个</p>
<div class="cards">
 <div class="card">异常总数<b>{report.total}</b></div>
 <div class="card" style="color:#d9534f">严重 CRITICAL<b>{lv_counts['CRITICAL']}</b></div>
 <div class="card" style="color:#f0ad4e">警告 WARNING<b>{lv_counts['WARNING']}</b></div>
 <div class="card" style="color:#5bc0de">提示 INFO<b>{lv_counts['INFO']}</b></div>
</div>
<h2>一、基站健康度排名</h2>
<table><tr><th>基站</th><th>健康分(0-100)</th><th>异常数</th>
<th>严重异常</th><th>主要风险指标</th></tr>{health_rows}</table>
<h2>二、异常明细（按级别与置信度排序）</h2>
<table><tr><th>级别</th><th>基站</th><th>指标</th><th>发生时间</th>
<th>观测值</th><th>检出算法</th><th>置信度</th><th>异常原因描述</th>
</tr>{anomaly_rows}</table>
<footer>课程设计作品 · 面向对象架构 · 多算法融合检测（Rule/ZScore/IQR/EWMA/CUSUM）</footer>
</body></html>"""
        path = self.output_dir / self.filename
        path.write_text(html, encoding="utf-8")
        print(f"[Exporter] HTML 报告 -> {path}")
        return path


# ----------------------------------------------------------------------
class ChartExporter(BaseExporter):
    """
    matplotlib 可视化：
      图1: 重点基站多指标时序曲线，异常点以红/橙标记叠加
      图2: 各基站异常数量堆叠柱状图 + 各级别占比饼图
    """

    def __init__(self, output_dir="output", dpi: int = 130):
        super().__init__(output_dir)
        self.dpi = dpi

    @staticmethod
    def _setup_cn_font():
        import matplotlib
        from matplotlib import font_manager
        matplotlib.rcParams["axes.unicode_minus"] = False
        candidates = ["Noto Sans CJK SC", "WenQuanYi Zen Hei",
                      "SimHei", "Microsoft YaHei", "PingFang SC",
                      "AR PL UMing CN", "Droid Sans Fallback"]
        installed = {f.name for f in font_manager.fontManager.ttflist}
        for name in candidates:
            if name in installed:
                matplotlib.rcParams["font.sans-serif"] = [name]
                return name
        return None

    def export(self, report, analyzer=None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        font_used = self._setup_cn_font()
        if font_used is None:
            print("[Exporter][Warn] 未找到中文字体，图表中文可能显示为方块")

        paths: List[Path] = []

        # ---------------- 图1：重点站时序 + 异常标注 ----------------
        risky = sorted(report.stations,
                       key=lambda s: -len(report.by_station(s)))[:4]
        fig, axes = plt.subplots(len(risky), 1, figsize=(11, 3.1 * len(risky)),
                                 sharex=False)
        if len(risky) == 1:
            axes = [axes]
        for ax, sid in zip(axes, risky):
            prof = analyzer.profiles.get(sid) if analyzer else None
            anomalies = report.by_station(sid)
            plotted_any = False
            if prof is not None:
                # 选取该站出现异常最多的前2个连续量指标绘制
                metric_cnt = {}
                for a in anomalies:
                    metric_cnt[a.metric.key] = metric_cnt.get(a.metric.key, 0) + 1
                for key in sorted(metric_cnt, key=metric_cnt.get,
                                  reverse=True)[:2]:
                    m = MetricType.from_key(key)
                    arr = prof.arrays.get(key)
                    if arr is None or m in (MetricType.DOOR_CONTACT,
                                            MetricType.WATER_LEAK):
                        continue
                    ax.plot(prof.timestamps, arr, lw=1.2,
                            label=m.cn_name + f"({m.unit})")
                    pts = [a for a in anomalies if a.metric.key == key]
                    if pts:
                        ax.scatter([a.timestamp for a in pts],
                                   [a.value for a in pts],
                                   s=26, zorder=5,
                                   c=[LEVEL_COLOR[a.level.tag] for a in pts],
                                   edgecolors="k", linewidths=.4)
                    plotted_any = True
            if not plotted_any:   # 离散告警站（门磁/水浸）画阶梯线
                for m in (MetricType.DOOR_CONTACT, MetricType.WATER_LEAK):
                    arr = prof.arrays.get(m.key) if prof else None
                    if arr is not None and np.nanmax(arr) > 0.5:
                        ax.step(prof.timestamps, arr, where="post",
                                label=m.cn_name, lw=1.4)
            crit_n = sum(1 for a in anomalies if a.level == AlertLevel.CRITICAL)
            ax.set_title(f"{sid}  异常{len(anomalies)}条 / 严重{crit_n}条",
                         fontsize=11)
            ax.legend(fontsize=8, loc="upper left")
            ax.grid(alpha=.3)
            ax.xaxis.set_major_formatter(
                mdates.DateFormatter("%m-%d %H:%M"))
        fig.suptitle("图1  重点基站动环指标时序与异常点标注", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        p1 = self.output_dir / "chart_timeseries.png"
        fig.savefig(p1, dpi=self.dpi)
        plt.close(fig)
        paths.append(p1)

        # ---------------- 图2：统计图 ----------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        stations = report.stations
        cnt = {lv: [] for lv in AlertLevel}
        for sid in stations:
            for lv in AlertLevel:
                cnt[lv].append(sum(1 for a in report.by_station(sid)
                                   if a.level == lv))
        x = np.arange(len(stations))
        bottom = np.zeros(len(stations))
        for lv in (AlertLevel.INFO, AlertLevel.WARNING, AlertLevel.CRITICAL):
            vals = np.array(cnt[lv])
            ax1.bar(x, vals, bottom=bottom, label=lv.cn_name,
                    color=LEVEL_COLOR[lv.tag])
            bottom += vals
        ax1.set_xticks(x, stations, rotation=30, fontsize=9)
        ax1.set_ylabel("异常条数")
        ax1.set_title("各基站异常数量分布（按级别堆叠）", fontsize=11)
        ax1.legend(fontsize=9)
        ax1.grid(axis="y", alpha=.3)

        lv_sum = report.level_summary()
        sizes = [lv_sum[lv.name] for lv in AlertLevel]
        labels = [f"{lv.cn_name} {lv_sum[lv.name]}" for lv in AlertLevel]
        colors = [LEVEL_COLOR[lv.tag] for lv in AlertLevel]
        if sum(sizes) > 0:
            ax2.pie(sizes, labels=labels, colors=colors, autopct="%1.0f%%",
                    startangle=90, textprops={"fontsize": 10})
        ax2.set_title("告警级别占比", fontsize=11)
        fig.suptitle("图2  异常统计汇总", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        p2 = self.output_dir / "chart_statistics.png"
        fig.savefig(p2, dpi=self.dpi)
        plt.close(fig)
        paths.append(p2)

        for p in paths:
            print(f"[Exporter] 可视化图表 -> {p}")
        return paths
