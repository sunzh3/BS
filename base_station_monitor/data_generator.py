# -*- coding: utf-8 -*-
"""
data_generator.py —— 模拟数据源生成器

课程设计场景中往往没有真实的动环监控数据库，本模块以面向对象方式
封装一个"仿真数据工厂"，生成带有典型故障模式的 CSV / TXT 数据文件，
供 DataReader 读取，从而完整演示系统链路。

注入的故障模式（对应后续算法可检出）：
    1. 温度持续越限（空调失效场景）        -> 规则引擎 + EWMA 检出
    2. 蓄电池温度缓升 + 电压阶跃下降（电池老化/市电中断放电）-> CUSUM 检出
    3. 门禁突变为 1（非法闯入）             -> 离散规则检出
    4. 水浸告警置位                          -> 离散规则检出
    5. 湿度孤立尖峰（传感器抖动）            -> IQR/z-score 检出
"""

from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import List

import numpy as np

from .models import MetricType

# 各指标正常运行区间与噪声水平: (均值, 标准差, 下限, 上限)
NORMAL_PROFILE = {
    MetricType.TEMPERATURE:   (25.0, 0.8, 5.0, 35.0),
    MetricType.HUMIDITY:      (50.0, 4.0, 20.0, 80.0),
    MetricType.AC_VOLTAGE:    (220.0, 2.5, 187.0, 242.0),
    MetricType.DC_VOLTAGE:    (53.5, 0.15, 46.0, 57.5),
    MetricType.LOAD_CURRENT:  (30.0, 1.2, 5.0, 60.0),
    MetricType.BATTERY_TEMP:  (27.0, 0.9, 5.0, 45.0),
}
DISCRETE_METRICS = (MetricType.DOOR_CONTACT, MetricType.WATER_LEAK)


class SimulationDataSource:
    """基站动环数据仿真工厂：负责按故障剧本批量生成记录并落盘"""

    def __init__(self,
                 station_ids: List[str],
                 start: datetime,
                 periods: int,
                 interval_minutes: int = 15,
                 seed: int = 2027):
        self.station_ids = station_ids
        self.start = start
        self.periods = periods
        self.interval = timedelta(minutes=interval_minutes)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    def _normal_series(self, metric: MetricType, n: int) -> np.ndarray:
        mu, sigma, lo, hi = NORMAL_PROFILE[metric]
        arr = self.np_rng.normal(mu, sigma, n)
        return np.clip(arr, lo, hi)

    def _gen_station(self, sid: str, fault_plan: dict) -> List[dict]:
        """为单个基站生成 time-series 记录，fault_plan 指定注入的故障"""
        n = self.periods
        series = {m.key: self._normal_series(m, n)
                  for m in NORMAL_PROFILE}
        door = np.zeros(n)
        water = np.zeros(n)

        # ---- 故障1: 温度越限漂移（空调停机，从 s0 起线性上升）----
        if "temp_drift" in fault_plan:
            s0 = fault_plan["temp_drift"]
            ramp = np.linspace(0, 14, n - s0)          # 最高升至约 39℃
            series[MetricType.TEMPERATURE.key][s0:] += ramp
            series[MetricType.HUMIDITY.key][s0:] += np.linspace(0, 26, n - s0)

        # ---- 故障2: 电池温升 + 直流电压阶跃（市电中断转电池供电）----
        if "power_outage" in fault_plan:
            s0 = fault_plan["power_outage"]
            series[MetricType.BATTERY_TEMP.key][s0:] += \
                np.linspace(0, 10, n - s0)
            ramp_len = min(n - s0, 30)
            decay = np.zeros(n - s0)
            decay[:ramp_len] = np.linspace(0, 7.5, ramp_len)
            series[MetricType.DC_VOLTAGE.key][s0:] -= decay  # 53.5 -> 46V 以下
            series[MetricType.AC_VOLTAGE.key][s0:] = \
                self.np_rng.normal(0, 1.0, n - s0)     # 交流失电
            series[MetricType.LOAD_CURRENT.key][s0:] *= 0.85

        # ---- 故障3: 门禁异常开启 ----
        if "door_alarm" in fault_plan:
            s0 = fault_plan["door_alarm"]
            door[s0:s0 + 4] = 1.0

        # ---- 故障4: 水浸告警 ----
        if "water_leak" in fault_plan:
            s0 = fault_plan["water_leak"]
            water[s0:] = 1.0

        # ---- 故障5: 湿度孤立尖峰（传感器抖动）----
        spikes = fault_plan.get("humidity_spikes", [])
        for p in spikes:
            series[MetricType.HUMIDITY.key][p] += 45

        rows = []
        for i in range(n):
            ts = self.start + i * self.interval
            row = {"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                   "station_id": sid}
            for m in NORMAL_PROFILE:
                row[m.key] = round(float(series[m.key][i]), 2)
            row[MetricType.DOOR_CONTACT.key] = int(door[i])
            row[MetricType.WATER_LEAK.key] = int(water[i])
            rows.append(row)
        return rows

    # ------------------------------------------------------------------
    def generate(self) -> List[dict]:
        """按预设剧本为所有基站生成数据"""
        # 每个基站的故障剧本（部分基站保持健康，作为对照组）
        plans = [
            {},                                             # BS-001 正常
            {"temp_drift": 60},                             # BS-002 空调失效
            {"power_outage": 80},                           # BS-003 市电中断
            {"door_alarm": 40},                             # BS-004 非法闯入
            {"water_leak": 70},                             # BS-005 机房进水
            {"humidity_spikes": [25, 90, 130]},             # BS-006 传感器抖动
            {},                                             # BS-007 正常
            {"temp_drift": 100, "power_outage": 110},       # BS-008 复合故障
        ]
        all_rows: List[dict] = []
        for sid, plan in zip(self.station_ids, plans):
            all_rows.extend(self._gen_station(sid, plan))
        return all_rows

    # ------------------------------------------------------------------
    def export_csv(self, path: Path) -> Path:
        """导出为 UTF-8 CSV 文件"""
        rows = self.generate()
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["timestamp", "station_id"] + \
                     [m.key for m in MetricType]
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def export_txt(self, path: Path) -> Path:
        """导出为竖线分隔 TXT 文件（演示多格式输入能力）"""
        rows = self.generate()
        keys = list(rows[0].keys())
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("# 基站动环遥测数据(TXT) | 分隔符=| 首行为表头\n")
            f.write("|".join(keys) + "\n")
            for r in rows:
                f.write("|".join(str(r[k]) for k in keys) + "\n")
        return path


def build_default_dataset(data_dir: str = "data") -> dict:
    """一键生成课程演示所需的两个数据文件，返回路径字典"""
    base = Path(data_dir)
    stations = [f"BS-{i:03d}" for i in range(1, 9)]
    src = SimulationDataSource(stations,
                               start=datetime(2026, 12, 25, 0, 0),
                               periods=160)   # 160*15min = 40 小时
    return {
        "csv": src.export_csv(base / "motion_env_data.csv"),
        "txt": src.export_txt(base / "motion_env_data.txt"),
    }


if __name__ == "__main__":
    paths = build_default_dataset()
    for k, v in paths.items():
        print(f"[{k}] -> {v}")
