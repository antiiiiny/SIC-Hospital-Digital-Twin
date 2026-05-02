from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable
import math
import random

import numpy as np
import pandas as pd

from .config import DEFAULT_HOSPITALS, HospitalConfig


CHIEF_COMPLAINTS = (
    "chest pain",
    "shortness of breath",
    "abdominal pain",
    "fever",
    "fall",
    "stroke symptoms",
    "seizure",
    "fracture",
    "asthma exacerbation",
    "infection",
)


def _daily_rate(day: pd.Timestamp, setting: str) -> float:
    weekday_boost = 1.15 if day.dayofweek < 5 else 0.92
    winter_boost = 1.2 if day.month in {12, 1, 2} else 1.0
    flu_boost = 1.0 + (0.25 if setting == "urban" else 0.15 if setting == "suburban" else 0.1)
    base = 18 if setting == "urban" else 12 if setting == "suburban" else 8
    return base * weekday_boost * winter_boost * flu_boost


def simulate_flu_incidence(start: pd.Timestamp, periods: int) -> pd.Series:
    index = pd.date_range(start=start, periods=periods, freq="D")
    waves = np.sin(np.linspace(0, 3.5 * math.pi, periods))
    noise = np.random.default_rng(42).normal(0, 0.08, size=periods)
    values = np.clip(0.35 + 0.22 * waves + noise, 0.0, 1.0)
    return pd.Series(values, index=index, name="flu_incidence")


@dataclass
class Episode:
    patient_id: str
    hospital_id: str
    chief_complaint: str
    ed_arrival_time: datetime
    admission_time: datetime
    discharge_time: datetime
    bed_unit: str
    acuity: str

    def to_dict(self) -> dict:
        return {
            "patient_id": self.patient_id,
            "hospital_id": self.hospital_id,
            "chief_complaint": self.chief_complaint,
            "ed_arrival_time": self.ed_arrival_time,
            "admission_time": self.admission_time,
            "discharge_time": self.discharge_time,
            "bed_unit": self.bed_unit,
            "acuity": self.acuity,
        }


def _choose_unit(rng: random.Random, age: int) -> tuple[str, str]:
    roll = rng.random()
    if roll < 0.22:
        return "ICU", "critical"
    if age < 18:
        return "pediatric", "stable"
    return "general", "stable"


def generate_episodes(
    start: datetime,
    months: int = 6,
    hospitals: Iterable[HospitalConfig] = DEFAULT_HOSPITALS,
    seed: int = 7,
) -> pd.DataFrame:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    end = start + timedelta(days=30 * months)
    days = pd.date_range(start=start.date(), end=end.date(), freq="D", inclusive="left")
    flu = simulate_flu_incidence(pd.Timestamp(start.date()), len(days))
    records: list[Episode] = []
    patient_counter = 1
    surge_windows = {
        hospital.hospital_id: set(np_rng.choice(len(days), size=max(3, len(days) // 18), replace=False).tolist())
        for hospital in hospitals
    }

    for hospital in hospitals:
        for day_index, day in enumerate(days):
            base_rate = _daily_rate(day, hospital.setting)
            flu_value = float(flu.iloc[day_index])
            seasonal_multiplier = 1.0 + 0.45 * flu_value
            surge_multiplier = 1.0
            if day_index in surge_windows[hospital.hospital_id]:
                surge_multiplier += 0.9
            if flu_value > 0.7:
                surge_multiplier += 0.45
            arrivals = np_rng.poisson(base_rate * seasonal_multiplier)
            arrivals = max(arrivals, int(base_rate * surge_multiplier * 0.7))
            for _ in range(arrivals):
                age = int(np.clip(np_rng.normal(52 if hospital.setting != "rural" else 57, 23), 0, 95))
                unit, acuity = _choose_unit(rng, age)
                if surge_multiplier > 1.2 and rng.random() < 0.55:
                    unit, acuity = "ICU", "critical"
                complaint = rng.choice(CHIEF_COMPLAINTS)
                arrival_offset_hours = float(np.clip(np_rng.normal(13, 5.5), 0, 23.5))
                ed_arrival = pd.Timestamp(day) + pd.Timedelta(hours=arrival_offset_hours)
                wait_hours = max(0.15, np_rng.gamma(shape=1.7, scale=1.1))
                if unit == "ICU":
                    wait_hours += np_rng.uniform(0.75, 2.5 if surge_multiplier > 1.2 else 1.2)
                admit = ed_arrival + pd.Timedelta(hours=wait_hours)
                if unit == "ICU":
                    los_hours = float(np.clip(np_rng.lognormal(mean=2.5 if surge_multiplier > 1.2 else 2.3, sigma=0.62), 12, 300))
                elif unit == "pediatric":
                    los_hours = float(np.clip(np_rng.lognormal(mean=1.8, sigma=0.4), 6, 96))
                else:
                    los_hours = float(np.clip(np_rng.lognormal(mean=2.0, sigma=0.5), 8, 168))
                discharge = admit + pd.Timedelta(hours=los_hours)
                records.append(
                    Episode(
                        patient_id=f"P{patient_counter:07d}",
                        hospital_id=hospital.hospital_id,
                        chief_complaint=complaint,
                        ed_arrival_time=ed_arrival.to_pydatetime(),
                        admission_time=admit.to_pydatetime(),
                        discharge_time=discharge.to_pydatetime(),
                        bed_unit=unit,
                        acuity=acuity,
                    )
                )
                patient_counter += 1

    frame = pd.DataFrame([episode.to_dict() for episode in records])
    for column in ("ed_arrival_time", "admission_time", "discharge_time"):
        frame[column] = pd.to_datetime(frame[column], utc=False)
    return frame.sort_values(["hospital_id", "admission_time", "patient_id"]).reset_index(drop=True)
