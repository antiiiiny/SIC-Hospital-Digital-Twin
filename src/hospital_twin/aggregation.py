from __future__ import annotations

from datetime import datetime

import pandas as pd

from .config import DEFAULT_HOSPITALS


def _capacity_lookup() -> dict[tuple[str, str], int]:
    capacity: dict[tuple[str, str], int] = {}
    for hospital in DEFAULT_HOSPITALS:
        capacity[(hospital.hospital_id, "ICU")] = hospital.icu_beds
        capacity[(hospital.hospital_id, "general")] = hospital.general_beds
        capacity[(hospital.hospital_id, "pediatric")] = hospital.pediatric_beds
    return capacity


def occupancy_snapshot(episodes: pd.DataFrame, at_time: datetime) -> pd.DataFrame:
    active = episodes[(episodes["admission_time"] <= at_time) & (episodes["discharge_time"] > at_time)]
    snapshot = active.groupby(["hospital_id", "bed_unit"]).size().rename("occupied").reset_index()
    capacities = _capacity_lookup()
    all_rows = []
    for hospital in DEFAULT_HOSPITALS:
        for unit in ("ICU", "general", "pediatric"):
            match = snapshot[(snapshot["hospital_id"] == hospital.hospital_id) & (snapshot["bed_unit"] == unit)]
            occupied_raw = int(match.iloc[0]["occupied"]) if not match.empty else 0
            capacity = capacities[(hospital.hospital_id, unit)]
            occupied = min(occupied_raw, capacity)
            overflow = max(0, occupied_raw - capacity)
            all_rows.append(
                {
                    "hospital_id": hospital.hospital_id,
                    "bed_unit": unit,
                    "occupied": occupied,
                    "occupied_raw": occupied_raw,
                    "overflow": overflow,
                    "capacity": capacity,
                    "occupancy_pct": occupied / capacity if capacity else 0.0,
                }
            )
    return pd.DataFrame(all_rows)


def daily_occupancy(episodes: pd.DataFrame) -> pd.DataFrame:
    start_day = episodes["admission_time"].min().floor("D")
    end_day = episodes["discharge_time"].max().ceil("D")
    days = pd.date_range(start_day, end_day, freq="D", inclusive="left")
    rows = []
    for day in days:
        snap = occupancy_snapshot(episodes, day.to_pydatetime())
        if snap.empty:
            continue
        snap = snap.copy()
        snap["date"] = day.date()
        rows.append(snap)
    if not rows:
        return pd.DataFrame(columns=["date", "hospital_id", "bed_unit", "occupied", "capacity", "occupancy_pct"])
    return pd.concat(rows, ignore_index=True)


def waiting_over_threshold(episodes: pd.DataFrame, at_time: datetime, threshold_hours: float = 4.0) -> pd.DataFrame:
    waiting = episodes[(episodes["ed_arrival_time"] <= at_time) & (episodes["admission_time"] > at_time)].copy()
    if waiting.empty:
        return waiting
    waiting["wait_hours"] = (pd.Timestamp(at_time) - waiting["ed_arrival_time"]).dt.total_seconds() / 3600.0
    return waiting[waiting["wait_hours"] > threshold_hours]


def discharge_forecast(episodes: pd.DataFrame, at_time: datetime, horizon_hours: float = 2.0) -> pd.DataFrame:
    horizon_end = pd.Timestamp(at_time) + pd.Timedelta(hours=horizon_hours)
    forecast = episodes[(episodes["discharge_time"] > at_time) & (episodes["discharge_time"] <= horizon_end)]
    return forecast[["patient_id", "hospital_id", "bed_unit", "discharge_time", "acuity"]].copy()
