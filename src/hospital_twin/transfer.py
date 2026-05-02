from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .aggregation import occupancy_snapshot


@dataclass
class TransferSimulationResult:
    with_protocol: dict
    without_protocol: dict


def should_divert(
    icu_occupancy_pct: float,
    surge_probability: float,
    surge_prediction: int | None = None,
    occupancy_threshold: float = 0.85,
    surge_threshold: float = 0.8,
) -> bool:
    if surge_prediction is None:
        return icu_occupancy_pct > occupancy_threshold and surge_probability >= surge_threshold
    return icu_occupancy_pct > occupancy_threshold and int(surge_prediction) == 1


def simulate_transfer_protocol(
    episodes: pd.DataFrame,
    surge_predictions: pd.DataFrame,
    horizon_days: int = 30,
) -> TransferSimulationResult:
    start = episodes["admission_time"].min().floor("D")
    end = start + pd.Timedelta(days=horizon_days)
    with_protocol_waits = []
    without_protocol_waits = []
    with_diversions = 0
    without_diversions = 0
    with_mortality_proxy = 0
    without_mortality_proxy = 0

    for day in pd.date_range(start, end, freq="D", inclusive="left"):
        day_episodes = episodes[(episodes["admission_time"] >= day) & (episodes["admission_time"] < day + pd.Timedelta(days=1))]
        day_predictions = surge_predictions[surge_predictions["sample_time"].dt.floor("D") == day]
        for hospital_id, hospital_day in day_episodes.groupby("hospital_id"):
            hospital_pred = day_predictions[day_predictions["hospital_id"] == hospital_id]
            surge_probability = float(hospital_pred["surge_probability"].max()) if not hospital_pred.empty else 0.0
            surge_prediction = int(hospital_pred["surge_prediction"].max()) if "surge_prediction" in hospital_pred.columns and not hospital_pred.empty else None
            snapshot = occupancy_snapshot(episodes, day.to_pydatetime())
            icu_row = snapshot[(snapshot["hospital_id"] == hospital_id) & (snapshot["bed_unit"] == "ICU")]
            icu_occupancy_pct = float(icu_row.iloc[0]["occupancy_pct"]) if not icu_row.empty else 0.0
            for _, episode in hospital_day.iterrows():
                wait_hours = (episode["admission_time"] - episode["ed_arrival_time"]).total_seconds() / 3600.0
                without_protocol_waits.append(wait_hours)
                if wait_hours > 12:
                    without_mortality_proxy += 1
                if should_divert(icu_occupancy_pct, surge_probability, surge_prediction=surge_prediction) and episode["bed_unit"] == "ICU":
                    with_diversions += 1
                    continue
                with_protocol_waits.append(wait_hours)
                if wait_hours > 12:
                    with_mortality_proxy += 1
            if should_divert(icu_occupancy_pct, surge_probability, surge_prediction=surge_prediction):
                with_diversions += 1

    return TransferSimulationResult(
        with_protocol={
            "diversions": int(with_diversions),
            "median_wait_hours": float(pd.Series(with_protocol_waits).median() if with_protocol_waits else 0.0),
            "mortality_proxy": int(with_mortality_proxy),
            "avg_wait_hours": float(pd.Series(with_protocol_waits).mean() if with_protocol_waits else 0.0),
        },
        without_protocol={
            "diversions": int(without_diversions),
            "median_wait_hours": float(pd.Series(without_protocol_waits).median() if without_protocol_waits else 0.0),
            "mortality_proxy": int(without_mortality_proxy),
            "avg_wait_hours": float(pd.Series(without_protocol_waits).mean() if without_protocol_waits else 0.0),
        },
    )
