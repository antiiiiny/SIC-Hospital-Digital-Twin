from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .aggregation import daily_occupancy, discharge_forecast, occupancy_snapshot, waiting_over_threshold
from .config import DEFAULT_HOSPITALS
from .iot import IoTRuntime, detect_zone_breach, simulate_iot_stream
from .surge_model import build_surge_frame, score_surge_frame, train_surge_model
from .synthetic import generate_episodes
from .transfer import simulate_transfer_protocol


app = FastAPI(title="Hospital Digital Twin", version="0.1.0")
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

STATE: dict[str, object] = {}


def _resolve_replay_time(episodes: pd.DataFrame, at_time: str | None) -> pd.Timestamp:
    if at_time:
        resolved = pd.Timestamp(at_time)
    else:
        resolved = pd.Timestamp(episodes["admission_time"].min())
    if resolved.tzinfo is not None:
        resolved = resolved.tz_convert(None)
    return resolved


def _to_iso_millis_z(value: pd.Timestamp | datetime) -> str:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _with_stabilized_alerts(scored: pd.DataFrame, threshold: float, persistence: int = 2) -> pd.DataFrame:
    working = scored.sort_values(["hospital_id", "sample_time"]).copy()
    working["surge_alert_raw"] = (working["surge_probability"] >= threshold).astype(int)
    working["surge_alert_stable"] = (
        working.groupby("hospital_id")["surge_alert_raw"]
        .transform(lambda s: (s.rolling(window=persistence, min_periods=persistence).sum() >= persistence).astype(int))
        .astype(int)
    )
    return working


def _performance_from_rows(group: pd.DataFrame) -> dict[str, float]:
    pred = group["surge_alert_stable"].astype(int)
    actual = group["label"].astype(int)
    tp = int(((pred == 1) & (actual == 1)).sum())
    fp = int(((pred == 1) & (actual == 0)).sum())
    fn = int(((pred == 0) & (actual == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    lead_hit_rate = recall
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "lead_hit_rate": float(lead_hit_rate),
    }


def _ensure_state() -> None:
    if STATE:
        return
    episodes = generate_episodes(datetime(2025, 1, 1), months=6)
    surge_result, test_frame = train_surge_model(episodes)
    surge_frame = build_surge_frame(episodes)
    surge_scored = score_surge_frame(surge_result, surge_frame)
    surge_scored = _with_stabilized_alerts(surge_scored, float(surge_result.threshold), persistence=2).reset_index(drop=True)
    STATE.update(
        {
            "episodes": episodes,
            "surge_result": surge_result,
            "test_frame": test_frame,
            "surge_scored": surge_scored,
            "iot_events": simulate_iot_stream(datetime(2025, 1, 1)),
            "iot_runtime": IoTRuntime(seed=19),
        }
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/dashboard")


@app.get("/dashboard")
def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "dashboard.html")


@app.get("/twin3d")
def twin_3d() -> FileResponse:
    return FileResponse(STATIC_DIR / "twin3d.html")


@app.post("/scenario/build")
def build_scenario() -> dict[str, int]:
    STATE.clear()
    _ensure_state()
    episodes = STATE["episodes"]
    return {"episodes": int(len(episodes))}


@app.get("/occupancy/current")
def current_occupancy(at_time: str | None = None) -> list[dict]:
    _ensure_state()
    episodes = STATE["episodes"]
    when = _resolve_replay_time(episodes, at_time)
    return occupancy_snapshot(episodes, when).to_dict(orient="records")


@app.get("/occupancy/daily")
def daily() -> list[dict]:
    _ensure_state()
    return daily_occupancy(STATE["episodes"]).to_dict(orient="records")


@app.get("/replay/summary")
def replay_summary(at_time: str | None = None) -> dict:
    _ensure_state()
    episodes = STATE["episodes"]
    when = _resolve_replay_time(episodes, at_time)
    return {
        "occupancy": occupancy_snapshot(episodes, when).to_dict(orient="records"),
        "waiting_over_4h": waiting_over_threshold(episodes, when).to_dict(orient="records"),
        "discharge_forecast": discharge_forecast(episodes, when).to_dict(orient="records"),
    }


@app.get("/replay/time-range")
def replay_time_range() -> dict[str, str]:
    _ensure_state()
    episodes = STATE["episodes"]
    start = _to_iso_millis_z(episodes["admission_time"].min())
    end = _to_iso_millis_z(episodes["discharge_time"].max())
    return {"start": start, "end": end}


@app.get("/three/icu-feed")
def three_icu_feed(at_time: str | None = None, hospital_id: str = "H1") -> dict:
    _ensure_state()
    episodes = STATE["episodes"]
    when = _resolve_replay_time(episodes, at_time)
    hospital_cfg = next((h for h in DEFAULT_HOSPITALS if h.hospital_id == hospital_id), DEFAULT_HOSPITALS[0])
    icu_capacity = hospital_cfg.icu_beds
    active_icu = episodes[
        (episodes["hospital_id"] == hospital_id)
        & (episodes["bed_unit"] == "ICU")
        & (episodes["admission_time"] <= when)
        & (episodes["discharge_time"] > when)
    ].sort_values("admission_time")
    occupied_in_beds = active_icu.head(icu_capacity)
    overflow = max(0, len(active_icu) - icu_capacity)

    beds = []
    cols = 4
    spacing = 2.8
    for idx in range(icu_capacity):
        row = idx // cols
        col = idx % cols
        x = -4.2 + col * spacing
        z = -2.8 + row * spacing
        if idx < len(occupied_in_beds):
            patient = occupied_in_beds.iloc[idx]
            remaining_hours = max(
                0.0,
                (pd.Timestamp(patient["discharge_time"]) - pd.Timestamp(when)).total_seconds() / 3600.0,
            )
            discharge_prob_48h = max(0.0, min(1.0, 1.0 - (remaining_hours / 72.0)))
            stable = str(patient["acuity"]).lower() != "critical"
            status = "occupied_stable" if stable else "occupied_critical"
            beds.append(
                {
                    "bed_id": f"{hospital_id}-ICU-{idx+1:02d}",
                    "x": x,
                    "y": 0.55,
                    "z": z,
                    "status": status,
                    "patient_id": patient["patient_id"],
                    "admission_time": _to_iso_millis_z(patient["admission_time"]),
                    "diagnosis": patient["chief_complaint"],
                    "discharge_probability_48h": round(discharge_prob_48h, 3),
                }
            )
        else:
            beds.append(
                {
                    "bed_id": f"{hospital_id}-ICU-{idx+1:02d}",
                    "x": x,
                    "y": 0.55,
                    "z": z,
                    "status": "empty",
                    "patient_id": None,
                    "admission_time": None,
                    "diagnosis": None,
                    "discharge_probability_48h": None,
                }
            )

    critical_beds = [bed for bed in beds if bed["status"] == "occupied_critical"]
    target_bed = critical_beds[0] if critical_beds else beds[int(when.minute) % len(beds)]
    t = (when.minute * 60 + when.second) % 18
    phase = t / 18.0
    nurse_start = {"x": 0.0, "z": 6.8}
    nurse = {
        "x": round(nurse_start["x"] + (target_bed["x"] - nurse_start["x"]) * phase, 3),
        "y": 0.5,
        "z": round(nurse_start["z"] + (target_bed["z"] - nurse_start["z"]) * phase, 3),
        "target_bed_id": target_bed["bed_id"],
    }

    iot_runtime: IoTRuntime = STATE["iot_runtime"]
    iot_state = iot_runtime.step(when.to_pydatetime())

    return {
        "timestamp": _to_iso_millis_z(when),
        "hospital_id": hospital_id,
        "icu_capacity": icu_capacity,
        "overflow_queue": overflow,
        "beds": beds,
        "nurse": nurse,
        "nurse_calls": [{"bed_id": bed["bed_id"], "priority": "high" if bed["status"] == "occupied_critical" else "normal"} for bed in critical_beds[:4]],
        "iot": iot_state,
    }


@app.get("/surge/evaluate")
def surge_evaluate() -> dict:
    _ensure_state()
    surge_result = STATE["surge_result"]
    return {"threshold": surge_result.threshold, "metrics": surge_result.metrics, "confusion_matrix": surge_result.confusion}


@app.get("/surge/predict")
def surge_predict() -> list[dict]:
    _ensure_state()
    scored = STATE["surge_scored"].copy()
    if scored.empty:
        raise HTTPException(status_code=404, detail="no surge features available")
    scored = scored.sort_values(["sample_time", "hospital_id"])
    scored["sample_time"] = scored["sample_time"].map(_to_iso_millis_z)
    return scored[["sample_time", "hospital_id", "surge_probability", "surge_alert_stable"]].rename(
        columns={"surge_alert_stable": "surge_prediction"}
    ).to_dict(orient="records")


@app.get("/surge/timeseries")
def surge_timeseries() -> dict:
    _ensure_state()
    scored = STATE["surge_scored"].copy()
    scored["sample_time"] = scored["sample_time"].map(_to_iso_millis_z)
    records = scored[
        [
            "sample_time",
            "hospital_id",
            "surge_probability",
            "surge_alert_raw",
            "surge_alert_stable",
            "current_icu_occupancy",
            "future_occupancy_pct",
            "label",
        ]
    ].to_dict(orient="records")
    return {
        "threshold": float(STATE["surge_result"].threshold),
        "records": records,
    }


@app.get("/surge/summary")
def surge_summary() -> dict:
    _ensure_state()
    scored = STATE["surge_scored"]
    threshold = float(STATE["surge_result"].threshold)
    latest_rows = scored.sort_values("sample_time").groupby("hospital_id", as_index=False).tail(1)
    by_hospital = []
    alerts = 0
    for _, row in latest_rows.iterrows():
        prob = float(row["surge_probability"])
        predicted = int(row["surge_alert_stable"])
        alerts += predicted
        hospital_rows = scored[scored["hospital_id"] == row["hospital_id"]]
        performance = _performance_from_rows(hospital_rows)
        by_hospital.append(
            {
                "hospital_id": row["hospital_id"],
                "surge_probability": prob,
                "surge_prediction": predicted,
                "future_occupancy_pct": float(row["future_occupancy_pct"]),
                "risk_level": "high" if predicted == 1 and float(row["future_occupancy_pct"]) >= 0.95 else "medium" if predicted == 1 else "low",
                "performance": performance,
            }
        )
    return {
        "threshold": threshold,
        "alerting_hospitals": alerts,
        "hospital_count": int(len(by_hospital)),
        "hospitals": by_hospital,
    }


@app.get("/transfer/simulate")
def transfer_simulate() -> dict:
    _ensure_state()
    episodes = STATE["episodes"]
    surge_predictions = STATE["surge_scored"][["sample_time", "hospital_id", "surge_probability", "surge_alert_stable"]].rename(
        columns={"surge_alert_stable": "surge_prediction"}
    )
    return simulate_transfer_protocol(episodes, surge_predictions).__dict__


@app.get("/iot/breaches")
def iot_breaches() -> list[dict]:
    _ensure_state()
    return detect_zone_breach(STATE["iot_events"]).to_dict(orient="records")
