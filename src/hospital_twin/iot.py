from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import random

import numpy as np
import pandas as pd


@dataclass
class IoTEvent:
    timestamp: datetime
    asset_id: str
    asset_type: str
    x: float
    y: float
    zone: str
    authorized: bool
    temperature_c: float
    humidity_pct: float
    co2_ppm: float


@dataclass
class IoTAlert:
    timestamp: datetime
    severity: str
    message: str
    asset_id: str
    co2_ppm: float


class IoTRuntime:
    """Stateful IoT simulator that emits moving assets, room sensors, and rule-based alerts."""

    def __init__(self, seed: int = 19) -> None:
        self.rng = random.Random(seed)
        self.asset_zones = {"V1": "ICU", "V2": "ICU", "V3": "general"}

    def step(self, timestamp: datetime) -> dict:
        icu_co2 = max(420.0, self.rng.gauss(760, 110))
        if self.rng.random() < 0.18:
            icu_co2 += self.rng.uniform(80, 220)
        room_sensors = {
            "ICU": {
                "temperature_c": round(max(18.0, self.rng.gauss(22.1, 0.8)), 2),
                "humidity_pct": round(min(65.0, max(28.0, self.rng.gauss(45.0, 4.5))), 2),
                "co2_ppm": round(icu_co2, 2),
            },
            "general": {
                "temperature_c": round(max(18.0, self.rng.gauss(22.6, 0.7)), 2),
                "humidity_pct": round(min(65.0, max(28.0, self.rng.gauss(43.0, 4.0))), 2),
                "co2_ppm": round(max(420.0, self.rng.gauss(640, 75)), 2),
            },
        }

        assets = []
        alerts: list[IoTAlert] = []
        for asset_id, previous_zone in list(self.asset_zones.items()):
            if previous_zone == "ICU":
                zone = "general" if self.rng.random() < 0.22 else "ICU"
            else:
                zone = "ICU" if self.rng.random() < 0.40 else "general"
            authorized = True
            # Unauthorized movement is intentionally sparse for meaningful alerts.
            if previous_zone == "ICU" and zone == "general" and self.rng.random() < 0.35:
                authorized = False
            x_base = 7.5 if zone == "ICU" else 23.0
            y_base = 8.5 if zone == "ICU" else 9.0
            assets.append(
                {
                    "asset_id": asset_id,
                    "asset_type": "ventilator",
                    "zone": zone,
                    "previous_zone": previous_zone,
                    "authorized": authorized,
                    "x": round(x_base + self.rng.uniform(-4.0, 4.0), 2),
                    "y": round(y_base + self.rng.uniform(-4.0, 4.0), 2),
                }
            )
            if previous_zone == "ICU" and zone == "general" and (not authorized) and room_sensors["ICU"]["co2_ppm"] > 800:
                alerts.append(
                    IoTAlert(
                        timestamp=timestamp,
                        severity="high",
                        message="Unauthorized ventilator transfer while ICU CO2 exceeds 800 ppm",
                        asset_id=asset_id,
                        co2_ppm=room_sensors["ICU"]["co2_ppm"],
                    )
                )
            self.asset_zones[asset_id] = zone

        return {
            "timestamp": timestamp,
            "assets": assets,
            "room_sensors": room_sensors,
            "alerts": [
                {
                    "timestamp": alert.timestamp.isoformat(),
                    "severity": alert.severity,
                    "message": alert.message,
                    "asset_id": alert.asset_id,
                    "co2_ppm": alert.co2_ppm,
                }
                for alert in alerts
            ],
        }


def simulate_iot_stream(start: datetime, periods: int = 120, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range(start=start, periods=periods, freq="5min")
    rows = []
    for i, timestamp in enumerate(times):
        zone = "ICU" if i % 7 != 0 else "general"
        co2 = float(np.clip(rng.normal(760 if zone == "ICU" else 620, 85), 450, 1200))
        rows.append(
            {
                "timestamp": timestamp,
                "asset_id": f"V{(i % 3) + 1}",
                "asset_type": "ventilator",
                "x": float(rng.uniform(0, 30)),
                "y": float(rng.uniform(0, 18)),
                "zone": zone,
                "authorized": bool(i % 11 != 0),
                "temperature_c": float(np.clip(rng.normal(22.0, 0.8), 19, 26)),
                "humidity_pct": float(np.clip(rng.normal(45.0, 4.0), 30, 60)),
                "co2_ppm": co2,
            }
        )
    return pd.DataFrame(rows)


def detect_zone_breach(events: pd.DataFrame) -> pd.DataFrame:
    events = events.copy()
    events["breach"] = (events["asset_type"] == "ventilator") & (~events["authorized"]) & (events["zone"] != "ICU") & (events["co2_ppm"] > 800)
    return events[events["breach"]].reset_index(drop=True)
