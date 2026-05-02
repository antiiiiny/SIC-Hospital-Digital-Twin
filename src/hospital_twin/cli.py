from __future__ import annotations

from datetime import datetime

from .aggregation import daily_occupancy
from .synthetic import generate_episodes
from .surge_model import train_surge_model


def run_smoke() -> dict:
    episodes = generate_episodes(datetime(2025, 1, 1), months=6)
    daily = daily_occupancy(episodes)
    result, _ = train_surge_model(episodes)
    return {
        "episodes": len(episodes),
        "daily_rows": len(daily),
        "surge_threshold": result.threshold,
        "surge_precision": result.metrics["precision"],
        "surge_recall": result.metrics["recall"],
    }


if __name__ == "__main__":
    print(run_smoke())
