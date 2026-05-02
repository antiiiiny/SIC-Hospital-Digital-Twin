from datetime import datetime

from hospital_twin.aggregation import daily_occupancy, occupancy_snapshot
from hospital_twin.synthetic import generate_episodes
from hospital_twin.surge_model import train_surge_model


def test_pipeline_smoke() -> None:
    episodes = generate_episodes(datetime(2025, 1, 1), months=1)
    assert len(episodes) > 0
    daily = daily_occupancy(episodes)
    assert not daily.empty
    result, _ = train_surge_model(episodes)
    assert 0.0 <= result.threshold <= 1.0
    assert result.metrics["precision"] >= 0.0
    assert result.metrics["recall"] >= 0.0
    snapshot = occupancy_snapshot(episodes, episodes["admission_time"].min().to_pydatetime())
    assert not snapshot.empty
