from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from .aggregation import occupancy_snapshot

FEATURE_COLUMNS = [
    "day_of_week",
    "holiday_flag",
    "flu_incidence",
    "previous_day_ed_volume",
    "current_icu_occupancy",
    "icu_trend",
]


@dataclass
class SurgeModelResult:
    pipeline: Any
    threshold: float
    metrics: dict[str, float]
    confusion: list[list[int]]


def _build_training_frame(episodes: pd.DataFrame, samples_per_day: int = 4) -> pd.DataFrame:
    start = episodes["admission_time"].min().floor("D")
    end = episodes["discharge_time"].max().ceil("D")
    sample_times = pd.date_range(start, end, freq=f"{24 // samples_per_day}h", inclusive="left")
    if len(sample_times) == 0:
        raise ValueError("no sample times available")

    flu_series = pd.Series(
        np.clip(0.35 + 0.2 * np.sin(np.linspace(0, 4 * np.pi, len(sample_times))), 0.0, 1.0),
        index=sample_times,
        name="flu_incidence",
    )
    previous_ed_volume = episodes.groupby(episodes["ed_arrival_time"].dt.floor("D")).size()
    rows = []
    for sample_time in sample_times:
        snapshot = occupancy_snapshot(episodes, sample_time.to_pydatetime())
        for hospital_id, hospital_snap in snapshot.groupby("hospital_id"):
            icu_row = hospital_snap[hospital_snap["bed_unit"] == "ICU"]
            if icu_row.empty:
                continue
            occupied = int(icu_row.iloc[0]["occupied"])
            capacity = int(icu_row.iloc[0]["capacity"])
            current_pct = occupied / capacity
            horizon_time = sample_time + pd.Timedelta(hours=6)
            future_snapshot = occupancy_snapshot(episodes, horizon_time.to_pydatetime())
            future_icu = future_snapshot[(future_snapshot["hospital_id"] == hospital_id) & (future_snapshot["bed_unit"] == "ICU")]
            future_pct = float(future_icu.iloc[0]["occupancy_pct"]) if not future_icu.empty else 0.0
            label = int(future_pct > 0.95)
            previous_day = (sample_time - pd.Timedelta(days=1)).normalize()
            prev_ed = int(previous_ed_volume.get(previous_day, 0))
            rows.append(
                {
                    "hospital_id": hospital_id,
                    "day_of_week": sample_time.dayofweek,
                    "holiday_flag": int(sample_time.dayofweek >= 5),
                    "flu_incidence": float(flu_series.loc[sample_time]),
                    "previous_day_ed_volume": prev_ed,
                    "current_icu_occupancy": current_pct,
                    "icu_trend": float(current_pct - 0.85),
                    "label": label,
                    "future_occupancy_pct": future_pct,
                    "sample_time": sample_time,
                }
            )
    frame = pd.DataFrame(rows)
    if frame["label"].nunique() < 2:
        raise ValueError("training frame does not contain enough surge variation")
    return frame


def train_surge_model(episodes: pd.DataFrame, random_state: int = 13) -> tuple[SurgeModelResult, pd.DataFrame]:
    frame = _build_training_frame(episodes)
    X = frame[FEATURE_COLUMNS]
    y = frame["label"].astype(int)
    X_train, X_temp, y_train, y_temp, _, frame_temp = train_test_split(
        X, y, frame, test_size=0.3, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test, frame_val, frame_test = train_test_split(
        X_temp, y_temp, frame_temp, test_size=0.5, random_state=random_state, stratify=y_temp
    )

    base_model = XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1,
    )
    base_model.fit(X_train, y_train)
    val_probs = base_model.predict_proba(X_val)[:, 1]
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.2, 0.9, 36):
        preds = (val_probs >= threshold).astype(int)
        precision = precision_score(y_val, preds, zero_division=0)
        recall = recall_score(y_val, preds, zero_division=0)
        f1 = f1_score(y_val, preds, zero_division=0)
        if precision >= 0.5 and recall >= 0.25 and f1 > best_score:
            best_threshold = float(threshold)
            best_score = float(f1)
    if best_score < 0:
        threshold_scores = []
        for threshold in np.linspace(0.2, 0.9, 36):
            preds = (val_probs >= threshold).astype(int)
            f1 = f1_score(y_val, preds, zero_division=0)
            precision = precision_score(y_val, preds, zero_division=0)
            recall = recall_score(y_val, preds, zero_division=0)
            threshold_scores.append((f1, precision, recall, threshold))
        best_score, _, _, best_threshold = max(threshold_scores, key=lambda item: (item[0], item[1], item[2], item[3]))
    test_probs = base_model.predict_proba(X_test)[:, 1]
    test_pred = (test_probs >= best_threshold).astype(int)
    metrics = {
        "f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "positive_rate": float(test_pred.mean()),
    }
    confusion = confusion_matrix(y_test, test_pred, labels=[0, 1]).tolist()
    return SurgeModelResult(pipeline=base_model, threshold=float(best_threshold), metrics=metrics, confusion=confusion), frame_test.reset_index(drop=True)


def predict_surge(result: SurgeModelResult, features: pd.DataFrame) -> pd.DataFrame:
    probabilities = result.pipeline.predict_proba(features)[:, 1]
    predictions = (probabilities >= result.threshold).astype(int)
    output = features.copy()
    output["surge_probability"] = probabilities
    output["surge_prediction"] = predictions
    return output


def build_surge_frame(episodes: pd.DataFrame, samples_per_day: int = 4) -> pd.DataFrame:
    return _build_training_frame(episodes, samples_per_day=samples_per_day)


def score_surge_frame(result: SurgeModelResult, frame: pd.DataFrame) -> pd.DataFrame:
    scored = frame.copy()
    predicted = predict_surge(result, scored[FEATURE_COLUMNS])
    scored["surge_probability"] = predicted["surge_probability"].values
    scored["surge_prediction"] = predicted["surge_prediction"].values
    return scored
