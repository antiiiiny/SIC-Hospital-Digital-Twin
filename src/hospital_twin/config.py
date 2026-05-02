from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HospitalConfig:
    hospital_id: str
    name: str
    setting: str
    icu_beds: int
    general_beds: int
    pediatric_beds: int


DEFAULT_HOSPITALS = (
    HospitalConfig("H1", "Metro General", "urban", 8, 132, 20),
    HospitalConfig("H2", "Lakeside Medical", "suburban", 6, 102, 14),
    HospitalConfig("H3", "Pine Valley Hospital", "rural", 4, 66, 8),
)

UNITS = ("ICU", "general", "pediatric")
