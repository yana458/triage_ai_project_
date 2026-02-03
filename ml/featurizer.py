"""Preparación de variables.

Convierte síntomas (texto) + constantes numéricas a un formato apto para el pipeline de scikit-learn."""

from __future__ import annotations

from typing import List

NUMERIC_COLS: List[str] = [
    "age",
    "temperature",
    "heart_rate",
    "sat_o2",
    "pain",
    "onset_minutes",
]
TEXT_COL = "symptoms"
