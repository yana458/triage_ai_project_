"""Gestión del dataset local.

Añade ejemplos de entrenamiento (jsonl) y permite cargarlos para entrenar el modelo."""

from __future__ import annotations

import json
from typing import Dict, Any, List, Tuple
from pathlib import Path

from core.storage import paths, ensure_project_structure


def append_training_example(example: Dict[str, Any]) -> None:
    """
    Appends one example to data/training_data.jsonl (JSON Lines).
    Each line is independent and easy to inspect / merge.
    """
    ensure_project_structure()
    p = paths()["training_path"]
    line = json.dumps(example, ensure_ascii=False)
    with p.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_training_examples(limit: int | None = None) -> List[Dict[str, Any]]:
    ensure_project_structure()
    p = paths()["training_path"]
    if not p.exists():
        return []
    examples: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except Exception:
                continue
    return examples


def dataset_size() -> int:
    ensure_project_structure()
    p = paths()["training_path"]
    if not p.exists():
        return 0
    # Count lines (fast enough for small datasets)
    with p.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)
