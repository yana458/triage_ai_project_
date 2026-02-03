"""Generación de gráficas.

Crea PNG automáticos (matplotlib) con métricas del día y los guarda en reports/outputs/."""

from __future__ import annotations

from typing import Dict, Any, List
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict

import matplotlib.pyplot as plt

from core.models import Patient, Priority
from .stats import day_key_from_iso, hour_from_iso


def generate_charts(patients: List[Patient], day: str, out_dir: Path) -> Dict[str, Path]:
    """
    Creates PNG charts:
      - patients_by_priority.png
      - load_by_hour.png
      - avg_wait_by_priority.png
    Returns dict of created paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    todays = [p for p in patients if day_key_from_iso(p.created_at) == day]

    created = {}

    # 1) Barras: pacientes por prioridad
    counts = Counter()
    for p in todays:
        pr = p.final_priority or p.suggested_priority or Priority.LOW.value
        counts[pr] += 1

    labels = [f"{pr.emoji} {pr.label_es}" for pr in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]]
    values = [counts.get(pr.value, 0) for pr in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]]

    plt.figure(figsize=(10, 4))
    plt.title(f"Pacientes por prioridad — {day}")
    plt.bar(labels, values)
    plt.ylabel("Nº pacientes")
    p1 = out_dir / f"patients_by_priority_{day}.png"
    plt.tight_layout()
    plt.savefig(p1, dpi=140)
    plt.close()
    created["patients_by_priority"] = p1

    # 2) Línea: carga por hora
    hours = Counter()
    for p in todays:
        hours[hour_from_iso(p.created_at)] += 1
    xs = list(range(24))
    ys = [hours.get(h, 0) for h in xs]

    plt.figure(figsize=(10, 4))
    plt.title(f"Carga por hora (entradas) — {day}")
    plt.plot(xs, ys, marker="o")
    plt.xticks(xs)
    plt.xlabel("Hora del día")
    plt.ylabel("Entradas")
    p2 = out_dir / f"load_by_hour_{day}.png"
    plt.tight_layout()
    plt.savefig(p2, dpi=140)
    plt.close()
    created["load_by_hour"] = p2

    # 3) Barras: tiempo medio de atención por prioridad (solo atendidos)
    waits = defaultdict(list)
    for p in todays:
        dur = p.duration_seconds()
        if dur is None:
            continue
        pr = p.final_priority or p.suggested_priority or Priority.LOW.value
        waits[pr].append(dur / 60.0)

    avg = []
    for pr in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]:
        vals = waits.get(pr.value, [])
        avg.append(sum(vals) / len(vals) if vals else 0.0)

    plt.figure(figsize=(10, 4))
    plt.title(f"Tiempo medio de atención (min) — {day}")
    plt.bar(labels, avg)
    plt.ylabel("Minutos")
    p3 = out_dir / f"avg_wait_by_priority_{day}.png"
    plt.tight_layout()
    plt.savefig(p3, dpi=140)
    plt.close()
    created["avg_wait_by_priority"] = p3

    return created
