"""Cálculo de métricas auxiliares.

Funciones pequeñas para extraer día/hora desde timestamps y apoyar los gráficos."""

from __future__ import annotations

from typing import Dict, Any, List, Tuple
from datetime import datetime
import re
from collections import Counter, defaultdict

from core.models import Patient, Priority


_WORD_RE = re.compile(r"[a-zA-ZáéíóúñçÁÉÍÓÚÑÇ]{3,}", re.UNICODE)
STOPWORDS = {
    "que", "con", "sin", "para", "porque", "por", "una", "uno", "unos", "unas",
    "del", "de", "la", "el", "los", "las", "y", "o", "en", "a", "al", "se",
    "me", "mi", "mis", "su", "sus", "un", "muy", "hace", "desde", "tengo",
    "dolor", "fiebre"  # keep generic terms low signal
}


def day_key_from_iso(iso: str) -> str:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone()
    return dt.date().isoformat()


def hour_from_iso(iso: str) -> int:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone()
    return dt.hour


def tokenize(symptoms: str) -> List[str]:
    words = [w.lower() for w in _WORD_RE.findall(symptoms or "")]
    return [w for w in words if w not in STOPWORDS]


def compute_daily_stats(patients: List[Patient], day: str) -> Dict[str, Any]:
    """
    day: 'YYYY-MM-DD' (local day)
    """
    todays = [p for p in patients if day_key_from_iso(p.created_at) == day]

    counts = Counter()
    waits_by_prio = defaultdict(list)
    hours = Counter()
    token_counter = Counter()

    for p in todays:
        pr = p.final_priority or p.suggested_priority or Priority.LOW.value
        counts[pr] += 1
        hours[hour_from_iso(p.created_at)] += 1
        token_counter.update(tokenize(p.symptoms))

        dur = p.duration_seconds()
        if dur is not None:
            waits_by_prio[pr].append(dur / 60.0)

    avg_wait = {}
    for pr, values in waits_by_prio.items():
        avg_wait[pr] = round(sum(values) / max(1, len(values)), 2)

    top_symptoms = token_counter.most_common(12)
    peak_hours = hours.most_common(6)

    return {
        "day": day,
        "total": len(todays),
        "counts_by_priority": dict(counts),
        "avg_wait_min_by_priority": avg_wait,
        "top_symptom_words": top_symptoms,
        "peak_hours": peak_hours,
    }


def build_text_report(stats: Dict[str, Any]) -> str:
    lines = []
    lines.append(f"Resumen diario — {stats.get('day')}")
    lines.append("=" * 40)
    lines.append(f"Total pacientes: {stats.get('total', 0)}")
    lines.append("")
    lines.append("Pacientes por prioridad:")
    for pr in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]:
        key = pr.value
        lines.append(f"  {pr.emoji} {pr.label_es}: {stats.get('counts_by_priority', {}).get(key, 0)}")
    lines.append("")
    lines.append("Tiempo medio de atención (min) por prioridad (solo atendidos):")
    avg = stats.get("avg_wait_min_by_priority", {})
    for pr in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]:
        key = pr.value
        v = avg.get(key)
        lines.append(f"  {pr.emoji} {pr.label_es}: {v if v is not None else '—'}")
    lines.append("")
    lines.append("Síntomas/palabras frecuentes:")
    for w, c in stats.get("top_symptom_words", []):
        lines.append(f"  - {w}: {c}")
    lines.append("")
    lines.append("Horas pico (entradas):")
    for h, c in stats.get("peak_hours", []):
        lines.append(f"  - {h:02d}:00 — {c}")
    return "\n".join(lines)
