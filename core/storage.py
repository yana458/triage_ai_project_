"""Persistencia local.

Carga y guarda el estado de la app (cola, atendidos, ajustes) en ficheros JSON en /data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from .models import Patient


def project_root() -> Path:
    # This file is in triage_ai/core/storage.py -> root is two levels up
    return Path(__file__).resolve().parents[1]


def paths() -> Dict[str, Path]:
    root = project_root()
    return {
        "root": root,
        "data_dir": root / "data",
        "models_dir": root / "models",
        "reports_dir": root / "reports",
        "outputs_dir": root / "reports" / "outputs",
        "db_path": root / "data" / "db.json",
        "training_path": root / "data" / "training_data.jsonl",
        "model_path": root / "models" / "model.pkl",
        "model_meta_path": root / "models" / "model_meta.json",
    }


DEFAULT_SETTINGS: Dict[str, Any] = {
    "auto_retrain_every_corrections": 10,
    "min_examples_to_use_ml": 30,
    "sort_mode": "PRIORITY",  # PRIORITY or WAIT
}

DEFAULT_DB: Dict[str, Any] = {
    "queue": [],
    "attended": [],
    "settings": DEFAULT_SETTINGS.copy(),
    "counters": {
        "corrections_since_train": 0,
        "last_train_at": None,
    },
}


def ensure_dirs() -> None:
    p = paths()
    p["data_dir"].mkdir(parents=True, exist_ok=True)
    p["models_dir"].mkdir(parents=True, exist_ok=True)
    p["outputs_dir"].mkdir(parents=True, exist_ok=True)


def ensure_project_structure() -> None:
    """
    Creates required directories and initializes data/db.json if missing.
    Safe to call many times.
    """
    ensure_dirs()
    p = paths()
    if not p["db_path"].exists():
        p["db_path"].write_text(json.dumps(DEFAULT_DB, ensure_ascii=False, indent=2), encoding="utf-8")


def load_db() -> Dict[str, Any]:
    ensure_project_structure()
    p = paths()
    if not p["db_path"].exists():
        return DEFAULT_DB.copy()
    try:
        data = json.loads(p["db_path"].read_text(encoding="utf-8"))
    except Exception:
        # If corrupted, keep a safe backup
        backup = p["db_path"].with_suffix(".corrupt.json")
        backup.write_text(p["db_path"].read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
        data = DEFAULT_DB.copy()

    # Ensure required keys
    for k, v in DEFAULT_DB.items():
        if k not in data:
            data[k] = v if not isinstance(v, dict) else v.copy()
    # Merge settings defaults
    for k, v in DEFAULT_SETTINGS.items():
        data["settings"].setdefault(k, v)
    data["counters"].setdefault("corrections_since_train", 0)
    data["counters"].setdefault("last_train_at", None)
    data.setdefault("queue", [])
    data.setdefault("attended", [])
    return data


def save_db(db: Dict[str, Any]) -> None:
    ensure_dirs()
    p = paths()
    p["db_path"].write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")


def list_queue(db: Optional[Dict[str, Any]] = None) -> List[Patient]:
    d = db or load_db()
    return [Patient.from_dict(x) for x in d.get("queue", [])]


def list_attended(db: Optional[Dict[str, Any]] = None) -> List[Patient]:
    d = db or load_db()
    return [Patient.from_dict(x) for x in d.get("attended", [])]


def upsert_patient_in_list(items: List[Dict[str, Any]], patient: Patient) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    found = False
    for x in items:
        if x.get("patient_id") == patient.patient_id:
            out.append(patient.to_dict())
            found = True
        else:
            out.append(x)
    if not found:
        out.append(patient.to_dict())
    return out


def add_to_queue(patient: Patient) -> None:
    db = load_db()
    db["queue"].append(patient.to_dict())
    save_db(db)


def update_patient(patient: Patient) -> None:
    db = load_db()
    db["queue"] = upsert_patient_in_list(db.get("queue", []), patient)
    db["attended"] = upsert_patient_in_list(db.get("attended", []), patient)
    save_db(db)


def move_to_attended(patient_id: str, note: str = "") -> Optional[Patient]:
    db = load_db()
    queue = [Patient.from_dict(x) for x in db.get("queue", [])]
    attended = [Patient.from_dict(x) for x in db.get("attended", [])]

    target = None
    remaining = []
    for p in queue:
        if p.patient_id == patient_id:
            target = p
        else:
            remaining.append(p)

    if not target:
        return None

    target.status = "ATTENDED"
    target.attended_at = datetime.now(timezone.utc).isoformat()
    if note:
        target.outcome_note = note

    attended.append(target)
    db["queue"] = [p.to_dict() for p in remaining]
    db["attended"] = [p.to_dict() for p in attended]
    save_db(db)
    return target


def delete_model_files() -> None:
    p = paths()
    for fp in (p["model_path"], p["model_meta_path"]):
        if fp.exists():
            fp.unlink(missing_ok=True)


def set_setting(key: str, value: Any) -> None:
    db = load_db()
    db["settings"][key] = value
    save_db(db)


def get_setting(key: str, default: Any = None) -> Any:
    db = load_db()
    return db.get("settings", {}).get(key, default)


def bump_correction_counter(n: int = 1) -> int:
    db = load_db()
    db["counters"]["corrections_since_train"] = int(db["counters"].get("corrections_since_train", 0)) + n
    save_db(db)
    return db["counters"]["corrections_since_train"]


def reset_correction_counter(train_time_iso: Optional[str] = None) -> None:
    db = load_db()
    db["counters"]["corrections_since_train"] = 0
    if train_time_iso is not None:
        db["counters"]["last_train_at"] = train_time_iso
    save_db(db)
