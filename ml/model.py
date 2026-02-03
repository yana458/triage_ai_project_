"""Modelo de Machine Learning offline.

Entrena y predice la prioridad usando TF-IDF para texto + variables numéricas. Guarda/carga el modelo con joblib."""

from __future__ import annotations

from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timezone
import json

import joblib

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

import numpy as np
from core.models import Priority
from core import rules
from core.storage import paths, ensure_project_structure, load_db, bump_correction_counter, reset_correction_counter
from ml.dataset import load_training_examples, dataset_size
from ml.featurizer import NUMERIC_COLS, TEXT_COL


# --- Transformadores auxiliares (serializables con joblib) ---
class TextSelector(BaseEstimator, TransformerMixin):
    """Extrae la columna de texto (síntomas) de una lista de diccionarios."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for r in X:
            if isinstance(r, dict):
                out.append((r.get(TEXT_COL) or ""))
            else:
                out.append("")
        return out


class NumericDictSelector(BaseEstimator, TransformerMixin):
    """Extrae variables numéricas como dicts desde una lista de diccionarios.

    Los valores ausentes se omiten; DictVectorizer tratará las claves no presentes como 0.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for r in X:
            d = {}
            if isinstance(r, dict):
                for col in NUMERIC_COLS:
                    v = r.get(col, None)
                    if v is None or v == "":
                        continue
                    try:
                        d[col] = float(v)
                    except Exception:
                        continue
            out.append(d)
        return out



# -----------------------------
# Model I/O
# -----------------------------
def _model_paths():
    p = paths()
    return p["model_path"], p["model_meta_path"]


def model_exists() -> bool:
    model_path, _ = _model_paths()
    return model_path.exists()


def load_model() -> Optional[Pipeline]:
    ensure_project_structure()
    model_path, _ = _model_paths()
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception:
        return None


def save_model(model: Pipeline, meta: Dict[str, Any]) -> None:
    ensure_project_structure()
    model_path, meta_path = _model_paths()
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_meta() -> Dict[str, Any]:
    _, meta_path = _model_paths()
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


# -----------------------------
# Training
# -----------------------------
# --- Pipeline ML (TF-IDF + numéricas + clasificador) ---

def build_pipeline() -> Pipeline:
    """Construye el pipeline ML (offline) SIN pandas y serializable con joblib.

    - Texto (síntomas) -> TF-IDF
    - Numéricas (edad/constantes) -> DictVectorizer
    - Unión de features -> LogisticRegression
    """

    text_pipe = Pipeline(steps=[
        ("select", TextSelector()),
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            max_features=4000,
        )),
    ])

    num_pipe = Pipeline(steps=[
        ("select", NumericDictSelector()),
        ("vec", DictVectorizer(sparse=True)),
    ])

    features = FeatureUnion([
        ("text", text_pipe),
        ("num", num_pipe),
    ])

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        n_jobs=None,
    )

    return Pipeline(steps=[
        ("features", features),
        ("clf", clf),
    ])


def _examples_to_xy(examples: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    y: List[str] = []
    valid_labels = {p.value for p in Priority}
    for ex in examples:
        label = ex.get("label")
        if label not in valid_labels:
            continue
        row = {
            "symptoms": ex.get("symptoms", ""),
            "age": ex.get("age"),
            "temperature": ex.get("temperature"),
            "heart_rate": ex.get("heart_rate"),
            "sat_o2": ex.get("sat_o2"),
            "pain": ex.get("pain"),
            "onset_minutes": ex.get("onset_minutes"),
        }
        rows.append(row)
        y.append(label)
    X = rows
    return X, y


def train_from_dataset() -> Tuple[bool, str]:
    """
    Train model from all saved examples and persist it.
    Returns (success, message).
    """
    ensure_project_structure()
    examples = load_training_examples()
    if len(examples) < 10:
        return False, f"Dataset demasiado pequeño ({len(examples)} ejemplos)."

    X, y = _examples_to_xy(examples)
    if len(X) < 10:
        return False, "No hay suficientes ejemplos válidos con etiquetas."

    model = build_pipeline()
    model.fit(X, y)

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_samples": int(len(X)),
        "classes": list(getattr(model.named_steps["clf"], "classes_", [])),
    }
    save_model(model, meta)

    # Update counters in db
    reset_correction_counter(meta["trained_at"])
    return True, f"Modelo entrenado con {len(X)} ejemplos."


# -----------------------------
# Prediction + explainability
# -----------------------------
def _top_keywords_from_model(model: Pipeline, symptoms: str, predicted_label: str, k: int = 5) -> List[str]:
    """
    Lightweight explainability:
      - take predicted class coefficients
      - show keywords present in symptoms with highest positive contribution
    """
    try:
        features: FeatureUnion = model.named_steps["features"]
        clf: LogisticRegression = model.named_steps["clf"]

        txt_pipe: Pipeline = dict(features.transformer_list)["txt"]
        vect: TfidfVectorizer = txt_pipe.named_steps["tfidf"]
        feature_names = vect.get_feature_names_out()

        X_txt = vect.transform([symptoms or ""])
        if X_txt.nnz == 0:
            return []

        classes = list(clf.classes_)
        if predicted_label not in classes:
            return []

        class_idx = classes.index(predicted_label)
        coef = clf.coef_[class_idx]  # includes text + num
        n_txt = len(feature_names)
        coef_txt = coef[:n_txt]

        X_txt = X_txt.tocsr()
        idxs = X_txt.indices
        vals = X_txt.data

        scores = []
        for i, v in zip(idxs, vals):
            c = float(coef_txt[i]) * float(v)
            if c > 0:
                scores.append((c, feature_names[i]))

        scores.sort(reverse=True, key=lambda x: x[0])
        out = []
        seen = set()
        for _, term in scores[:k]:
            if term not in seen:
                out.append(term)
                seen.add(term)
        return out
    except Exception:
        return []


def predict_ml(model: Pipeline, features: Dict[str, Any]) -> Tuple[Priority, float, List[str]]:
    """
    Returns (priority, confidence, explanation_lines)
    """
    # El pipeline trabaja con una lista de dicts (un ejemplo = un dict de variables)
    X = [{
        "symptoms": features.get("symptoms", ""),
        "age": features.get("age"),
        "temperature": features.get("temperature"),
        "heart_rate": features.get("heart_rate"),
        "sat_o2": features.get("sat_o2"),
        "pain": features.get("pain"),
        "onset_minutes": features.get("onset_minutes"),
    }]

    label = model.predict(X)[0]
    try:
        proba = model.predict_proba(X)[0]
        conf = float(np.max(proba))
    except Exception:
        conf = 0.55

    kw = _top_keywords_from_model(model, features.get("symptoms", ""), label)
    expl: List[str] = []
    if kw:
        expl.append("IA detectó palabras clave: " + ", ".join(kw))
    expl.append("Predicción IA basada en ejemplos guardados localmente.")
    return Priority(label), conf, expl


# -----------------------------
# Hybrid system
# -----------------------------
def hybrid_triage(features: Dict[str, Any]) -> Tuple[Priority, float, List[str], str]:
    """
    Rules-first hybrid:
      1) hard rules for critical/high-risk
      2) ML if available + enough examples
      3) fallback heuristics

    Returns:
      (priority, confidence, explanations, source)
      source in {"RULES", "ML", "HEURISTIC"}
    """
    prio_rules, reasons_rules = rules.rule_based_triage(features)
    if prio_rules is not None:
        explanations = ["Regla clínica activada:"] + reasons_rules
        return prio_rules, 1.0, explanations, "RULES"

    db = load_db()
    settings = db.get("settings", {})
    min_examples = int(settings.get("min_examples_to_use_ml", 30))
    n = dataset_size()

    model = load_model()
    if model is not None and n >= min_examples:
        prio_ml, conf, expl = predict_ml(model, features)

    # Por diseño: el nivel 🟥 se reserva a reglas clínicas explícitas
    if prio_ml == Priority.EMERGENCY:
        explanations = [
            "IA (offline) detectó alta prioridad, pero por diseño el nivel 'Emergencia' solo lo asignan reglas clínicas."
        ] + expl
        return Priority.VERY_URGENT, min(conf, 0.85), explanations, "ML"

    explanations = ["IA (offline) sugiere este nivel."] + expl
    return prio_ml, conf, explanations, "ML"

# -----------------------------
# Learning from corrections
# -----------------------------
def record_correction(features: Dict[str, Any], final_priority: Priority, suggested_priority: Optional[Priority], source: str = "GUI") -> None:
    if suggested_priority is None:
        return
    if final_priority == suggested_priority:
        return

    from ml.dataset import append_training_example

    example = {
        "symptoms": features.get("symptoms", ""),
        "age": features.get("age"),
        "temperature": features.get("temperature"),
        "heart_rate": features.get("heart_rate"),
        "sat_o2": features.get("sat_o2"),
        "pain": features.get("pain"),
        "onset_minutes": features.get("onset_minutes"),
        "label": final_priority.value,
        "suggested": suggested_priority.value,
        "source": source,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    append_training_example(example)
    bump_correction_counter(1)


def maybe_auto_retrain() -> Tuple[bool, str]:
    db = load_db()
    settings = db.get("settings", {})
    threshold = int(settings.get("auto_retrain_every_corrections", 10))
    min_examples = int(settings.get("min_examples_to_use_ml", 30))

    corrections = int(db.get("counters", {}).get("corrections_since_train", 0))
    n = dataset_size()

    if corrections < threshold:
        return False, f"Aún no: {corrections}/{threshold} correcciones."
    if n < min_examples:
        return False, f"Dataset insuficiente para ML: {n}/{min_examples} ejemplos."

    return train_from_dataset()


def model_status() -> Dict[str, Any]:
    meta = load_meta()
    return {
        "model_exists": model_exists(),
        "trained_at": meta.get("trained_at"),
        "n_samples": meta.get("n_samples"),
        "classes": meta.get("classes"),
        "dataset_size": dataset_size(),
    }
