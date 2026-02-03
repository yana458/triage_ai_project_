"""Reglas simples de triaje.

Contiene reglas defendibles para detectar casos críticos antes de usar el modelo ML."""

from __future__ import annotations

from typing import Dict, Any, List, Optional, Tuple
import re

from .models import Priority


WAIT_THRESHOLDS_MIN = {
    Priority.EMERGENCY: 0,
    Priority.VERY_URGENT: 10,
    Priority.URGENT: 30,
    Priority.LOW: 60,
}

# -----------------------------
# Text utilities
# -----------------------------
_ACCENTS = str.maketrans({
    "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u",
    "à": "a", "è": "e", "ì": "i", "ò": "o", "ù": "u",
    "ä": "a", "ë": "e", "ï": "i", "ö": "o", "ü": "u",
    "ñ": "n", "ç": "c"
})


def norm(text: str) -> str:
    if not text:
        return ""
    return str(text).lower().translate(_ACCENTS)


def has_any(text: str, keywords: List[str]) -> bool:
    t = norm(text)
    return any(k in t for k in keywords)


def extract_flags(symptoms: str) -> Dict[str, bool]:
    t = norm(symptoms)
    return {
        "unconscious": any(k in t for k in ["inconsciente", "no responde", "desmayo", "sin conocimiento"]),
        "cardiac_arrest": any(k in t for k in ["parada cardiorespiratoria", "paro cardiorrespiratorio", "sin pulso", "no respira", "rcp", "reanimacion", "reanimación", "reanimar"]),
        "seizure": any(k in t for k in ["convulsion", "convulsionando", "ataque", "crisis epileptica", "crisis epiléptica"]),
        "dyspnea": any(k in t for k in ["dificultad para respirar", "dificultad respirar", "ahogo", "disnea", "falta de aire", "no puedo respirar"]),
        "chest_pain": any(k in t for k in ["dolor pecho", "opresion pecho", "opresión pecho", "pecho apretado", "dolor toracico", "dolor torácico", "precordial", "retrosternal", "angina", "infarto"]),
        "stroke": any(k in t for k in ["cara torcida", "brazo debil", "brazo débil", "habla rara", "ictus", "derrame"]),
        "ear_pain": ("otitis" in t) or ("otalgia" in t) or ("dolor oido" in t) or ("dolor de oido" in t) or (("oido" in t) and ("dolor" in t)),
        "heavy_bleeding": any(k in t for k in ["hemorragia", "sangrado abundante", "no para de sangrar"]),
        "allergy": any(k in t for k in ["alergia", "anafilaxia", "urticaria", "hinchazon", "hinchazón", "labios hinchados", "lengua hinchada"]),
        "severe_trauma": any(k in t for k in ["accidente", "atropello", "caida fuerte", "caída fuerte", "traumatismo", "fractura abierta"]),
        "pregnancy_bleeding": ("embaraz" in t) and any(k in t for k in ["sangrado", "hemorragia", "dolor intenso"]),
    }


# -----------------------------
# Rules for triage
# -----------------------------
def rule_based_triage(features: Dict[str, Any]) -> Tuple[Optional[Priority], List[str]]:
    """
    Returns:
      - priority if rules decide a *hard* level (usually critical)
      - reasons: list of human explanations
    If it returns None, the hybrid system can continue with ML or heuristics.
    """
    reasons: List[str] = []
    symptoms = features.get("symptoms") or ""
    flags = extract_flags(symptoms)

    age = features.get("age")
    temp = features.get("temperature")
    hr = features.get("heart_rate")
    sat = features.get("sat_o2")
    pain = features.get("pain")

    # ---- EMERGENCY triggers (life-threatening suspicion)
    if flags.get("cardiac_arrest"):
        reasons.append("Texto sugiere parada cardiorrespiratoria / sin pulso / no respira (RCP).")
        return Priority.EMERGENCY, reasons

    if sat is not None and sat <= 89:
        reasons.append(f"SatO2 muy baja (≤ 89%). SatO2={sat}%")
        return Priority.EMERGENCY, reasons

    if hr is not None and (hr >= 150 or hr <= 35):
        reasons.append(f"Frecuencia cardiaca extrema (FC ≥150 o ≤35). FC={hr} lpm")
        return Priority.EMERGENCY, reasons

    if temp is not None and temp >= 41.0:
        reasons.append(f"Temperatura extremadamente alta (≥ 41°C). Temp={temp}°C")
        return Priority.EMERGENCY, reasons

    if flags["unconscious"]:
        reasons.append("Síntoma crítico: alteración de consciencia (p.ej. inconsciente / no responde).")
        return Priority.EMERGENCY, reasons

    if flags["seizure"]:
        reasons.append("Síntoma crítico: convulsiones / crisis.")
        return Priority.EMERGENCY, reasons

    if flags["stroke"]:
        reasons.append("Síntomas compatibles con ictus (asimetría facial / debilidad / habla alterada). Requiere valoración rápida.")
        return Priority.VERY_URGENT, reasons

    if flags["dyspnea"]:
        # La disnea necesita valoración rápida, pero reservamos "Emergencia" para situaciones extremas
        # (parada, inconsciencia, SatO2 muy baja, etc.).
        if sat is None:
            reasons.append("Dificultad respiratoria sin SatO2 disponible: requiere valoración rápida.")
            return Priority.VERY_URGENT, reasons
        if sat <= 92:
            reasons.append(f"Dificultad respiratoria con SatO2 baja (≤ 92%). SatO2={sat}%")
            return Priority.VERY_URGENT, reasons

    if flags["heavy_bleeding"]:
        reasons.append("Sangrado abundante / hemorragia.")
        return Priority.EMERGENCY, reasons

    if flags["allergy"] and flags["dyspnea"]:
        reasons.append("Reacción alérgica con dificultad respiratoria (riesgo de anafilaxia).")
        return Priority.EMERGENCY, reasons

    # ---- VERY URGENT triggers (high risk / need rapid evaluation)
    if sat is not None and 90 <= sat <= 92:
        reasons.append(f"SatO2 baja (90–92%). SatO2={sat}%")
        return Priority.VERY_URGENT, reasons

    if hr is not None and (131 <= hr <= 149 or 36 <= hr <= 40):
        reasons.append(f"Frecuencia cardiaca muy alterada (131–149 o 36–40). FC={hr} lpm")
        return Priority.VERY_URGENT, reasons

    if temp is not None and 39.5 <= temp < 41.0:
        reasons.append(f"Fiebre muy alta (≥ 39.5°C). Temp={temp}°C")
        return Priority.VERY_URGENT, reasons

    if flags["chest_pain"]:
        # Chest pain is a high-risk symptom; keep it very urgent unless already emergency.
        reasons.append("Dolor/opresión en el pecho: requiere valoración rápida.")
        return Priority.VERY_URGENT, reasons

    if flags["pregnancy_bleeding"]:
        reasons.append("Embarazo con dolor/sangrado: requiere valoración rápida.")
        return Priority.VERY_URGENT, reasons

    if flags["severe_trauma"]:
        reasons.append("Traumatismo importante / accidente: requiere valoración prioritaria.")
        return Priority.VERY_URGENT, reasons

    # No hard rule match
    return None, reasons


def heuristic_triage(features: Dict[str, Any]) -> Tuple[Priority, List[str]]:
    """
    Fallback when ML is not available or dataset is too small.
    Produces an explainable heuristic score.
    """
    reasons: List[str] = []
    symptoms = features.get("symptoms") or ""
    flags = extract_flags(symptoms)

    age = features.get("age")
    temp = features.get("temperature")
    hr = features.get("heart_rate")
    sat = features.get("sat_o2")
    pain = features.get("pain")
    onset_min = features.get("onset_minutes")

    score = 0.0

    # Respiratory indicators
    if flags["dyspnea"]:
        score += 3
        reasons.append("Dificultad respiratoria referida.")
    if sat is not None:
        if sat <= 92:
            score += 3
            reasons.append(f"SatO2 baja ({sat}%).")
        elif sat <= 94:
            score += 1
            reasons.append(f"SatO2 ligeramente baja ({sat}%).")

    # Temperature
    if temp is not None:
        if temp >= 39.5:
            score += 3
            reasons.append(f"Fiebre muy alta ({temp}°C).")
        elif temp >= 38.5:
            score += 2
            reasons.append(f"Fiebre alta ({temp}°C).")
        elif temp >= 37.8:
            score += 1
            reasons.append(f"Febrícula ({temp}°C).")

    # Heart rate
    if hr is not None:
        if hr >= 130 or hr <= 45:
            score += 3
            reasons.append(f"FC muy alterada ({hr} lpm).")
        elif hr >= 110:
            score += 2
            reasons.append(f"Taquicardia ({hr} lpm).")

    # Pain
    if pain is not None:
        if pain >= 8:
            score += 2
            reasons.append(f"Dolor alto ({pain}/10).")
        elif pain >= 5:
            score += 1
            reasons.append(f"Dolor moderado ({pain}/10).")


    # Context adjustment: ear pain is often low priority if there are no red flags
    if flags.get("ear_pain") and not (flags.get("dyspnea") or flags.get("chest_pain") or flags.get("stroke") or flags.get("heavy_bleeding") or flags.get("severe_trauma") or flags.get("seizure") or flags.get("unconscious") or flags.get("cardiac_arrest")):
        if (temp is None or temp < 38.5) and (sat is None or sat >= 95) and (hr is None or hr < 110):
            score -= 2
            reasons.append("Cuadro compatible con dolor de oído/otitis sin signos de gravedad: baja prioridad.")

    # Age extremes can increase caution
    if age is not None and (age <= 2 or age >= 75):
        score += 1
        reasons.append("Edad de mayor vulnerabilidad (≤2 o ≥75).")

    # Recent onset + concerning symptoms -> more priority
    if onset_min is not None and onset_min <= 60 and (flags["chest_pain"] or flags["dyspnea"]):
        score += 1
        reasons.append("Inicio reciente con síntoma potencialmente relevante.")

    # Map score to priority
    if score >= 6:
        return Priority.VERY_URGENT, reasons
    if score >= 3:
        return Priority.URGENT, reasons
    return Priority.LOW, reasons


def recommended_wait_threshold_min(priority: Priority) -> int:
    return WAIT_THRESHOLDS_MIN.get(priority, 60)
