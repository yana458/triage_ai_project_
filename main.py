"""TRIAGE AI — Modo consola (CLI).

Permite usar las funciones principales sin interfaz gráfica: alta de pacientes, cola, atención y entrenamiento del modelo."""

from __future__ import annotations

import sys
from datetime import datetime
from typing import Dict, Any, Optional

from core.models import Patient, Priority, make_patient_id, parse_optional_float, parse_optional_int, parse_duration_to_minutes, fmt_hhmmss
from core.storage import ensure_project_structure, add_to_queue, list_queue, list_attended, move_to_attended, delete_model_files, paths
from core.rules import recommended_wait_threshold_min
from ml.model import hybrid_triage, record_correction, maybe_auto_retrain, train_from_dataset, model_status


def prompt(msg: str) -> str:
    return input(msg).strip()


def ask_optional(msg: str) -> Optional[str]:
    s = input(msg).strip()
    return s if s else None


def choose_priority(default: Priority) -> Priority:
    print("\nElige prioridad final (Enter para aceptar sugerida):")
    options = [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]
    for i, p in enumerate(options, start=1):
        print(f"  {i}) {p.emoji} {p.label_es}")
    s = input(f"Selección [1-4] (default: {default.emoji} {default.label_es}): ").strip()
    if not s:
        return default
    try:
        idx = int(s)
        if 1 <= idx <= 4:
            return options[idx - 1]
    except Exception:
        pass
    print("Selección inválida. Se mantiene sugerida.")
    return default


def collect_features() -> Optional[Dict[str, Any]]:
    name = prompt("Nombre o código*: ")
    age = parse_optional_int(prompt("Edad*: "))
    sex = ask_optional("Sexo (F/M, opcional): ")
    symptoms = prompt("Síntomas* (texto libre): ")

    if not name or age is None or not symptoms:
        print("⚠ Faltan campos obligatorios.")
        return None

    temp = parse_optional_float(ask_optional("Temp °C (opcional): ") or "")
    hr = parse_optional_int(ask_optional("FC lpm (opcional): ") or "")
    sat = parse_optional_int(ask_optional("SatO2 % (opcional): ") or "")
    pain = parse_optional_int(ask_optional("Dolor 0-10 (opcional): ") or "")
    onset = parse_duration_to_minutes(ask_optional("Inicio hace (45m/2h/1d, opcional): ") or "")

    return {
        "name_or_code": name,
        "age": age,
        "sex": sex,
        "symptoms": symptoms,
        "temperature": temp,
        "heart_rate": hr,
        "sat_o2": sat,
        "pain": pain,
        "onset_minutes": onset,
    }


def add_patient_flow():
    features = collect_features()
    if not features:
        return

    prio, conf, expl, source = hybrid_triage(features)
    print("\nSugerencia:")
    print(f"  -> {prio.emoji} {prio.label_es}  (origen: {source}, confianza aprox.: {conf:.2f})")
    print("Explicación:")
    for line in expl:
        print("  -", line)

    final_prio = choose_priority(prio)

    patient = Patient(
        patient_id=make_patient_id(),
        name_or_code=features["name_or_code"],
        age=features["age"],
        sex=features.get("sex"),
        symptoms=features["symptoms"],
        temperature=features.get("temperature"),
        heart_rate=features.get("heart_rate"),
        sat_o2=features.get("sat_o2"),
        pain=features.get("pain"),
        onset_minutes=features.get("onset_minutes"),
        suggested_priority=prio.value,
        final_priority=final_prio.value,
        confidence=float(conf),
        explanation=expl,
    )

    record_correction(
        {
            "symptoms": patient.symptoms,
            "age": patient.age,
            "temperature": patient.temperature,
            "heart_rate": patient.heart_rate,
            "sat_o2": patient.sat_o2,
            "pain": patient.pain,
            "onset_minutes": patient.onset_minutes,
        },
        final_prio,
        prio,
        source="CLI",
    )

    add_to_queue(patient)
    ok, msg = maybe_auto_retrain()
    if ok:
        print("✅ Auto-entrenamiento:", msg)

    print(f"\n✅ Añadido a cola: {patient.patient_id} — {final_prio.emoji} {final_prio.label_es}")


def show_queue():
    q = list_queue()
    if not q:
        print("\n(cola vacía)")
        return
    print("\nCola (sin ordenar):")
    now_dt = datetime.now().astimezone()
    for p in q:
        pr = Priority(p.final_priority or p.suggested_priority or Priority.LOW.value)
        wait = p.wait_seconds(now_dt)
        thr = recommended_wait_threshold_min(pr)
        flag = "⚠" if wait >= thr * 60 else " "
        print(f"{flag} {p.patient_id} | {p.name_or_code:<18} | {pr.emoji} {pr.label_es:<12} | espera {fmt_hhmmss(wait)} | umbral {thr}m")


def attend_patient():
    pid = prompt("ID paciente a atender: ").upper()
    if not pid:
        return
    note = ask_optional("Nota/resultado (opcional): ") or ""
    moved = move_to_attended(pid, note=note)
    if moved:
        print("✅ Movido a atendidos.")
    else:
        print("⚠ No encontrado en cola.")


def train_now():
    ok, msg = train_from_dataset()
    print(("✅ " if ok else "⚠ ") + msg)


def show_status():
    st = model_status()
    print("\nEstado IA:")
    print(f"  Dataset: {st.get('dataset_size', 0)} ejemplos")
    print(f"  Modelo: {'sí' if st.get('model_exists') else 'no'}")
    print(f"  Entrenado: {st.get('trained_at') or '—'}")
    print(f"  N muestras: {st.get('n_samples') or '—'}")


def delete_model():
    delete_model_files()
    print("🧹 Modelo eliminado.")


def menu():
    ensure_project_structure()
    print("TRIAGE AI — CLI (offline)")
    print("Herramienta educativa. No sustituye triaje clínico real.\n")

    while True:
        print("\nMenú")
        print("1) Nuevo paciente")
        print("2) Ver cola")
        print("3) Atender paciente")
        print("4) Estado IA")
        print("5) Entrenar modelo ahora")
        print("6) Borrar modelo")
        print("0) Salir")
        opt = input("Opción: ").strip()

        if opt == "1":
            add_patient_flow()
        elif opt == "2":
            show_queue()
        elif opt == "3":
            attend_patient()
        elif opt == "4":
            show_status()
        elif opt == "5":
            train_now()
        elif opt == "6":
            delete_model()
        elif opt == "0":
            print("¡Hasta luego!")
            break
        else:
            print("Opción inválida.")


if __name__ == "__main__":
    menu()
