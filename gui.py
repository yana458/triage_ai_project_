"""TRIAGE AI — Interfaz gráfica (CustomTkinter).

Esta capa se encarga del flujo de usuario: registrar, clasificar, gestionar cola y generar gráficas.
La lógica clínica/IA está en core/ y ml/."""

from __future__ import annotations

import threading
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List

import tkinter as tk
from tkinter import messagebox

from PIL import Image
import customtkinter as ctk

from core.models import Patient, Priority, make_patient_id, parse_optional_float, parse_optional_int, parse_duration_to_minutes, fmt_hhmmss
from core.storage import (
    ensure_project_structure, load_db, save_db,
    add_to_queue, list_queue, list_attended, move_to_attended,
    set_setting, get_setting, update_patient,
    delete_model_files, paths
)
from core.rules import recommended_wait_threshold_min
from ml.model import hybrid_triage, record_correction, maybe_auto_retrain, train_from_dataset, model_status


# -----------------------------
# UI theme (Lavender light)
# -----------------------------
LAV_BG = "#F7F2FF"       # very light lavender
LAV_PANEL = "#FFFFFF"
LAV_ACCENT = "#A78BFA"   # lavender
LAV_ACCENT_2 = "#7C3AED" # deeper purple
TEXT_MAIN = "#1F1B2E"
TEXT_MUTED = "#5B556B"



ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
def today_str_local() -> str:
    return datetime.now().astimezone().date().isoformat()


def short_time_local(iso: str) -> str:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone()
    return dt.strftime("%H:%M")


class TriageApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ensure_project_structure()

        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")  # we'll override colors manually

        self.title("TRIAGE AI — Asistente de Triaje (offline)")
        self.geometry("1180x720")
        self.minsize(1040, 640)

        # Brand assets (logo/icon)
        self._logo_img = None
        if LOGO_PATH.exists():
            try:
                self._logo_img = tk.PhotoImage(file=str(LOGO_PATH))
                # Window icon (PNG supported on Tk 8.6+)
                self.iconphoto(False, self._logo_img)
            except Exception:
                self._logo_img = None


        # State
        self.last_suggestion: Optional[Dict[str, Any]] = None
        self.queue_rows: Dict[str, Dict[str, Any]] = {}  # patient_id -> widgets/data
        self.sort_mode = get_setting("sort_mode", "PRIORITY")


        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Main layout
        self.main = ctk.CTkFrame(self, fg_color=LAV_BG, corner_radius=0)
        self.main.grid(row=0, column=0, sticky="nsew")
        self.main.grid_columnconfigure(0, weight=1)
        self.main.grid_rowconfigure(1, weight=1)

        self._build_header()
        self._build_tabs()

        # Periodic refresh
        self.after(1000, self._tick_wait_timers)

    
    def _build_header(self):
        header = ctk.CTkFrame(self.main, fg_color=LAV_BG, corner_radius=0)
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 8))
        header.grid_columnconfigure(1, weight=1)

        # Brand block (logo + title)
        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, rowspan=2, sticky="w")

        if self._logo_img is not None:
            logo = tk.Label(brand, image=self._logo_img, bg=LAV_BG)
            logo.grid(row=0, column=0, rowspan=2, padx=(0, 10))

        title = ctk.CTkLabel(brand, text="TRIAGE AI", font=ctk.CTkFont(size=22, weight="bold"), text_color=TEXT_MAIN)
        title.grid(row=0, column=1, sticky="w")

        subtitle = ctk.CTkLabel(
            brand,
            text="Asistente educativo de triaje (reglas + IA offline). No sustituye triaje real.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED
        )
        subtitle.grid(row=1, column=1, sticky="w", pady=(2, 0))

        # Status pill (looks like a real app)
        pill = ctk.CTkFrame(header, fg_color=LAV_PANEL, corner_radius=18)
        pill.grid(row=0, column=2, rowspan=2, sticky="e")

        pill.grid_columnconfigure(0, weight=1)
        self.status_label = ctk.CTkLabel(pill, text="", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_MAIN)
        self.status_label.grid(row=0, column=0, sticky="e", padx=14, pady=(10, 2))

        self.model_label = ctk.CTkLabel(pill, text="", font=ctk.CTkFont(size=11), text_color=TEXT_MUTED)
        self.model_label.grid(row=1, column=0, sticky="e", padx=14, pady=(0, 10))

        self._refresh_status()

    def _build_tabs(self):
        self.tabs = ctk.CTkTabview(self.main, fg_color=LAV_BG)
        self.tabs.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))

        self.tab_new = self.tabs.add("Nuevo paciente")
        self.tab_queue = self.tabs.add("Cola")
        self.tab_stats = self.tabs.add("Historial/Estadísticas")
        self.tab_settings = self.tabs.add("Ajustes/Entrenamiento")

        self._build_tab_new()
        self._build_tab_queue()
        self._build_tab_stats()
        self._build_tab_settings()

    # -------------------------
    # Tab: Nuevo paciente
    # -------------------------
    
    def _build_tab_new(self):
        t = self.tab_new
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(0, weight=1)

        container = ctk.CTkFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        container.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        container.grid_columnconfigure(0, weight=3)
        container.grid_columnconfigure(1, weight=2)
        container.grid_rowconfigure(1, weight=1)

        # Legend bar (the 4 mandatory colors)
        legend = ctk.CTkFrame(container, fg_color=LAV_BG, corner_radius=16)
        legend.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(16, 10))
        legend.grid_columnconfigure((0, 1, 2, 3), weight=1)

        def chip(parent, col, pr: Priority):
            lbl = ctk.CTkLabel(
                parent,
                text=f"{pr.emoji} {pr.label_es}",
                fg_color=pr.color_hex,
                text_color="white",
                corner_radius=12,
                height=28
            )
            lbl.grid(row=0, column=col, padx=6, pady=8, sticky="ew")

        chip(legend, 0, Priority.EMERGENCY)
        chip(legend, 1, Priority.VERY_URGENT)
        chip(legend, 2, Priority.URGENT)
        chip(legend, 3, Priority.LOW)

        # Left: form
        form = ctk.CTkFrame(container, fg_color=LAV_PANEL)
        form.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=(0, 16))
        form.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(form, text="Nuevo paciente", font=ctk.CTkFont(size=16, weight="bold"), text_color=TEXT_MAIN)\
            .grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        self.e_name = ctk.CTkEntry(form, placeholder_text="Nombre o código (p.ej. 'Juan García' o 'P-102')")
        self.e_name.grid(row=1, column=1, sticky="ew", pady=6)
        ctk.CTkLabel(form, text="Nombre/código*", text_color=TEXT_MUTED).grid(row=1, column=0, sticky="w")

        self.e_age = ctk.CTkEntry(form, placeholder_text="Edad (número)")
        self.e_age.grid(row=2, column=1, sticky="ew", pady=6)
        ctk.CTkLabel(form, text="Edad*", text_color=TEXT_MUTED).grid(row=2, column=0, sticky="w")

        self.sex_var = tk.StringVar(value="(opcional)")
        self.sex_menu = ctk.CTkOptionMenu(form, values=["(opcional)", "F", "M"], variable=self.sex_var)
        self.sex_menu.grid(row=3, column=1, sticky="ew", pady=6)
        ctk.CTkLabel(form, text="Sexo", text_color=TEXT_MUTED).grid(row=3, column=0, sticky="w")

        ctk.CTkLabel(form, text="Síntomas*", text_color=TEXT_MUTED).grid(row=4, column=0, sticky="nw", pady=(6, 0))
        self.t_symptoms = ctk.CTkTextbox(form, height=120)
        self.t_symptoms.grid(row=4, column=1, sticky="ew", pady=(6, 0))


        # Vitals
        vit = ctk.CTkFrame(form, fg_color=LAV_BG, corner_radius=14)
        vit.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(14, 6))
        vit.grid_columnconfigure((1, 3), weight=1)

        ctk.CTkLabel(vit, text="Constantes (opcionales)", font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_MAIN)\
            .grid(row=0, column=0, columnspan=4, sticky="w", padx=10, pady=(10, 6))

        self.e_temp = ctk.CTkEntry(vit, placeholder_text="°C (p.ej. 38.7)")
        self.e_hr = ctk.CTkEntry(vit, placeholder_text="lpm (p.ej. 112)")
        self.e_sat = ctk.CTkEntry(vit, placeholder_text="% (p.ej. 94)")
        self.e_pain = ctk.CTkEntry(vit, placeholder_text="0-10")
        self.e_onset = ctk.CTkEntry(vit, placeholder_text="p.ej. 45m / 2h / 1d")

        ctk.CTkLabel(vit, text="Temp", text_color=TEXT_MUTED).grid(row=1, column=0, sticky="w", padx=10, pady=6)
        self.e_temp.grid(row=1, column=1, sticky="ew", padx=10, pady=6)

        ctk.CTkLabel(vit, text="FC", text_color=TEXT_MUTED).grid(row=1, column=2, sticky="w", padx=10, pady=6)
        self.e_hr.grid(row=1, column=3, sticky="ew", padx=10, pady=6)

        ctk.CTkLabel(vit, text="SatO2", text_color=TEXT_MUTED).grid(row=2, column=0, sticky="w", padx=10, pady=6)
        self.e_sat.grid(row=2, column=1, sticky="ew", padx=10, pady=6)

        ctk.CTkLabel(vit, text="Dolor", text_color=TEXT_MUTED).grid(row=2, column=2, sticky="w", padx=10, pady=6)
        self.e_pain.grid(row=2, column=3, sticky="ew", padx=10, pady=6)

        ctk.CTkLabel(vit, text="Inicio", text_color=TEXT_MUTED).grid(row=3, column=0, sticky="w", padx=10, pady=(6, 10))
        self.e_onset.grid(row=3, column=1, sticky="ew", padx=10, pady=(6, 10))

        # Buttons
        btns = ctk.CTkFrame(form, fg_color="transparent")
        btns.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        btns.grid_columnconfigure(0, weight=1)
        btns.grid_columnconfigure(1, weight=1)

        self.btn_analyze = ctk.CTkButton(btns, text="Analizar (reglas + IA)", fg_color=LAV_ACCENT, hover_color=LAV_ACCENT_2, command=self.on_analyze)
        self.btn_analyze.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.btn_add = ctk.CTkButton(btns, text="Añadir a cola", fg_color="#2DD4BF", hover_color="#14B8A6", command=self.on_add_to_queue)
        self.btn_add.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        # Right: suggestion panel
        right = ctk.CTkFrame(container, fg_color=LAV_BG, corner_radius=18)
        right.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=(0, 16))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(8, weight=1)

        ctk.CTkLabel(right, text="Sugerencia de prioridad", font=ctk.CTkFont(size=16, weight="bold"), text_color=TEXT_MAIN)\
            .grid(row=0, column=0, sticky="w", padx=12, pady=(12, 6))

        self.suggestion_badge = ctk.CTkLabel(right, text="—", font=ctk.CTkFont(size=18, weight="bold"), text_color=TEXT_MAIN)
        self.suggestion_badge.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 6))

        self.suggestion_meta = ctk.CTkLabel(right, text="Pulsa “Analizar” para obtener sugerencia.", text_color=TEXT_MUTED, justify="left", wraplength=420)
        self.suggestion_meta.grid(row=2, column=0, sticky="w", padx=12, pady=(0, 10))

        ctk.CTkLabel(right, text="Corrección (si procede)", font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_MAIN)\
            .grid(row=3, column=0, sticky="w", padx=12, pady=(6, 6))

        self.override_var = tk.StringVar(value="(sin sugerencia)")
        self.override_menu = ctk.CTkOptionMenu(
            right,
            values=["(sin sugerencia)"] + [f"{p.emoji} {p.label_es}" for p in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]],
            variable=self.override_var
        )
        self.override_menu.grid(row=4, column=0, sticky="ew", padx=12, pady=(0, 10))
        actions = ctk.CTkFrame(right, fg_color="transparent")
        actions.grid(row=5, column=0, sticky="ew", padx=12, pady=(0, 6))
        actions.grid_columnconfigure(0, weight=1)

        self.btn_go_queue = ctk.CTkButton(actions, text="Ver cola", fg_color="#E5E7EB", text_color=TEXT_MAIN, hover_color="#D1D5DB",
                                          command=lambda: self.tabs.set("Cola"))
        self.btn_go_queue.grid(row=0, column=0, sticky="ew", padx=(6, 0))

        ctk.CTkLabel(right, text="Explicación", font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_MAIN)\
            .grid(row=6, column=0, sticky="w", padx=12, pady=(10, 6))

        self.t_explain = ctk.CTkTextbox(right, height=220)
        self.t_explain.grid(row=8, column=0, sticky="nsew", padx=12, pady=(0, 12))

        # Small hint
        hint = ctk.CTkLabel(right, text="Tip: si corriges el nivel, se guarda como ejemplo para entrenar la IA automáticamente.",
                            text_color=TEXT_MUTED, wraplength=420, justify="left")
        hint.grid(row=7, column=0, sticky="w", padx=12, pady=(0, 6))

        self._set_suggestion_ui(None)

    def _read_form_features(self) -> Optional[Dict[str, Any]]:
        name = self.e_name.get().strip()
        age = parse_optional_int(self.e_age.get())
        symptoms = self.t_symptoms.get("1.0", "end").strip()

        if not name:
            messagebox.showwarning("Validación", "El campo Nombre/código es obligatorio.")
            return None
        if age is None or age < 0 or age > 120:
            messagebox.showwarning("Validación", "Introduce una edad válida (0–120).")
            return None
        if not symptoms or len(symptoms) < 3:
            messagebox.showwarning("Validación", "Describe los síntomas (texto libre).")
            return None

        sex = self.sex_var.get()
        if sex == "(opcional)":
            sex = None

        temp = parse_optional_float(self.e_temp.get())
        hr = parse_optional_int(self.e_hr.get())
        sat = parse_optional_int(self.e_sat.get())
        pain = parse_optional_int(self.e_pain.get())
        onset = parse_duration_to_minutes(self.e_onset.get())

        if pain is not None and (pain < 0 or pain > 10):
            messagebox.showwarning("Validación", "Dolor debe estar entre 0 y 10.")
            return None
        if sat is not None and (sat < 50 or sat > 100):
            messagebox.showwarning("Validación", "SatO2 debe estar entre 50 y 100.")
            return None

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

    def on_analyze(self):
        features = self._read_form_features()
        if not features:
            return

        prio, conf, expl, source = hybrid_triage(features)
        self.last_suggestion = {
            "features": features,
            "priority": prio,
            "confidence": conf,
            "explanation": expl,
            "source": source,
        }
        self._set_suggestion_ui(self.last_suggestion)

    def _set_suggestion_ui(self, suggestion: Optional[Dict[str, Any]]):
        if not suggestion:
            self.suggestion_badge.configure(text="—", fg_color="transparent")
            self.suggestion_meta.configure(text="Pulsa “Analizar” para obtener sugerencia.")
            self.override_var.set("(sin sugerencia)")
            self.t_explain.delete("1.0", "end")
            self.t_explain.insert("1.0", "La explicación aparecerá aquí.")
            return

        prio: Priority = suggestion["priority"]
        conf: float = suggestion["confidence"]
        source: str = suggestion["source"]
        badge = f"{prio.emoji} {prio.label_es}"
        self.suggestion_badge.configure(text=badge, fg_color=prio.color_hex, text_color="white")

        self.suggestion_meta.configure(text=f"Origen: {source} • Confianza aprox.: {conf:.2f}")
        self.override_var.set(badge)

        self.t_explain.delete("1.0", "end")
        self.t_explain.insert("1.0", "\n".join(f"• {x}" for x in suggestion["explanation"]))

    def _priority_from_override(self) -> Optional[Priority]:
        v = self.override_var.get()
        if not v or v == "(sin sugerencia)":
            return None
        # Format: "🟥 Emergencia"
        for pr in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]:
            if pr.label_es in v:
                return pr
        return None

    def on_add_to_queue(self):
        # Analyze automatically if missing
        if not self.last_suggestion:
            self.on_analyze()
            if not self.last_suggestion:
                return

        features = self.last_suggestion["features"]
        suggested_prio: Priority = self.last_suggestion["priority"]
        conf: float = self.last_suggestion["confidence"]
        expl: List[str] = self.last_suggestion["explanation"]

        final_prio = self._priority_from_override() or suggested_prio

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
            suggested_priority=suggested_prio.value,
            final_priority=final_prio.value,
            confidence=float(conf),
            explanation=expl,
        )

        # If corrected, store training example
        record_correction(features, final_prio, suggested_prio, source="GUI")

        add_to_queue(patient)
        self._refresh_status()
        self._rebuild_queue_view()

        # Maybe retrain in background (won't block UI)
        self._maybe_train_async()

        messagebox.showinfo("Cola", f"Paciente añadido a cola.\nNivel: {final_prio.emoji} {final_prio.label_es}")

        # Reset form lightly
        self._clear_form()

    def _clear_form(self):
        self.e_name.delete(0, "end")
        self.e_age.delete(0, "end")
        self.sex_var.set("(opcional)")
        self.t_symptoms.delete("1.0", "end")
        for e in [self.e_temp, self.e_hr, self.e_sat, self.e_pain, self.e_onset]:
            e.delete(0, "end")
        self.last_suggestion = None
        self._set_suggestion_ui(None)

    # -------------------------
    # Tab: Cola
    # -------------------------
    def _build_tab_queue(self):
        t = self.tab_queue
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        top.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        top.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(top, text="Cola de espera", font=ctk.CTkFont(size=16, weight="bold"), text_color=TEXT_MAIN).grid(row=0, column=0, sticky="w", padx=12, pady=10)

        sort_frame = ctk.CTkFrame(top, fg_color="transparent")
        sort_frame.grid(row=0, column=1, sticky="e", padx=12, pady=10)

        self.sort_var = tk.StringVar(value=self.sort_mode)
        rb1 = ctk.CTkRadioButton(sort_frame, text="Orden: Prioridad", variable=self.sort_var, value="PRIORITY", command=self.on_sort_change)
        rb2 = ctk.CTkRadioButton(sort_frame, text="Orden: Mayor espera", variable=self.sort_var, value="WAIT", command=self.on_sort_change)
        rb1.grid(row=0, column=0, padx=8)
        rb2.grid(row=0, column=1, padx=8)

        self.queue_container = ctk.CTkScrollableFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        self.queue_container.grid(row=1, column=0, sticky="nsew", padx=10, pady=(6, 10))
        self.queue_container.grid_columnconfigure(0, weight=1)

        self._rebuild_queue_view()

    def on_sort_change(self):
        self.sort_mode = self.sort_var.get()
        set_setting("sort_mode", self.sort_mode)
        self._rebuild_queue_view()

    def _sorted_queue(self) -> List[Patient]:
        q = list_queue()
        now = datetime.now().astimezone()

        def key_priority(p: Patient):
            pr = Priority(p.final_priority or p.suggested_priority or Priority.LOW.value)
            return (pr.rank, p.created_datetime())

        def key_wait(p: Patient):
            return (-p.wait_seconds(datetime.now().astimezone()), Priority(p.final_priority or p.suggested_priority or Priority.LOW.value).rank)

        if self.sort_mode == "WAIT":
            q.sort(key=key_wait)
        else:
            q.sort(key=key_priority)
        return q

    def _rebuild_queue_view(self):
        # Clear
        for w in self.queue_container.winfo_children():
            w.destroy()
        self.queue_rows.clear()

        q = self._sorted_queue()
        if not q:
            ctk.CTkLabel(self.queue_container, text="No hay pacientes en cola.", text_color=TEXT_MUTED).grid(row=0, column=0, sticky="w", padx=12, pady=12)
            return

        for i, p in enumerate(q):
            row = self._create_queue_row(self.queue_container, p)
            row.grid(row=i, column=0, sticky="ew", padx=12, pady=8)

        self._tick_wait_timers(update_only=True)

    def _create_queue_row(self, parent, patient: Patient) -> ctk.CTkFrame:
        pr = Priority(patient.final_priority or patient.suggested_priority or Priority.LOW.value)

        row = ctk.CTkFrame(parent, fg_color="#FBFAFF", corner_radius=16)
        row.grid_columnconfigure(2, weight=1)

        badge = ctk.CTkLabel(row, text=f"{pr.emoji}", width=34, height=28, fg_color=pr.color_hex, text_color="white", corner_radius=8)
        badge.grid(row=0, column=0, rowspan=2, padx=10, pady=10, sticky="n")

        name = ctk.CTkLabel(row, text=f"{patient.name_or_code}  ({patient.patient_id})", font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_MAIN)
        name.grid(row=0, column=1, sticky="w", padx=(0, 10), pady=(10, 2))

        meta = ctk.CTkLabel(row, text=f"{pr.label_es} • Entrada: {short_time_local(patient.created_at)}", text_color=TEXT_MUTED)
        meta.grid(row=1, column=1, sticky="w", padx=(0, 10), pady=(0, 10))

        wait_lbl = ctk.CTkLabel(row, text="00:00", font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_MAIN)
        wait_lbl.grid(row=0, column=2, sticky="e", padx=10, pady=(10, 0))

        thresh_lbl = ctk.CTkLabel(row, text="", text_color=TEXT_MUTED)
        thresh_lbl.grid(row=1, column=2, sticky="e", padx=10, pady=(0, 10))

        snippet = (patient.symptoms or "").strip().replace("\n", " ")
        if len(snippet) > 100:
            snippet = snippet[:100] + "…"
        snip_lbl = ctk.CTkLabel(row, text=snippet, text_color=TEXT_MUTED, justify="left")
        snip_lbl.grid(row=0, column=3, rowspan=2, sticky="w", padx=(0, 10), pady=10)

        btn_frame = ctk.CTkFrame(row, fg_color="transparent")
        btn_frame.grid(row=0, column=4, rowspan=2, sticky="e", padx=10, pady=10)

        btn_attend = ctk.CTkButton(btn_frame, text="Atender", width=90, fg_color="#22C55E", hover_color="#16A34A",
                                   command=lambda pid=patient.patient_id: self.on_attend(pid))
        btn_attend.grid(row=0, column=0, padx=6)

        btn_edit = ctk.CTkButton(btn_frame, text="Editar nivel", width=100, fg_color=LAV_ACCENT, hover_color=LAV_ACCENT_2,
                                 command=lambda p=patient: self.on_edit_priority(p))
        btn_edit.grid(row=0, column=1, padx=6)

        # store refs for timer updates
        self.queue_rows[patient.patient_id] = {
            "patient": patient,
            "row": row,
            "wait_lbl": wait_lbl,
            "thresh_lbl": thresh_lbl,
            "badge": badge,
            "meta": meta,
        }
        return row

    def on_attend(self, patient_id: str):
        # Ask for note
        note = simple_text_dialog(self, "Atender paciente", "Añade una nota/resultado (opcional):")
        if note is None:
            return
        moved = move_to_attended(patient_id, note=note.strip())
        if not moved:
            messagebox.showwarning("Atender", "No se encontró el paciente en cola.")
            return
        self._refresh_status()
        self._rebuild_queue_view()
        self._refresh_stats_view()
        messagebox.showinfo("Atender", "Paciente movido a atendidos.")

    def on_edit_priority(self, patient: Patient):
        # Small popup to change final priority (correction)
        initial = Priority(patient.final_priority or patient.suggested_priority or Priority.LOW.value)
        choice = simple_choice_dialog(
            self,
            "Editar prioridad",
            f"Paciente: {patient.name_or_code} ({patient.patient_id})\nNivel actual: {initial.emoji} {initial.label_es}\n\nSelecciona nuevo nivel:",
            [f"{p.emoji} {p.label_es}" for p in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]],
            default=f"{initial.emoji} {initial.label_es}"
        )
        if not choice:
            return
        new_prio = None
        for p in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]:
            if p.label_es in choice:
                new_prio = p
                break
        if not new_prio:
            return

        old = Priority(patient.final_priority or patient.suggested_priority or Priority.LOW.value)
        patient.final_priority = new_prio.value
        update_patient(patient)

        # Learning: if changed, store example
        features = {
            "symptoms": patient.symptoms,
            "age": patient.age,
            "temperature": patient.temperature,
            "heart_rate": patient.heart_rate,
            "sat_o2": patient.sat_o2,
            "pain": patient.pain,
            "onset_minutes": patient.onset_minutes,
        }
        record_correction(features, new_prio, old, source="QUEUE_EDIT")
        self._maybe_train_async()

        self._rebuild_queue_view()
        self._refresh_status()

    def _tick_wait_timers(self, update_only: bool = False):
        """
        Updates wait time label + alert highlighting.
        Runs every second via after().
        """
        q = self._sorted_queue()
        now_dt = datetime.now().astimezone()

        # if queue changed (added/removed), rebuild
        if not update_only:
            current_ids = set(self.queue_rows.keys())
            actual_ids = set(p.patient_id for p in q)
            if current_ids != actual_ids:
                self._rebuild_queue_view()
                self.after(1000, self._tick_wait_timers)
                return

        for p in q:
            pr = Priority(p.final_priority or p.suggested_priority or Priority.LOW.value)
            wait_s = p.wait_seconds(now_dt)
            threshold_min = recommended_wait_threshold_min(pr)
            exceeded = wait_s >= threshold_min * 60 if threshold_min >= 0 else False

            row_info = self.queue_rows.get(p.patient_id)
            if not row_info:
                continue

            row_info["wait_lbl"].configure(text=fmt_hhmmss(wait_s))
            row_info["thresh_lbl"].configure(text=f"Umbral: {threshold_min} min")

            # Resaltar cuando se supera el umbral
            if exceeded:
                # Alert highlight depends on the patient's priority (looks clearer than one generic red)
                alert_bg = {
                    Priority.EMERGENCY: "#FFE1E1",
                    Priority.VERY_URGENT: "#FFF0E6",
                    Priority.URGENT: "#FFFBE6",
                    Priority.LOW: "#E9FFF1",
                }.get(pr, "#FFE9E9")
                row_info["row"].configure(fg_color=alert_bg)
                if pr == Priority.EMERGENCY:
                    row_info["thresh_lbl"].configure(text="⚠ Atención inmediata (umbral 0 min)")
                else:
                    row_info["thresh_lbl"].configure(text=f"⚠ Superado (> {threshold_min} min)")
            else:
                row_info["row"].configure(fg_color="#FBFAFF")

        self.after(1000, self._tick_wait_timers)
    def _build_tab_stats(self):
        t = self.tab_stats
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        top.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        top.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(top, text="Gráficas del día", font=ctk.CTkFont(size=16, weight="bold"), text_color=TEXT_MAIN).grid(row=0, column=0, sticky="w", padx=12, pady=10)

        day_frame = ctk.CTkFrame(top, fg_color="transparent")
        day_frame.grid(row=0, column=1, sticky="e", padx=12, pady=10)

        ctk.CTkLabel(day_frame, text="Día (YYYY-MM-DD):", text_color=TEXT_MUTED).grid(row=0, column=0, padx=(0, 8))
        self.day_var = tk.StringVar(value=today_str_local())
        self.e_day = ctk.CTkEntry(day_frame, textvariable=self.day_var, width=140)
        self.e_day.grid(row=0, column=1)

        btns = ctk.CTkFrame(top, fg_color="transparent")
        btns.grid(row=0, column=2, sticky="e", padx=12, pady=10)

        ctk.CTkButton(btns, text="Actualizar", fg_color=LAV_ACCENT, hover_color=LAV_ACCENT_2, command=self._refresh_stats_view).grid(row=0, column=0, padx=6)
        ctk.CTkButton(btns, text="Generar gráficas (PNG)", fg_color="#F59E0B", hover_color="#D97706", command=self.on_generate_charts).grid(row=0, column=2, padx=6)
        # Chart preview area
        self.chart_frame = ctk.CTkFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        self.chart_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.chart_frame.grid_columnconfigure((0, 1, 2), weight=1)

        self.chart_imgs = [None, None, None]  # keep refs
        self.chart_labels = []
        for i in range(3):
            lbl = ctk.CTkLabel(self.chart_frame, text="(gráfica no generada)", text_color=TEXT_MUTED)
            lbl.grid(row=0, column=i, sticky="ew", padx=12, pady=12)
            self.chart_labels.append(lbl)

        self._refresh_stats_view()
    def _refresh_stats_view(self):
        """Carga (si existen) las gráficas PNG del día indicado y las muestra como vista previa."""
        day = self.day_var.get().strip() or today_str_local()
        out_dir = paths()["outputs_dir"]

        expected = [
            out_dir / f"patients_by_priority_{day}.png",
            out_dir / f"load_by_hour_{day}.png",
            out_dir / f"avg_wait_by_priority_{day}.png",
        ]

        for i, fp in enumerate(expected):
            if not fp.exists():
                self.chart_labels[i].configure(text="(gráfica no generada)", image="")
                continue
            try:
                img = tk.PhotoImage(file=str(fp))
                self.chart_imgs[i] = img
                self.chart_labels[i].configure(image=img, text="")
            except Exception:
                self.chart_labels[i].configure(text=f"Generado: {fp.name}", image="")


    def on_generate_charts(self):
        from reports.charts import generate_charts
        day = self.day_var.get().strip() or today_str_local()
        patients = list_queue() + list_attended()
        out_dir = paths()["outputs_dir"]
        created = generate_charts(patients, day, out_dir)

        # Show previews (tk PhotoImage supports PNG in Tk 8.6+)
        keys = ["patients_by_priority", "load_by_hour", "avg_wait_by_priority"]
        for i, k in enumerate(keys):
            fp = created.get(k)
            if not fp or not fp.exists():
                self.chart_labels[i].configure(text="(no generado)")
                continue
            try:
                img = tk.PhotoImage(file=str(fp))
                self.chart_imgs[i] = img
                self.chart_labels[i].configure(image=img, text="")
            except Exception:
                self.chart_labels[i].configure(text=f"Generado: {fp.name}")

        messagebox.showinfo("Gráficas", f"Gráficas guardadas en:\n{paths()['outputs_dir']}")

    # -------------------------
    # Tab: Settings / Training
    # -------------------------
    def _build_tab_settings(self):
        t = self.tab_settings
        t.grid_columnconfigure(0, weight=1)

        card = ctk.CTkFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        card.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(card, text="Entrenamiento y ajustes", font=ctk.CTkFont(size=16, weight="bold"), text_color=TEXT_MAIN)\
            .grid(row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(16, 8))

        self.lbl_model = ctk.CTkLabel(card, text="", text_color=TEXT_MUTED, justify="left")
        self.lbl_model.grid(row=1, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 12))

        # Settings controls
        ctk.CTkLabel(card, text="Auto reentrenar cada (correcciones):", text_color=TEXT_MUTED).grid(row=2, column=0, sticky="w", padx=16, pady=6)
        self.e_auto = ctk.CTkEntry(card)
        self.e_auto.grid(row=2, column=1, sticky="ew", padx=16, pady=6)
        self.e_auto.insert(0, str(get_setting("auto_retrain_every_corrections", 10)))

        ctk.CTkLabel(card, text="Mínimo ejemplos para usar IA:", text_color=TEXT_MUTED).grid(row=3, column=0, sticky="w", padx=16, pady=6)
        self.e_min = ctk.CTkEntry(card)
        self.e_min.grid(row=3, column=1, sticky="ew", padx=16, pady=6)
        self.e_min.insert(0, str(get_setting("min_examples_to_use_ml", 30)))
        # (Opciones adicionales eliminadas para simplificar)


        btns = ctk.CTkFrame(card, fg_color="transparent")
        btns.grid(row=8, column=0, columnspan=2, sticky="ew", padx=16, pady=16)
        btns.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkButton(btns, text="Guardar ajustes", fg_color=LAV_ACCENT, hover_color=LAV_ACCENT_2, command=self.on_settings_save).grid(row=0, column=0, sticky="ew", padx=6)
        ctk.CTkButton(btns, text="Reentrenar ahora", fg_color="#F59E0B", hover_color="#D97706", command=self.on_train_now).grid(row=0, column=1, sticky="ew", padx=6)
        ctk.CTkButton(btns, text="Borrar modelo", fg_color="#EF4444", hover_color="#DC2626", command=self.on_delete_model).grid(row=0, column=2, sticky="ew", padx=6)

        self._refresh_model_status_label()
    def on_settings_save(self):
        try:
            auto = int(self.e_auto.get().strip())
            mn = int(self.e_min.get().strip())
            if auto < 1:
                auto = 1
            if mn < 10:
                mn = 10
        except Exception:
            messagebox.showwarning("Ajustes", "Revisa los valores numéricos.")
            return

        set_setting("auto_retrain_every_corrections", auto)
        set_setting("min_examples_to_use_ml", mn)

        self._refresh_model_status_label()
        self._refresh_status()
        messagebox.showinfo("Ajustes", "Ajustes guardados.")


    def on_train_now(self):
        def work():
            ok, msg = train_from_dataset()
            self.after(0, lambda: messagebox.showinfo("Entrenamiento", msg if ok else f"No entrenado: {msg}"))
            self.after(0, self._refresh_model_status_label)
            self.after(0, self._refresh_status)
        threading.Thread(target=work, daemon=True).start()

    def on_delete_model(self):
        if not messagebox.askyesno("Borrar modelo", "¿Seguro? Se eliminará model.pkl y meta."):
            return
        delete_model_files()
        self._refresh_model_status_label()
        self._refresh_status()
        messagebox.showinfo("Modelo", "Modelo eliminado. La app volverá a usar heurísticas/reglas hasta reentrenar.")

    def _refresh_model_status_label(self):
        st = model_status()
        txt = [
            f"Dataset: {st.get('dataset_size', 0)} ejemplos",
            f"Modelo: {'✅' if st.get('model_exists') else '❌'}",
            f"Entrenado: {st.get('trained_at') or '—'}",
            f"N muestras entrenamiento: {st.get('n_samples') or '—'}",
        ]
        self.lbl_model.configure(text="\n".join(txt))

    # -------------------------
    # Helpers
    # -------------------------
    def _refresh_status(self):
        db = load_db()
        qn = len(db.get("queue", []))
        an = len(db.get("attended", []))
        st = model_status()
        self.status_label.configure(text=f"En cola: {qn} • Atendidos: {an} • Dataset: {st.get('dataset_size', 0)}")
        # Model hint in header pill (if widget exists)
        try:
            st = model_status()
            mode = "ML" if st.get("model_exists") else "Heurística"
            self.model_label.configure(text=f"Modo: {mode} • Ejemplos: {st.get('dataset_size', 0)}")
        except Exception:
            pass

    def _maybe_train_async(self):
        def work():
            ok, msg = maybe_auto_retrain()
            if ok:
                self.after(0, lambda: messagebox.showinfo("Auto-entrenamiento", msg))
                self.after(0, self._refresh_model_status_label)
                self.after(0, self._refresh_status)
            else:
                # not always show; keep quiet
                pass
        threading.Thread(target=work, daemon=True).start()


    # -------------------------
    # Tab: Cola
    # -------------------------
    def _build_tab_queue(self):
        t = self.tab_queue
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        top.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        top.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(top, text="Cola de espera", font=ctk.CTkFont(size=16, weight="bold"), text_color=TEXT_MAIN).grid(row=0, column=0, sticky="w", padx=12, pady=10)

        sort_frame = ctk.CTkFrame(top, fg_color="transparent")
        sort_frame.grid(row=0, column=1, sticky="e", padx=12, pady=10)

        self.sort_var = tk.StringVar(value=self.sort_mode)
        rb1 = ctk.CTkRadioButton(sort_frame, text="Orden: Prioridad", variable=self.sort_var, value="PRIORITY", command=self.on_sort_change)
        rb2 = ctk.CTkRadioButton(sort_frame, text="Orden: Mayor espera", variable=self.sort_var, value="WAIT", command=self.on_sort_change)
        rb1.grid(row=0, column=0, padx=8)
        rb2.grid(row=0, column=1, padx=8)

        self.queue_container = ctk.CTkScrollableFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        self.queue_container.grid(row=1, column=0, sticky="nsew", padx=10, pady=(6, 10))
        self.queue_container.grid_columnconfigure(0, weight=1)

        self._rebuild_queue_view()

    def on_sort_change(self):
        self.sort_mode = self.sort_var.get()
        set_setting("sort_mode", self.sort_mode)
        self._rebuild_queue_view()

    def _sorted_queue(self) -> List[Patient]:
        q = list_queue()
        now = datetime.now().astimezone()

        def key_priority(p: Patient):
            pr = Priority(p.final_priority or p.suggested_priority or Priority.LOW.value)
            return (pr.rank, p.created_datetime())

        def key_wait(p: Patient):
            return (-p.wait_seconds(datetime.now().astimezone()), Priority(p.final_priority or p.suggested_priority or Priority.LOW.value).rank)

        if self.sort_mode == "WAIT":
            q.sort(key=key_wait)
        else:
            q.sort(key=key_priority)
        return q

    def _rebuild_queue_view(self):
        # Clear
        for w in self.queue_container.winfo_children():
            w.destroy()
        self.queue_rows.clear()

        q = self._sorted_queue()
        if not q:
            ctk.CTkLabel(self.queue_container, text="No hay pacientes en cola.", text_color=TEXT_MUTED).grid(row=0, column=0, sticky="w", padx=12, pady=12)
            return

        for i, p in enumerate(q):
            row = self._create_queue_row(self.queue_container, p)
            row.grid(row=i, column=0, sticky="ew", padx=12, pady=8)

        self._tick_wait_timers(update_only=True)

    def _create_queue_row(self, parent, patient: Patient) -> ctk.CTkFrame:
        pr = Priority(patient.final_priority or patient.suggested_priority or Priority.LOW.value)

        row = ctk.CTkFrame(parent, fg_color="#FBFAFF", corner_radius=16)
        row.grid_columnconfigure(2, weight=1)

        badge = ctk.CTkLabel(row, text=f"{pr.emoji}", width=34, height=28, fg_color=pr.color_hex, text_color="white", corner_radius=8)
        badge.grid(row=0, column=0, rowspan=2, padx=10, pady=10, sticky="n")

        name = ctk.CTkLabel(row, text=f"{patient.name_or_code}  ({patient.patient_id})", font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_MAIN)
        name.grid(row=0, column=1, sticky="w", padx=(0, 10), pady=(10, 2))

        meta = ctk.CTkLabel(row, text=f"{pr.label_es} • Entrada: {short_time_local(patient.created_at)}", text_color=TEXT_MUTED)
        meta.grid(row=1, column=1, sticky="w", padx=(0, 10), pady=(0, 10))

        wait_lbl = ctk.CTkLabel(row, text="00:00", font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_MAIN)
        wait_lbl.grid(row=0, column=2, sticky="e", padx=10, pady=(10, 0))

        thresh_lbl = ctk.CTkLabel(row, text="", text_color=TEXT_MUTED)
        thresh_lbl.grid(row=1, column=2, sticky="e", padx=10, pady=(0, 10))

        snippet = (patient.symptoms or "").strip().replace("\n", " ")
        if len(snippet) > 100:
            snippet = snippet[:100] + "…"
        snip_lbl = ctk.CTkLabel(row, text=snippet, text_color=TEXT_MUTED, justify="left")
        snip_lbl.grid(row=0, column=3, rowspan=2, sticky="w", padx=(0, 10), pady=10)

        btn_frame = ctk.CTkFrame(row, fg_color="transparent")
        btn_frame.grid(row=0, column=4, rowspan=2, sticky="e", padx=10, pady=10)

        btn_attend = ctk.CTkButton(btn_frame, text="Atender", width=90, fg_color="#22C55E", hover_color="#16A34A",
                                   command=lambda pid=patient.patient_id: self.on_attend(pid))
        btn_attend.grid(row=0, column=0, padx=6)

        btn_edit = ctk.CTkButton(btn_frame, text="Editar nivel", width=100, fg_color=LAV_ACCENT, hover_color=LAV_ACCENT_2,
                                 command=lambda p=patient: self.on_edit_priority(p))
        btn_edit.grid(row=0, column=1, padx=6)

        # store refs for timer updates
        self.queue_rows[patient.patient_id] = {
            "patient": patient,
            "row": row,
            "wait_lbl": wait_lbl,
            "thresh_lbl": thresh_lbl,
            "badge": badge,
            "meta": meta,
        }
        return row

    def on_attend(self, patient_id: str):
        # Ask for note
        note = simple_text_dialog(self, "Atender paciente", "Añade una nota/resultado (opcional):")
        if note is None:
            return
        moved = move_to_attended(patient_id, note=note.strip())
        if not moved:
            messagebox.showwarning("Atender", "No se encontró el paciente en cola.")
            return
        self._refresh_status()
        self._rebuild_queue_view()
        self._refresh_stats_view()
        messagebox.showinfo("Atender", "Paciente movido a atendidos.")

    def on_edit_priority(self, patient: Patient):
        # Small popup to change final priority (correction)
        initial = Priority(patient.final_priority or patient.suggested_priority or Priority.LOW.value)
        choice = simple_choice_dialog(
            self,
            "Editar prioridad",
            f"Paciente: {patient.name_or_code} ({patient.patient_id})\nNivel actual: {initial.emoji} {initial.label_es}\n\nSelecciona nuevo nivel:",
            [f"{p.emoji} {p.label_es}" for p in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]],
            default=f"{initial.emoji} {initial.label_es}"
        )
        if not choice:
            return
        new_prio = None
        for p in [Priority.EMERGENCY, Priority.VERY_URGENT, Priority.URGENT, Priority.LOW]:
            if p.label_es in choice:
                new_prio = p
                break
        if not new_prio:
            return

        old = Priority(patient.final_priority or patient.suggested_priority or Priority.LOW.value)
        patient.final_priority = new_prio.value
        update_patient(patient)

        # Learning: if changed, store example
        features = {
            "symptoms": patient.symptoms,
            "age": patient.age,
            "temperature": patient.temperature,
            "heart_rate": patient.heart_rate,
            "sat_o2": patient.sat_o2,
            "pain": patient.pain,
            "onset_minutes": patient.onset_minutes,
        }
        record_correction(features, new_prio, old, source="QUEUE_EDIT")
        self._maybe_train_async()

        self._rebuild_queue_view()
        self._refresh_status()

    def _tick_wait_timers(self, update_only: bool = False):
        """
        Updates wait time label + alert highlighting.
        Runs every second via after().
        """
        q = self._sorted_queue()
        now_dt = datetime.now().astimezone()

        # if queue changed (added/removed), rebuild
        if not update_only:
            current_ids = set(self.queue_rows.keys())
            actual_ids = set(p.patient_id for p in q)
            if current_ids != actual_ids:
                self._rebuild_queue_view()
                self.after(1000, self._tick_wait_timers)
                return

        for p in q:
            pr = Priority(p.final_priority or p.suggested_priority or Priority.LOW.value)
            wait_s = p.wait_seconds(now_dt)
            threshold_min = recommended_wait_threshold_min(pr)
            exceeded = wait_s >= threshold_min * 60 if threshold_min >= 0 else False

            row_info = self.queue_rows.get(p.patient_id)
            if not row_info:
                continue

            row_info["wait_lbl"].configure(text=fmt_hhmmss(wait_s))
            row_info["thresh_lbl"].configure(text=f"Umbral: {threshold_min} min")

            # Resaltar cuando se supera el umbral
            if exceeded:
                # Alert highlight depends on the patient's priority (looks clearer than one generic red)
                alert_bg = {
                    Priority.EMERGENCY: "#FFE1E1",
                    Priority.VERY_URGENT: "#FFF0E6",
                    Priority.URGENT: "#FFFBE6",
                    Priority.LOW: "#E9FFF1",
                }.get(pr, "#FFE9E9")
                row_info["row"].configure(fg_color=alert_bg)
                if pr == Priority.EMERGENCY:
                    row_info["thresh_lbl"].configure(text="⚠ Atención inmediata (umbral 0 min)")
                else:
                    row_info["thresh_lbl"].configure(text=f"⚠ Superado (> {threshold_min} min)")
            else:
                row_info["row"].configure(fg_color="#FBFAFF")

        self.after(1000, self._tick_wait_timers)

    # -------------------------
    # Tab: Historial / Stats
    # -------------------------
    def _build_tab_stats(self):
        t = self.tab_stats
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        top.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        top.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(top, text="Gráficas del día", font=ctk.CTkFont(size=16, weight="bold"), text_color=TEXT_MAIN).grid(row=0, column=0, sticky="w", padx=12, pady=10)

        day_frame = ctk.CTkFrame(top, fg_color="transparent")
        day_frame.grid(row=0, column=1, sticky="e", padx=12, pady=10)

        ctk.CTkLabel(day_frame, text="Día (YYYY-MM-DD):", text_color=TEXT_MUTED).grid(row=0, column=0, padx=(0, 8))
        self.day_var = tk.StringVar(value=today_str_local())
        self.e_day = ctk.CTkEntry(day_frame, textvariable=self.day_var, width=140)
        self.e_day.grid(row=0, column=1)

        btns = ctk.CTkFrame(top, fg_color="transparent")
        btns.grid(row=0, column=2, sticky="e", padx=12, pady=10)

        ctk.CTkButton(btns, text="Actualizar", fg_color=LAV_ACCENT, hover_color=LAV_ACCENT_2, command=self._refresh_stats_view).grid(row=0, column=0, padx=6)
        ctk.CTkButton(btns, text="Generar gráficas (PNG)", fg_color="#F59E0B", hover_color="#D97706", command=self.on_generate_charts).grid(row=0, column=2, padx=6)
        # Chart preview area
        self.chart_frame = ctk.CTkFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        self.chart_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.chart_frame.grid_columnconfigure((0, 1, 2), weight=1)

        self.chart_imgs = [None, None, None]  # keep refs
        self.chart_labels = []
        for i in range(3):
            lbl = ctk.CTkLabel(self.chart_frame, text="(gráfica no generada)", text_color=TEXT_MUTED)
            lbl.grid(row=0, column=i, sticky="ew", padx=12, pady=12)
            self.chart_labels.append(lbl)

        self._refresh_stats_view()
    def _refresh_stats_view(self):
        """Carga (si existen) las gráficas PNG del día indicado y las muestra como vista previa."""
        day = self.day_var.get().strip() or today_str_local()
        out_dir = paths()["outputs_dir"]

        expected = [
            out_dir / f"patients_by_priority_{day}.png",
            out_dir / f"load_by_hour_{day}.png",
            out_dir / f"avg_wait_by_priority_{day}.png",
        ]

        # Tamaño de miniatura (ajústable)
        thumb_w, thumb_h = 360, 240

        for i, fp in enumerate(expected):
            if not fp.exists():
                self.chart_labels[i].configure(text="(gráfica no generada)", image=None)
                self.chart_imgs[i] = None
                continue

            try:
                pil_img = Image.open(fp)
                pil_img.thumbnail((thumb_w, thumb_h))  # mantiene proporción
                ctk_img = ctk.CTkImage(light_image=pil_img, size=pil_img.size)

                self.chart_imgs[i] = ctk_img  # mantener referencia
                self.chart_labels[i].configure(image=ctk_img, text="")

            except Exception:
                self.chart_labels[i].configure(text=f"Generado: {fp.name}", image=None)
                self.chart_imgs[i] = None


    def on_generate_charts(self):
        from reports.charts import generate_charts
        day = self.day_var.get().strip() or today_str_local()
        patients = list_queue() + list_attended()
        out_dir = paths()["outputs_dir"]
        created = generate_charts(patients, day, out_dir)

        # Show previews (tk PhotoImage supports PNG in Tk 8.6+)
        keys = ["patients_by_priority", "load_by_hour", "avg_wait_by_priority"]
        for i, k in enumerate(keys):
            fp = created.get(k)
            if not fp or not fp.exists():
                self.chart_labels[i].configure(text="(no generado)")
                continue
            try:
                img = tk.PhotoImage(file=str(fp))
                self.chart_imgs[i] = img
                self.chart_labels[i].configure(image=img, text="")
            except Exception:
                self.chart_labels[i].configure(text=f"Generado: {fp.name}")

        messagebox.showinfo("Gráficas", f"Gráficas guardadas en:\n{paths()['outputs_dir']}")

    # -------------------------
    # Tab: Settings / Training
    # -------------------------
    def _build_tab_settings(self):
        t = self.tab_settings
        t.grid_columnconfigure(0, weight=1)

        card = ctk.CTkFrame(t, fg_color=LAV_PANEL, corner_radius=18)
        card.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(card, text="Entrenamiento y ajustes", font=ctk.CTkFont(size=16, weight="bold"), text_color=TEXT_MAIN)\
            .grid(row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(16, 8))

        self.lbl_model = ctk.CTkLabel(card, text="", text_color=TEXT_MUTED, justify="left")
        self.lbl_model.grid(row=1, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 12))

        # Settings controls
        ctk.CTkLabel(card, text="Auto reentrenar cada (correcciones):", text_color=TEXT_MUTED).grid(row=2, column=0, sticky="w", padx=16, pady=6)
        self.e_auto = ctk.CTkEntry(card)
        self.e_auto.grid(row=2, column=1, sticky="ew", padx=16, pady=6)
        self.e_auto.insert(0, str(get_setting("auto_retrain_every_corrections", 10)))

        ctk.CTkLabel(card, text="Mínimo ejemplos para usar IA:", text_color=TEXT_MUTED).grid(row=3, column=0, sticky="w", padx=16, pady=6)
        self.e_min = ctk.CTkEntry(card)
        self.e_min.grid(row=3, column=1, sticky="ew", padx=16, pady=6)
        self.e_min.insert(0, str(get_setting("min_examples_to_use_ml", 30)))


        btns = ctk.CTkFrame(card, fg_color="transparent")
        btns.grid(row=8, column=0, columnspan=2, sticky="ew", padx=16, pady=16)
        btns.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkButton(btns, text="Guardar ajustes", fg_color=LAV_ACCENT, hover_color=LAV_ACCENT_2, command=self.on_settings_save).grid(row=0, column=0, sticky="ew", padx=6)
        ctk.CTkButton(btns, text="Reentrenar ahora", fg_color="#F59E0B", hover_color="#D97706", command=self.on_train_now).grid(row=0, column=1, sticky="ew", padx=6)
        ctk.CTkButton(btns, text="Borrar modelo", fg_color="#EF4444", hover_color="#DC2626", command=self.on_delete_model).grid(row=0, column=2, sticky="ew", padx=6)

        self._refresh_model_status_label()
    def on_settings_save(self):
        try:
            auto = int(self.e_auto.get().strip())
            mn = int(self.e_min.get().strip())
            if auto < 1:
                auto = 1
            if mn < 10:
                mn = 10
        except Exception:
            messagebox.showwarning("Ajustes", "Revisa los valores numéricos.")
            return

        set_setting("auto_retrain_every_corrections", auto)
        set_setting("min_examples_to_use_ml", mn)

        self._refresh_model_status_label()
        self._refresh_status()
        messagebox.showinfo("Ajustes", "Ajustes guardados.")


    def on_train_now(self):
        def work():
            ok, msg = train_from_dataset()
            self.after(0, lambda: messagebox.showinfo("Entrenamiento", msg if ok else f"No entrenado: {msg}"))
            self.after(0, self._refresh_model_status_label)
            self.after(0, self._refresh_status)
        threading.Thread(target=work, daemon=True).start()

    def on_delete_model(self):
        if not messagebox.askyesno("Borrar modelo", "¿Seguro? Se eliminará model.pkl y meta."):
            return
        delete_model_files()
        self._refresh_model_status_label()
        self._refresh_status()
        messagebox.showinfo("Modelo", "Modelo eliminado. La app volverá a usar heurísticas/reglas hasta reentrenar.")

    def _refresh_model_status_label(self):
        st = model_status()
        txt = [
            f"Dataset: {st.get('dataset_size', 0)} ejemplos",
            f"Modelo: {'✅' if st.get('model_exists') else '❌'}",
            f"Entrenado: {st.get('trained_at') or '—'}",
            f"N muestras entrenamiento: {st.get('n_samples') or '—'}",
        ]
        self.lbl_model.configure(text="\n".join(txt))

    # -------------------------
    # Helpers
    # -------------------------
    def _refresh_status(self):
        db = load_db()
        qn = len(db.get("queue", []))
        an = len(db.get("attended", []))
        st = model_status()
        self.status_label.configure(text=f"En cola: {qn} • Atendidos: {an} • Dataset: {st.get('dataset_size', 0)}")
        # Model hint in header pill (if widget exists)
        try:
            st = model_status()
            mode = "ML" if st.get("model_exists") else "Heurística"
            self.model_label.configure(text=f"Modo: {mode} • Ejemplos: {st.get('dataset_size', 0)}")
        except Exception:
            pass

    def _maybe_train_async(self):
        def work():
            ok, msg = maybe_auto_retrain()
            if ok:
                self.after(0, lambda: messagebox.showinfo("Auto-entrenamiento", msg))
                self.after(0, self._refresh_model_status_label)
                self.after(0, self._refresh_status)
            else:
                # not always show; keep quiet
                pass
        threading.Thread(target=work, daemon=True).start()


# -----------------------------
# Small dialogs
# -----------------------------
def simple_text_dialog(parent, title: str, prompt: str) -> Optional[str]:
    win = ctk.CTkToplevel(parent)
    win.title(title)
    win.geometry("420x220")
    win.transient(parent)
    win.grab_set()

    win.grid_columnconfigure(0, weight=1)
    ctk.CTkLabel(win, text=prompt, text_color=TEXT_MAIN, wraplength=380, justify="left").grid(row=0, column=0, padx=16, pady=(16, 8), sticky="w")
    txt = ctk.CTkTextbox(win, height=90)
    txt.grid(row=1, column=0, padx=16, pady=8, sticky="ew")

    out = {"value": None}

    def ok():
        out["value"] = txt.get("1.0", "end").strip()
        win.destroy()

    def cancel():
        out["value"] = None
        win.destroy()

    btns = ctk.CTkFrame(win, fg_color="transparent")
    btns.grid(row=2, column=0, padx=16, pady=(8, 16), sticky="e")
    ctk.CTkButton(btns, text="Cancelar", fg_color="#E5E7EB", text_color=TEXT_MAIN, hover_color="#D1D5DB", command=cancel).grid(row=0, column=0, padx=6)
    ctk.CTkButton(btns, text="Aceptar", fg_color=LAV_ACCENT, hover_color=LAV_ACCENT_2, command=ok).grid(row=0, column=1, padx=6)

    parent.wait_window(win)
    return out["value"]


def simple_choice_dialog(parent, title: str, prompt: str, options: List[str], default: str) -> Optional[str]:
    win = ctk.CTkToplevel(parent)
    win.title(title)
    win.geometry("460x260")
    win.transient(parent)
    win.grab_set()

    win.grid_columnconfigure(0, weight=1)
    ctk.CTkLabel(win, text=prompt, text_color=TEXT_MAIN, wraplength=420, justify="left").grid(row=0, column=0, padx=16, pady=(16, 8), sticky="w")

    var = tk.StringVar(value=default)
    menu = ctk.CTkOptionMenu(win, values=options, variable=var)
    menu.grid(row=1, column=0, padx=16, pady=8, sticky="ew")

    out = {"value": None}

    def ok():
        out["value"] = var.get()
        win.destroy()

    def cancel():
        out["value"] = None
        win.destroy()

    btns = ctk.CTkFrame(win, fg_color="transparent")
    btns.grid(row=2, column=0, padx=16, pady=(12, 16), sticky="e")
    ctk.CTkButton(btns, text="Cancelar", fg_color="#E5E7EB", text_color=TEXT_MAIN, hover_color="#D1D5DB", command=cancel).grid(row=0, column=0, padx=6)
    ctk.CTkButton(btns, text="Aceptar", fg_color=LAV_ACCENT, hover_color=LAV_ACCENT_2, command=ok).grid(row=0, column=1, padx=6)

    parent.wait_window(win)
    return out["value"]


def main():
    app = TriageApp()
    app.mainloop()


if __name__ == "__main__":
    main()
