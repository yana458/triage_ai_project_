# TRIAGE AI — Asistente de Triaje con IA (offline)

> **Aviso importante:** Esta herramienta es **educativa**. **No sustituye** un sistema de triaje clínico real ni la valoración de personal sanitario.

## Qué es
**TRIAGE AI** es una mini‑app offline para registrar pacientes, sugerir un nivel de triaje (4 colores), gestionar una cola con temporizador y alertas por tiempo máximo recomendado, guardar historial, generar gráficas automáticas.  
La clasificación es **híbrida**: **reglas clínicas simples (explicables)** → **IA offline entrenable** → **fallback heurístico** si no hay modelo suficiente.

---

## Niveles de triaje (4 colores)
- 🟥 **Emergencia**
- 🟧 **Muy urgente**
- 🟨 **Urgente**
- 🟩 **Poco urgente**

La app **siempre** muestra **color + nombre** y ordena la cola por prioridad (o por mayor espera si lo eliges).

---

## Instalación en Windows (recomendada con .bat)
1. Abre la carpeta del proyecto `triage_ai/`.
2. Ejecuta:
   - `scripts\install_windows.bat`  
     (crea `.venv` e instala dependencias)
3. Ejecuta la app:
   - GUI: `scripts\run_gui.bat`
   - CLI: `scripts\run_cli.bat`

### Requisitos
- Windows 10/11
- Python 3.10+ (ideal 3.11/3.12) instalado y en PATH

---

## Uso rápido (GUI)

La aplicación incluye un modelo preentrenado para poder probarla desde el primer arranque. 
Si se desea regenerarlo, puede hacerse desde Ajustes/Entrenamiento → Reentrenar ahora

### Flujo guiado
1) **Nuevo paciente** → rellenas datos + síntomas (texto libre) + constantes opcionales  
2) Pulsas **Analizar** → muestra sugerencia (reglas+IA) con explicación  
3) (Opcional) **corriges** el nivel con el desplegable  
4) **Añadir a cola** → entra en la cola ordenada

### Cola (temporizador + alertas)
En la pestaña **Cola** cada paciente muestra:
- **Tiempo de espera en vivo** (mm:ss / hh:mm:ss)
- **Color + nivel**
- **Umbral recomendado** y aviso si se supera

Umbrales:
- 🟥 Emergencia: **> 0 min** (alerta inmediata)
- 🟧 Muy urgente: **> 10 min**
- 🟨 Urgente: **> 30 min**
- 🟩 Poco urgente: **> 60 min**

Cuando se supera el umbral:
- Se resalta la fila (color suave rojo)

### Historial / Estadísticas
- **Gráficas automáticas** (matplotlib) → PNG en `reports/outputs/` y se muestran en la pestaña

---

## Demo rápida (recomendado)

1) Ejecuta `scripts\install_windows.bat` y luego `scripts\run_gui.bat`.
2) Ve a **Ajustes/Entrenamiento** y pulsa **Reentrenar ahora** (crea `models/model.pkl`).
3) (Para que se note el aprendizaje rápido) puedes poner:
   - **Auto reentrenar cada (correcciones)**: 3
   - **Mínimo ejemplos para usar IA**: 10
4) Haz 2–3 pruebas:
   - “**parada cardiorespiratoria / no respira / sin pulso**” → 🟥 por **reglas** (aunque no pongas constantes).
   - “**dolor precordial / dolor torácico opresivo**” → 🟧 por **reglas**.
   - Caso suave (p.ej. “**otalgia/otitis**”) → 🟩.


## Cómo funciona la IA (offline)
### Sistema híbrido (defendible ante profesor)
1) **Reglas clínicas simples** (prioridad crítica):
   - Ejemplos: SatO2 muy baja, FC extrema, fiebre extrema, inconsciencia, convulsiones, signos de ictus, etc.
   - Salida: prioridad + explicación directa (“Regla activada: SatO2 ≤ 89%…”)

2) **Modelo IA (scikit-learn)** si hay suficientes ejemplos:
   - Pipeline:
     - `TF-IDF` sobre el texto de síntomas
     - variables numéricas: edad, temperatura, FC, SatO2, dolor, inicio (min)
     - modelo: `LogisticRegression`
   - Salida: prioridad + confianza aproximada + palabras clave (explicabilidad ligera)

3) **Fallback heurístico** si no hay modelo o dataset pequeño:
   - Puntuación defendible en base a constantes y palabras (respiratorio, fiebre, FC, dolor, edad…)
   - Salida: nivel + razones

### Aprendizaje 
Cuando **corriges** una sugerencia (cambias el nivel):
- Se incrementa un contador de correcciones
- La app puede **auto‑reentrenar** al llegar a X correcciones (configurable)

> Puedes reentrenar manualmente en **Ajustes/Entrenamiento**.

---

## Archivos de datos importantes
  Guarda cola, atendidos y ajustes (persistencia local).
  Modelo entrenado + metadatos.
- `reports/outputs/`  
  Gráficas PNG (matplotlib) en `reports/outputs/`.

---

## Troubleshooting (rápido)
- **No abre la GUI**: asegúrate de tener Python con Tkinter (normal en instalación oficial).
- **No salen gráficas en la pestaña**: genera primero con el botón “Generar gráficas”.

---

## Branding (icono/logo)
- La GUI carga `assets/logo.png` como **icono** de ventana (cuando Tk lo permite) y lo muestra en el encabezado.
---
