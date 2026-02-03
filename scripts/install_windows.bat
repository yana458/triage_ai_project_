@echo off
setlocal enabledelayedexpansion

REM --------------------------------------------
REM TRIAGE AI - Windows installer
REM Creates .venv and installs requirements
REM --------------------------------------------

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python no encontrado en PATH.
  echo Instala Python 3.10+ y marca "Add Python to PATH".
  pause
  exit /b 1
)

cd /d "%~dp0\.."

if not exist ".venv" (
  echo [INFO] Creando entorno virtual .venv ...
  py -m venv .venv
  if errorlevel 1 (
    echo [ERROR] No se pudo crear el entorno virtual.
    pause
    exit /b 1
  )
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
  echo [ERROR] No se pudo activar .venv
  pause
  exit /b 1
)

echo [INFO] Actualizando pip...
python -m pip install --upgrade pip

echo [INFO] Instalando dependencias...
pip install -r requirements.txt
if errorlevel 1 (
  echo [ERROR] Fallo instalando requirements.txt
  echo Prueba a ejecutar: .venv\Scripts\python.exe -m pip install -r requirements.txt
  pause
  exit /b 1
)

echo [INFO] Preparando estructura de carpetas...
python -c "from core.storage import ensure_project_structure; ensure_project_structure()"
if errorlevel 1 (
  echo [ERROR] No se pudo inicializar la estructura del proyecto.
  pause
  exit /b 1
)

echo.
echo [OK] Instalacion completada.
echo - Ejecuta: scripts\run_gui.bat
echo - O CLI:    scripts\run_cli.bat
echo.
pause
