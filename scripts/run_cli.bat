@echo off
setlocal

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python no encontrado en PATH.
  echo Instala Python 3.10+ y marca "Add Python to PATH".
  pause
  exit /b 1
)

cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] No existe .venv. Ejecuta primero: scripts\install_windows.bat
  pause
  exit /b 1
)

echo [INFO] Lanzando CLI...
".venv\Scripts\python.exe" main.py
if errorlevel 1 (
  echo [ERROR] La aplicacion fallo. Revisa el mensaje de error.
  pause
  exit /b 1
)
