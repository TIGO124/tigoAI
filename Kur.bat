@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo TigoAI kurulumu basliyor...
if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv || (echo Python 3.12 bulunamadi. & pause & exit /b 1)
)
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install --no-cache-dir -r requirements.txt triton-windows
.venv\Scripts\python -m pip install --no-cache-dir -e .
echo.
echo Kurulum tamam.
pause
