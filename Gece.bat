@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set /p BITIS="Egitim kacta dursun? (ornek 08:00, bos birakirsan 08:00): "
if "%BITIS%"=="" set BITIS=08:00
title TigoAI gece egitimi - %BITIS% saatinde durur
echo Bu pencereyi kapatma. Erken durdurmak icin Ctrl+C (kaydedip cikar).
.venv\Scripts\python -m tigoai.jobs --bitis %BITIS%
echo.
echo Ozet: logs\gece_ozeti.txt
pause
