@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
title TigoAI sohbet
.venv\Scripts\python -m tigoai.server --ac
pause
