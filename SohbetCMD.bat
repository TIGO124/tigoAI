@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
title TigoAI terminal sohbeti
.venv\Scripts\python -m tigoai.chat_cli %*
echo.
pause
