@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set BITIS=08:00
title TigoAI gece egitimi
echo TigoAI gece egitimi
echo - Bilgisayari kapatma ve uyku moduna alma; ekran kapanabilir.
echo - Oyunlar ve ekran kartini kullanan programlar (Roblox, Wallpaper Engine, Medal) kapali olursa egitim hizlanir.
echo.
choice /c EH /t 20 /d E /m "Egitim 08:00 de dursun mu? 20 sn icinde cevap yoksa Evet sayilir"
if errorlevel 2 set /p BITIS="Kacta dursun? (ornek 07:30): "
if "%BITIS%"=="" set BITIS=08:00
title TigoAI gece egitimi - %BITIS% saatinde durur
echo.
echo Basladi. Bu pencereyi kapatma. Erken durdurmak icin Ctrl+C (kaydedip cikar).
.venv\Scripts\python -m tigoai.jobs --bitis %BITIS%
echo.
echo Ozet: logs\gece_ozeti.txt
pause
