@echo off
title IMDAT - Sesli Yardim Asistani
cd /d "%~dp0"
echo ========================================================
echo   IMDAT - Sesli Yardim Asistani Baslatiliyor...
echo   Uyandirma Cagrisi: "Imdat"
echo ========================================================
python main.py
if errorlevel 1 (
    echo.
    echo Bir hata olustu veya program kapandi.
    pause
)
