@echo off
title Agente Autonomo de Liquidacion de Siniestros
cd /d "%~dp0"

echo ==================================================
echo   Iniciando Agente de IA y Dashboard (EFT)...
echo ==================================================

if exist ".\entorno_agente\Scripts\activate.bat" (
    start "Asistente Siniestros (8501)" cmd /k "call .\entorno_agente\Scripts\activate.bat && python -m streamlit run asistente_final.py --server.port 8501"
    timeout /t 3 /nobreak >nul
    start "Dashboard Observabilidad (8502)" cmd /k "call .\entorno_agente\Scripts\activate.bat && python -m streamlit run dashboard.py --server.port 8502"
) else (
    start "Asistente Siniestros (8501)" cmd /k "python -m streamlit run asistente_final.py --server.port 8501"
    timeout /t 3 /nobreak >nul
    start "Dashboard Observabilidad (8502)" cmd /k "python -m streamlit run dashboard.py --server.port 8502"
)

echo.
echo Servicios iniciados:
echo - Asistente: http://localhost:8501
echo - Dashboard: http://localhost:8502
pause