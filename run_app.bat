@echo off
cd /d "%~dp0"
echo ============================================================
echo   Starting CINEMIND Hybrid AI Movie Streaming Web App...
echo   Open in browser: http://localhost:8000
echo ============================================================
start "" "http://localhost:8000"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
pause
