@echo off
REM WhyFake - double-click to start the app and open it in the browser.
REM Keep this window open while you use WhyFake; close it (or press Ctrl+C) to stop the server.
cd /d "%~dp0"
title WhyFake server

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3 and tick "Add python.exe to PATH".
    pause
    exit /b 1
)

echo Starting WhyFake... the browser opens by itself when the models are loaded.
REM A small helper waits until the server answers, then opens http://localhost:5000 and closes itself.
start "" /min powershell -NoProfile -ExecutionPolicy Bypass -Command "for($i=0;$i -lt 90;$i++){try{Invoke-WebRequest -UseBasicParsing http://localhost:5000/api/health -TimeoutSec 2 | Out-Null; Start-Process 'http://localhost:5000'; break}catch{Start-Sleep -Seconds 1}}"

python whyfake_app\app.py
echo.
echo WhyFake has stopped. If you saw an error above, run:  python -m pip install -r requirements.txt
pause
