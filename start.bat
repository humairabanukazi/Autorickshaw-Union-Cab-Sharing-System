@echo off
title 🛺 Mumbai Auto Rickshaw Union App
echo ==========================================
echo   🛺 Starting Mumbai Auto Rickshaw App...
echo ==========================================
cd /d "C:\Users\Humaira\Downloads\auto-rickshaw-model"
echo   ⏳ Starting Flask... Please wait 10 seconds...
start cmd /k "cd /d C:\Users\Humaira\Downloads\auto-rickshaw-model && python app.py"
timeout /t 10 /nobreak > nul
start http://127.0.0.1:5000