@echo off
chcp 65001 >nul
title ถอดเสียง
cd /d "%~dp0"

curl -s -o nul http://127.0.0.1:8765/ && (start "" http://127.0.0.1:8765/ & exit /b)

if not exist .venv\Scripts\python.exe (echo ยังไม่ได้ติดตั้ง ดูวิธีใน README.md & pause & exit /b 1)
curl -s -o nul http://127.0.0.1:11434/ || start "" "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"

echo เปิดหน้าต่างนี้ทิ้งไว้ระหว่างใช้งาน ปิดหน้าต่างเพื่อปิดโปรแกรม
.venv\Scripts\python.exe -m thai_asr_ensemble web
pause
