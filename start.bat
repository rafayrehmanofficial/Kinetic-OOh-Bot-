@echo off
echo Stopping any existing Python/Flask processes on port 5000...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :5000') do (
    taskkill /f /pid %%a >nul 2>&1
)
timeout /t 1 >nul
echo Starting Kinetic OOH Agent on http://localhost:5000
python app.py
