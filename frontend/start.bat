@echo off
REM Quick start script for ECG Monitoring Frontend

echo.
echo ===============================================
echo ECG Monitoring Frontend - Quick Start
echo ===============================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found. Please install Python 3.8+
    pause
    exit /b 1
)

echo.
echo Select which component to start:
echo 1. Backend API (required first)
echo 2. Admin Dashboard
echo 3. Patient App
echo.

set /p choice="Enter your choice (1-3): "

if "%choice%"=="1" (
    echo Starting Backend API...
    cd backend
    python app.py
) else if "%choice%"=="2" (
    echo Starting Admin Dashboard...
    cd admin_app
    python admin_dashboard.py
) else if "%choice%"=="3" (
    echo Starting Patient App...
    cd patient_app
    python patient_app.py
) else (
    echo Invalid choice
    pause
)
