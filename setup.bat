@echo off
REM Quick setup script for Windows
REM This script sets up the virtual environment and installs dependencies

echo.
echo ========================================
echo   Heart Anomaly Detection Setup
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

REM Create virtual environment
echo Creating virtual environment...
if not exist "venv\" (
    python -m venv venv
    echo Virtual environment created.
) else (
    echo Virtual environment already exists.
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install requirements
echo Installing dependencies...
pip install -q --upgrade pip
pip install -q -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install requirements
    pause
    exit /b 1
)

REM Create .env from template if needed
if not exist ".env" (
    echo Creating .env from template...
    copy .env.example .env
    echo.
    echo >>> IMPORTANT: Edit .env with your email settings <<<
    echo >>> See INSTALLATION.md for Gmail setup instructions <<<
    echo.
)

echo.
echo ========================================
echo   Setup Complete!
echo ========================================
echo.
echo Next steps:
echo 1. Edit .env file with your SMTP settings (especially MAIL_PASSWORD)
echo 2. Start backend: cd frontend\backend ^& python app.py
echo 3. In new terminal: python demo_simulator_app.py
echo 4. In new terminal: cd frontend\patient_app ^& python patient_app.py
echo.
echo For more info, see:
echo - README.md (overview)
echo - INSTALLATION.md (detailed setup)
echo - HOW_TO_RUN.md (command reference)
echo.
pause
