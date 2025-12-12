@echo off
REM Setup script for Ava Telecom Churn Prediction project (Windows)
REM This script automates the initial setup process

setlocal enabledelayedexpansion

echo.
echo ==========================================
echo Ava Telecom Churn Prediction Setup
echo ==========================================
echo.

REM Check Python version
echo Checking Python version...
python --version
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Create virtual environment
echo.
echo Creating virtual environment...
if not exist "venv" (
    python -m venv venv
    echo Virtual environment created
) else (
    echo Virtual environment already exists
)

REM Activate virtual environment
echo.
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo.
echo Installing dependencies...
pip install -r requirements.txt

REM Ask to install dev dependencies
echo.
set /p install_dev="Install development dependencies? (y/n): "
if /i "%install_dev%"=="y" (
    echo Installing dev dependencies...
    pip install -e ".[dev]"
)

REM Ask to run tests
echo.
set /p run_tests="Run tests? (y/n): "
if /i "%run_tests%"=="y" (
    echo Running tests...
    pytest tests/ -v
)

echo.
echo ==========================================
echo Setup completed successfully!
echo ==========================================
echo.
echo Next steps:
echo 1. Place your data in the 'data\' directory
echo 2. Run: python main.py --data-dir data
echo 3. Check results in the 'output\' directory
echo.
echo For more information, see README.md
echo.
pause
