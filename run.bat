@echo off
echo ============================================================
echo Price Prediction Indicator - Setup and Run Script
echo ============================================================
echo.

REM Check if .venv exists
if not exist ".venv" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment.
        echo Please ensure Python is installed and accessible.
        pause
        exit /b 1
    )
    echo Virtual environment created successfully.
) else (
    echo [1/3] Virtual environment already exists.
)

echo.
echo [2/3] Activating virtual environment and installing requirements...
call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment.
    pause
    exit /b 1
)

REM Upgrade pip
python -m pip install --upgrade pip --quiet

REM Install requirements
if exist "requirements.txt" (
    pip install -r requirements.txt
    if errorlevel 1 (
        echo ERROR: Failed to install requirements.
        pause
        exit /b 1
    )
    echo Requirements installed successfully.
) else (
    echo ERROR: requirements.txt not found!
    pause
    exit /b 1
)

echo.
echo [3/3] Running main.py...
echo ============================================================
echo.
python main.py

echo.
echo ============================================================
echo Script completed.
echo ============================================================
pause

