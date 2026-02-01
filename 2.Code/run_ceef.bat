@echo off
echo ==========================================
echo       CEEF - Context-Enhanced Early Fusion
echo                 Run Script
echo ==========================================
echo.

:: Check if Python is available
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not found! Please install Python and add it to your PATH.
    pause
    exit /b
)

echo [INFO] checking dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [WARN] Failed to install dependencies or already satisfied. continuing...
)

echo.
echo [INFO] Starting CEEF Demo...
echo.
python main_ceef.py

echo.
echo ==========================================
echo [INFO] Execution finished.
pause
