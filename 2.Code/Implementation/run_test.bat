@echo off
echo ==========================================
echo       CEEF - Dynamic Implementation
echo              Test Runner
echo ==========================================
echo.

:: Check if Python is available
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not found! Please install Python and add it to your PATH.
    pause
    exit /b
)

:: Check for .env file
if not exist .env (
    echo [ERROR] .env file is missing!
    echo.
    echo You must create a file named .env in this folder with your Deepgram API Key.
    echo Example content:
    echo DEEPGRAM_API_KEY=60c255b66aacf7ddd354ae9927957371b8eaf8a7

    echo.
    pause
    exit /b
)

echo [INFO] checking dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [WARN] Failed to install dependencies or already satisfied. continuing...
)

echo.
echo [INFO] Starting Batch Test...
echo [INFO] This will process all waves in 'Test_sample_audio'
echo.
python test_folder.py

echo.
echo ==========================================
echo [INFO] Execution finished.
pause
