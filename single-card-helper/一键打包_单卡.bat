@echo off
chcp 65001 >nul 2>&1
title SingleCardHelper - Packager
cd /d "%~dp0"

echo ============================================================
echo   SingleCardHelper - One-Click Packaging - Portable Folder
echo ============================================================
echo.

REM ---------- 1. Check Python ----------
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found.
    echo         Please install Python 3.11 or 3.12 for 64-bit Windows
    echo         https://www.python.org/downloads/
    echo         Make sure to check "Add Python to PATH" during install,
    echo         then re-open this window and try again.
    echo.
    pause
    exit /b 1
)
echo [OK] Python is ready:
python --version
echo.

REM ---------- 2. Install dependencies ----------
echo [1/4] Installing dependencies. First run may take a few minutes...
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo.
    echo [ERROR] Dependency installation failed. Check your network.
    pause
    exit /b 1
)
echo.

REM ---------- 3. Build ----------
echo [2/4] Building with PyInstaller. About 2-5 minutes...
python -m PyInstaller single_card_helper.spec --noconfirm --clean
if errorlevel 1 (
    echo.
    echo [ERROR] Build failed. Please share the red error messages above.
    pause
    exit /b 1
)
echo.

REM ---------- 4. Copy card database and rescue model ----------
echo [3/4] Copying card database, config and rescue model ...
copy /y "cards.json" "dist\SingleCardHelper\cards.json" >nul
if exist "single_card_config.json" copy /y "single_card_config.json" "dist\SingleCardHelper\single_card_config.json" >nul
if not exist "dist\SingleCardHelper\models" mkdir "dist\SingleCardHelper\models"
copy /y "models\PP-OCRv6_rec_medium.onnx" "dist\SingleCardHelper\models\PP-OCRv6_rec_medium.onnx" >nul
echo.

echo [4/4] Build complete.
echo.
echo   Output folder : %~dp0dist\SingleCardHelper\
echo   Run           : Double-click SingleCardHelper.exe in that folder
echo   Distribute    : Zip the whole SingleCardHelper folder and send it.
echo.
echo   Note: If Windows Defender blocks the first run, choose
echo         "More info" - "Run anyway" or add to whitelist.
echo.
pause
