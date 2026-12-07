@echo off
chcp 65001 >nul 2>&1
title FeilinHelper - Packager
cd /d "%~dp0"

echo ============================================================
echo   FeilinHelper - One-Click Packaging - Portable Folder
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
echo [1/5] Installing dependencies. First run may take a few minutes...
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
echo [2/5] Building with PyInstaller. About 2-5 minutes...
python -m PyInstaller feilin_helper.spec --noconfirm --clean
if errorlevel 1 (
    echo.
    echo [ERROR] Build failed. Please share the red error messages above.
    pause
    exit /b 1
)
echo.

REM ---------- 4. Copy card database and assets ----------
echo [3/5] Copying card database and asset folders ...
copy /y "cards.json" "dist\FeilinHelper\cards.json" >nul
copy /y "versions.json" "dist\FeilinHelper\versions.json" >nul
if not exist "dist\FeilinHelper\models" mkdir "dist\FeilinHelper\models"
copy /y "models\PP-OCRv6_rec_medium.onnx" "dist\FeilinHelper\models\PP-OCRv6_rec_medium.onnx" >nul
xcopy /e /i /y "icons_by_set" "dist\FeilinHelper\icons_by_set" >nul
xcopy /e /i /y "mini_icon" "dist\FeilinHelper\mini_icon" >nul
echo.

REM ---------- 5. Embed your tuned config ----------
echo [4/5] Embedding your tuned config feilin_config.json ...
python embed_config.py
echo.

echo [5/5] Build complete.
echo.
echo   Output folder : %~dp0dist\FeilinHelper\
echo   Run           : Double-click FeilinHelper.exe in that folder
echo   Distribute    : Zip the whole FeilinHelper folder and send it.
echo.
echo   Note: If Windows Defender blocks the first run, choose
echo         "More info" - "Run anyway" or add to whitelist.
echo.
pause
