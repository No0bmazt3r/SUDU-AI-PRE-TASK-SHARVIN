@echo off
:: Windows setup script: checks for Python, Ollama, Node.js and installs what's missing

echo ==========================================
echo Windows Setup Script
echo ==========================================

:: -------------------------------------------
:: 1. Check Python
:: -------------------------------------------
python3 --version >nul 2>&1
if %errorlevel% equ 0 (
    echo Python found.
    set PYTHON=python3
) else (
    echo Python not found. Attempting to install...
    :: Try Microsoft Store first
    start /w "" "msstore:" "9NBLGGGMSVH6" >nul 2>&1
    :: If that fails, check for winget
    where python >nul 2>&1
    if %errorlevel% equ 0 (
        set PYTHON=python
    ) else (
        echo No Python found automatically.
        echo Please install Python from https://python.org and re-run this script.
        pause
        exit /b 1
    )
)

:: -------------------------------------------
:: 2. Check Node.js
:: -------------------------------------------
node --version >nul 2>&1
if %errorlevel% equ 0 (
    echo Node.js found: %node%
    set NODE=1
) else (
    echo Node.js not found. Attempting to install...
    where winget >nul 2>&1
    if %errorlevel% equ 0 (
        winget install --id OpenJS.NodeJS
    ) else (
        echo "Please install Node.js manually from https://nodejs.org/ and re-run this script."
        pause
        exit /b 1
    )
)

:: -------------------------------------------
:: 3. Check Ollama
:: -------------------------------------------
echo Checking Ollama...
curl --output /dev/null --silent --head --fail http://127.0.0.1:11434/api/tags 2>&1
if %errorlevel% equ 0 (
    echo Ollama server is running.
) else (
    echo Ollama not running. Checking if installed...
    where ollama >nul 2>&1
    if %errorlevel% equ 0 (
        echo Ollama CLI found. Starting server...
        start /w "" ollama serve
    ) else (
        echo Ollama not found. Please install Ollama from https://ollama.com/ and ensure it's in your PATH.
        pause
        exit /b 1
    )
)

:: -------------------------------------------
:: 4. Set up Python virtual environment
:: -------------------------------------------
set VENVS_DIR=%~dp0\.venv
if exist "%VENVS_DIR%" (
    echo Virtual environment already exists at %VENVS_DIR%
) else (
    echo Creating virtual environment...
    %PYTHON% -m venv "%VENVS_DIR%"
    echo Virtual environment created.
)

:: -------------------------------------------
:: 5. Activate and install dependencies
:: -------------------------------------------
echo Activating virtual environment...
call "%VENVS_DIR%\Scripts\activate.bat"

echo Installing Python dependencies...
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo ==========================================
echo Setup complete!
echo ==========================================
echo.
echo Next steps:
echo  1. Keep venv active: %VENVS_DIR%\Scripts\activate
echo  2. Start Ollama: ollama serve (if not running)
echo  3. Pull model: ollama pull qwen3:1.7b
echo  4. Run: %VENVS_DIR%\Scripts\python scripts\setup_for_eval.py