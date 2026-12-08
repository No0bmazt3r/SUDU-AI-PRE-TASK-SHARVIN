@echo off
:: Windows setup: installs Python and Ollama if missing, then venv, dependencies, .env and models
cd /d "%~dp0"

:: This project uses a local Ollama server; don't inherit a stale/custom host.
set "OLLAMA_HOST=http://127.0.0.1:11434"

:: --- Python and Ollama (winget comes with Windows 10/11)
:: "python --version" rather than "where python": the Microsoft Store stub would match "where"
python --version >nul 2>&1 || (
    echo Installing Python...
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements || exit /b 1
    set NEW_INSTALL=1
)
where ollama >nul 2>&1 || (
    echo Installing Ollama...
    winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements || exit /b 1
    set NEW_INSTALL=1
)
:: this window can't see newly installed programs yet
if defined NEW_INSTALL (
    echo Installed. Close this window, open a new terminal and run setup.bat again.
    exit /b 0
)

:: The Ollama app usually starts the server; start it here if it isn't responding.
ollama list >nul 2>&1
if errorlevel 1 (
    echo Starting the Ollama server...
    start "" /b ollama serve
    for /l %%i in (1,1,20) do (
        ollama list >nul 2>&1 && goto :ollama_ready
        timeout /t 1 /nobreak >nul
    )
    echo Ollama did not become reachable at %OLLAMA_HOST%.
    echo Check whether another Ollama server is occupying port 11434, then rerun setup.
    exit /b 1
)

:ollama_ready
:: --- venv, dependencies, .env
python -m venv .venv || exit /b 1
.venv\Scripts\pip install -r requirements.txt || exit /b 1
if not exist .env copy .env.example .env

:: --- models (the Ollama app runs the server in the background)
ollama pull qwen3:4b-instruct-2507-q4_K_M || exit /b 1
ollama pull kev:0.8b-q8_0
:: Kev with a bigger batch so it can see the whole catalog (same weights, no download)
> kev.Modelfile echo FROM kev:0.8b-q8_0
>> kev.Modelfile echo PARAMETER num_batch 4096
>> kev.Modelfile echo PARAMETER num_ctx 4096
ollama create kev-full -f kev.Modelfile

echo Done. Activate with: .venv\Scripts\activate
