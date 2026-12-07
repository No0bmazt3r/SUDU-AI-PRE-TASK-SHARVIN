@echo off
:: Windows setup: venv, dependencies, .env, chat model and Kev
cd /d "%~dp0"

python -m venv .venv || exit /b 1
.venv\Scripts\pip install -r requirements.txt || exit /b 1
if not exist .env copy .env.example .env

where ollama >nul 2>&1
if %errorlevel% equ 0 (
    ollama pull qwen3:4b-instruct-2507-q4_K_M
    ollama pull kev:0.8b-q8_0
    > kev.Modelfile echo FROM kev:0.8b-q8_0
    >> kev.Modelfile echo PARAMETER num_batch 4096
    >> kev.Modelfile echo PARAMETER num_ctx 4096
    ollama create kev-full -f kev.Modelfile
) else (
    echo Ollama not found: install it from https://ollama.com, then run: ollama pull qwen3:4b-instruct-2507-q4_K_M
)

echo Done. Activate with: .venv\Scripts\activate
