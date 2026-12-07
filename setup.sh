#!/usr/bin/env bash
# Linux / macOS setup: venv, dependencies, .env, chat model and Kev
set -e
cd "$(dirname "$0")"

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
[ -f .env ] || cp .env.example .env

if command -v ollama >/dev/null; then
    ollama pull qwen3:4b-instruct-2507-q4_K_M
    ollama pull kev:0.8b-q8_0                       # only used when SEARCH_MODE is rerank or kev
    # Kev with a bigger batch so it can see the whole catalog (same weights, no download)
    printf 'FROM kev:0.8b-q8_0\nPARAMETER num_batch 4096\nPARAMETER num_ctx 4096\n' > kev.Modelfile
    ollama create kev-full -f kev.Modelfile
else
    echo "Ollama not found: install it from https://ollama.com, then run: ollama pull qwen3:4b-instruct-2507-q4_K_M"
fi

echo "Done. Activate with: source .venv/bin/activate"
