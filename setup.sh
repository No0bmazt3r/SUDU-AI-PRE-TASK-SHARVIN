#!/usr/bin/env bash
# Linux / macOS setup: installs Python and Ollama if missing, then venv, dependencies, .env and models
set -e
cd "$(dirname "$0")"

# This project uses a local Ollama server; don't inherit a stale/custom host.
export OLLAMA_HOST=http://127.0.0.1:11434

# --- Python 3.10+
if ! command -v python3 >/dev/null; then
    echo "Installing Python..."
    if command -v apt-get >/dev/null; then sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip
    elif command -v dnf >/dev/null; then sudo dnf install -y python3 python3-pip
    elif command -v brew >/dev/null; then brew install python
    else echo "Install Python 3.10+ from https://python.org, then run this again."; exit 1
    fi
fi
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10+ needed, found $(python3 --version)"; exit 1; }

# --- Ollama
if ! command -v ollama >/dev/null; then
    echo "Installing Ollama..."
    if [ "$(uname)" = Darwin ] && command -v brew >/dev/null; then brew install ollama
    elif [ "$(uname)" = Linux ]; then curl -fsSL https://ollama.com/install.sh | sh
    else echo "Install Ollama from https://ollama.com, then run this again."; exit 1
    fi
fi
# the installer starts the server as a service, but not everywhere (e.g. WSL without systemd)
if ! curl -fsS "$OLLAMA_HOST/api/tags" >/dev/null; then
    echo "Starting the Ollama server..."
    nohup ollama serve >/dev/null 2>&1 &
    for _ in $(seq 20); do
        if curl -fsS "$OLLAMA_HOST/api/tags" >/dev/null; then
            break
        fi
        sleep 1
    done
    if ! curl -fsS "$OLLAMA_HOST/api/tags" >/dev/null; then
        echo "Ollama did not become reachable at $OLLAMA_HOST."
        echo "Check whether another Ollama server is occupying port 11434, then rerun setup."
        exit 1
    fi
fi

# --- venv, dependencies, .env
# Debian/Ubuntu ship python3 without the venv module
python3 -m venv .venv 2>/dev/null || { sudo apt-get install -y python3-venv && python3 -m venv .venv; }
.venv/bin/pip install -r requirements.txt
[ -f .env ] || cp .env.example .env

# --- models
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull kev:0.8b-q8_0                       # only used when SEARCH_MODE is rerank or kev
# Kev with a bigger batch so it can see the whole catalog (same weights, no download)
printf 'FROM kev:0.8b-q8_0\nPARAMETER num_batch 4096\nPARAMETER num_ctx 4096\n' > kev.Modelfile
ollama create kev-full -f kev.Modelfile

echo "Done. Activate with: source .venv/bin/activate"
