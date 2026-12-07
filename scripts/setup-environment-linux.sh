#!/usr/bin/env bash
# Linux setup script: checks for Python, Ollama, Node.js and installs what's missing

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "========================================="
echo " Linux Setup Script"
echo "========================================="

# -------------------------------------------
# 1. Check Python
# -------------------------------------------
if command -v python3 &>/dev/null; then
    PYTHON=python3
    PYTHON_VERSION=$($PYTHON --version 2>&1 | awk '{print $2}')
    echo "✅ Python found: $PYTHON_VERSION"
else
    echo "❌ Python not found. Installing..."
    if command -v apt-get &>/dev/null; then
        sudo apt-get update
        sudo apt-get install -y python3 python3-venv python3-pip
    elif command -v dnf &>/dev/null; then
        sudo dnf install -y python3 python3-venv python3-pip
    elif command -v brew &>/dev/null; then
        brew install python3
    else
        echo "⚠️  Could not detect package manager. Please install Python manually."
        exit 1
    fi
    PYTHON=python3
    PYTHON_VERSION=$($PYTHON --version 2>&1 | awk '{print $2}')
    echo "✅ Python installed: $PYTHON_VERSION"
fi

# -------------------------------------------
# 2. Check Node.js
# -------------------------------------------
if command -v node &>/dev/null; then
    NODE_VERSION=$(node --version 2>&1)
    echo "✅ Node.js found: $NODE_VERSION"
else
    echo "❌ Node.js not found. Installing..."
    if command -v apt-get &>/dev/null; then
        sudo apt-get update
        sudo apt-get install -y nodejs npm
    elif command -v dnf &>/dev/null; then
        sudo dnf install -y nodejs npm
    elif command -v brew &>/dev/null; then
        brew install node
    else
        echo "⚠️  Could not detect package manager. Please install Node.js manually from https://nodejs.org/"
        exit 1
    fi
    echo "✅ Node.js installed."
fi

# -------------------------------------------
# 3. Check Ollama
# -------------------------------------------
if command -v ollama &>/dev/null; then
    echo "✅ Ollama CLI found."
    # Check if service is running
    if curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        echo "✅ Ollama server is running."
    else
        echo "⚠️  Ollama CLI found but server is not running. Starting..."
        ollama serve &
        sleep 3
        if curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
            echo "✅ Ollama server started."
        else
            echo "⚠️  Could not start Ollama server automatically. Please run 'ollama serve' manually."
        fi
    fi
else
    echo "❌ Ollama not found. Installing..."
    if command -v apt-get &>/dev/null; then
        curl -fsSL https://ollama.com/install.sh | sudo sh
    elif command -v brew &>/dev/null; then
        brew install ollama
    else
        echo "⚠️  Could not detect package manager. Please install Ollama manually from https://ollama.com/"
        exit 1
    fi
    echo "✅ Ollama installed."
    # Start the service
    ollama serve &
    sleep 3
    if curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        echo "✅ Ollama server started."
    else
        echo "⚠️  Please run 'ollama serve' to start the server."
    fi
fi

# -------------------------------------------
# 4. Set up Python virtual environment
# -------------------------------------------
VENVS_DIR="$PROJECT_DIR/.venv"
if [ -d "$VENVS_DIR" ]; then
    echo "✅ Virtual environment already exists at $VENVS_DIR"
else
    echo "🔧 Creating virtual environment..."
    python3 -m venv "$VENVS_DIR"
    echo "✅ Virtual environment created."
fi

echo "🔧 Activating virtual environment..."
# shellcheck source=/dev/null
source "$VENVS_DIR/bin/activate"

# -------------------------------------------
# 5. Install Python dependencies
# -------------------------------------------
echo "📦 Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt 2>&1 | tail -5

echo ""
echo "========================================="
echo " Setup complete! "
echo "========================================="
echo ""
echo "Next steps:"
echo "  1. Activate venv: source .venv/bin/activate"
echo "  2. Start Ollama: ollama serve (if not already running)"
echo "  3. Pull model: ollama pull qwen3:1.7b"
echo "  4. Run: .venv/bin/python scripts/setup_for_eval.py"
