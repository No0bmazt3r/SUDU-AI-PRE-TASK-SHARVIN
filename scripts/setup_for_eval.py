"""Setup script for running evals on a machine with limited GPU (e.g. RTX 3050).

This script:
1. Installs Python dependencies
2. Pulls the required Ollama model (qwen3:1.7b)
3. Pre-computes embeddings (CPU-based, safe for any GPU)
4. Sets up the environment for eval execution

Run: .venv/bin/python scripts/setup_for_eval.py

Note: This script prepares the environment but does NOT run the actual evals
if the GPU is insufficient. For actual eval running, use scripts/run_friend_eval.py
or run on a machine with sufficient VRAM.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run(cmd: list[str]) -> None:
    """Run a shell command, raising on failure."""
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"❌ Command failed: {' '.join(cmd)}")
        sys.exit(result.returncode)
    else:
        print(f"✅ {' '.join(cmd)}")


def main() -> None:
    print("=" * 60)
    print("Setup for Eval Execution (RTX 3050-friendly)")
    print("=" * 60)

    # Step 1: Install dependencies
    print("\n[1/4] Installing Python dependencies...")
    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    run([
        sys.executable, "-m", "pip", "install",
        "langchain==1.0.4",
        "langgraph==1.0.3",
        "langgraph-prebuilt==1.0.4",
        "langchain-ollama==1.2.0",
        "langchain-openai==1.8.7",
        "fastembed==0.9.1",
        "scikit-learn==1.9.1",
        "numpy==2.4.6",
        "httpx==0.29.0",
    ])

    # Step 2: Check for NVIDIA GPU and report
    print("\n[2/4] Checking GPU status...")
    try:
        import shutil
        if shutil.which("nvidia-smi"):
            import subprocess
            gpu_info = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
            ).strip()
            print(f"GPU info: {gpu_info}")
            # Check if it's an RTX 3050 or similar low-VRAM GPU
            if "3050" in gpu_info:
                print("⚠️  Detected RTX 3050 (4GB VRAM). Evals will run on CPU/limited GPU mode.")
                print("   This script prepares the environment but evals may be slow.")
        else:
            print("No NVIDIA GPU detected. Running in CPU mode.")
    except Exception:
        print("Could not query GPU status.")

    # Step 3: Pull the Ollama model
    print("\n[3/4] Pulling Ollama model 'qwen3:1.7b' (Q4_K_M, ~1.3GB)...")
    run([
        "ollama", "pull", "qwen3:1.7b"
    ])

    # Step 4: Verify the model is available
    print("\n[4/4] Verifying model availability...")
    import httpx
    base_url = "http://127.0.0.1:11434"
    try:
        tags = httpx.get(f"{base_url}/api/tags", timeout=5.0)
        tags.raise_for_status()
        available = [m.get("name") for m in tags.json().get("models", [])]
        if "qwen3:1.7b" in available:
            print("✅ qwen3:1.7b is now available!")
        else:
            print(f"⚠️  qwen3:1.7b not found in available models: {available}")
    except Exception as e:
        print(f"⚠️  Could not verify Ollama: {e}")

    print("\n" + "=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. To run evals on THIS laptop (RTX 3050):")
    print("     .venv/bin/python eval/run_eval.py")
    print("     (Note: may be slow or use CPU only due to 4GB VRAM limit)")
    print("  ")
    print("  2. To run evals on a friend's laptop with better GPU:")
    print("     .venv/bin/python scripts/run_friend_eval.py")
    print("  ")
    print("  3. To benchmark the model performance:")
    print("     AGENT_MODEL=qwen3:1.7b .venv/bin/python scripts/benchmark_model.py")


if __name__ == "__main__":
    main()