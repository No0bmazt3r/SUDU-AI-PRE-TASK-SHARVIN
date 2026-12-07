"""Load settings from a `.env` file at the repo root (stdlib only, no python-dotenv).

Rules: `KEY=value` lines; `#` comments and blank lines ignored; optional quotes stripped;
`export KEY=value` accepted. Variables already set in the shell always win, and empty
values are skipped so `CLOUD_MODEL=` falls back to the code default instead of "".
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent / ".env"


def load_env(path: Path = ENV_PATH) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.split(" #", 1)[0].strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value
