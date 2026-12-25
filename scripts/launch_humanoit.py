"""Launch an existing local Humanoit checkout without cloning or installing packages."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ConfigManager
from integrations.humanoit import launch_humanoit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Optional RED AI YAML config path")
    args = parser.parse_args()
    config = ConfigManager(args.config) if args.config else ConfigManager()
    try:
        result = launch_humanoit(config)
    except Exception as exc:
        print(f"Humanoit launch unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if result["already_running"]:
        print(f"Humanoit is already listening. Open: {result['url']}")
    else:
        print(f"Started Humanoit (PID {result['pid']}). Open after startup: {result['url']}")
        print(f"Log: {result['log_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
