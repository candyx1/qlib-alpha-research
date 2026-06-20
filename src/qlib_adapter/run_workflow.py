from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.config import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("workflow", help="Path to a Qlib workflow YAML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workflow = resolve_path(args.workflow)
    if not workflow.exists():
        raise FileNotFoundError(workflow)
    cmd = [sys.executable, "-m", "qlib.cli.run", str(workflow)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

