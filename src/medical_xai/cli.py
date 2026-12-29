import argparse
import json
from pathlib import Path

from .experiment import DEFAULT_CONFIG, run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic explanation benchmark")
    parser.add_argument("command", choices=["run"])
    parser.add_argument("experiment", choices=["synthetic"])
    parser.add_argument("--profile", choices=["pilot"], default="pilot")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/xai-pilot"))
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text()) if args.config else DEFAULT_CONFIG
    run(args.output, config)
    print(f"XAI synthetic artifacts: {args.output}")
