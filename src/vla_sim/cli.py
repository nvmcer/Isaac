from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import Episode, validate_episode
from .generation import DatasetManager
from .language import LanguageError, parse_instruction, supported_instructions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vla-sim", description="VLA simulation data and evaluation utilities"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    parse = sub.add_parser("parse", help="validate a natural-language task")
    parse.add_argument("instruction")
    inspect = sub.add_parser(
        "inspect", help="check an episode for missing or misaligned data"
    )
    inspect.add_argument("episode", type=Path)
    quality = sub.add_parser("quality-report", help="summarize a generated dataset")
    quality.add_argument("dataset", type=Path)
    sub.add_parser("instructions", help="list supported task paraphrases")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.command == "parse":
        try:
            print(
                json.dumps(
                    parse_instruction(args.instruction).to_dict(),
                    ensure_ascii=False,
                    indent=2,
                )
            )
        except LanguageError as error:
            print(json.dumps({"error": str(error)}, ensure_ascii=False))
            return 2
    elif args.command == "inspect":
        report = validate_episode(Episode.load(args.episode))
        print(json.dumps({"ok": report.ok, "errors": report.errors}, indent=2))
        return 0 if report.ok else 1
    elif args.command == "quality-report":
        print(json.dumps(DatasetManager(args.dataset).quality_report(), indent=2))
    else:
        print(json.dumps(supported_instructions(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
