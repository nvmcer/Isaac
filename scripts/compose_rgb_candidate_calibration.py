from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--red-blue", type=Path, required=True)
    parser.add_argument("--green-blue", type=Path, required=True)
    parser.add_argument("--red-yellow", type=Path, required=True)
    args = parser.parse_args()
    red_blue = load(args.red_blue)
    green_blue = load(args.green_blue)
    red_yellow = load(args.red_yellow)
    payload = {
        "candidate_mode": True,
        "selection": "nearest_to_raw_vla_action",
        "input_provenance": "fixed RGB plus raw VLA action; no language parser",
        "object_candidates": {
            "red": red_blue["grasp_coefficients"],
            "green": green_blue["grasp_coefficients"],
        },
        "target_candidates": {
            "blue": red_blue["release_coefficients"],
            "yellow": red_yellow["release_coefficients"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
