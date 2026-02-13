from __future__ import annotations

import argparse
from pathlib import Path

from .loader import load_run
from .validate import validate_all


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate SimFarm YAML")
    parser.add_argument("run", type=str, help="Path to run.yaml")
    args = parser.parse_args()

    run_path = Path(args.run)
    run_data, system_data, indicators_data = load_run(run_path)

    report = validate_all(run_data, system_data, indicators_data)
    if report.ok():
        print("OK: validation passed")
        return 0

    print("Validation errors:")
    for err in report.errors:
        print(f"- {err}")

    if report.warnings:
        print("Validation warnings:")
        for warn in report.warnings:
            print(f"- {warn}")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
