from __future__ import annotations

import argparse
from pathlib import Path

from .loader import load_run
from .snapshot import build_snapshot, save_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a compiled snapshot")
    parser.add_argument("run", type=str, help="Path to run.yaml")
    parser.add_argument("out", type=str, help="Path to snapshot.yaml")
    args = parser.parse_args()

    run_path = Path(args.run)
    run_data, system_data, indicators_data = load_run(run_path)

    snap = build_snapshot(run_data, system_data, indicators_data, checkpoint=None)
    save_snapshot(args.out, snap)

    print(f"Snapshot written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
