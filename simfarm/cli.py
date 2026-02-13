from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .engine import Engine
from .dsl import extract_names
from .validate import validate_all
from .checkpoint import load_checkpoint, save_checkpoint, Checkpoint, ResumePoint
from .snapshot import build_snapshot, load_snapshot, save_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a SimFarm simulation")
    parser.add_argument("--snapshot-in", type=str, required=True, help="Load compiled snapshot from this file")
    parser.add_argument("--show", choices=["final", "all"], default="final")
    parser.add_argument("--pause", action="store_true", help="Pause between rounds when showing all")
    parser.add_argument(
        "--affected-only",
        action="store_true",
        help="Show only indicators affected by formulas in the system",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate YAML and exit with report",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose logging of step/process/effects",
    )
    parser.add_argument(
        "--iterative",
        action="store_true",
        help="Pause on decision_* expressions and ask for user input",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Do not prompt for decisions; save state and exit on decision_required",
    )
    parser.add_argument(
        "--decision-mode",
        choices=["auto", "iterative"],
        default="auto",
        help="Decision resolution mode. 'iterative' pauses on unresolved decisions.",
    )
    parser.add_argument("--resume", type=str, help="Resume from checkpoint file")
    parser.add_argument(
        "--state-file",
        type=str,
        help="Disk file used to persist resumable execution state",
    )
    parser.add_argument("--checkpoint-out", type=str, help="Write checkpoints to this file")
    parser.add_argument(
        "--checkpoint-every",
        choices=["round", "process", "subprocess"],
        default="round",
        help="Checkpoint granularity",
    )
    parser.add_argument(
        "--pause-at-checkpoint",
        action="store_true",
        help="Pause execution after writing a checkpoint",
    )
    parser.add_argument("--snapshot-out", type=str, help="Write compiled snapshot to this file")
    args = parser.parse_args()

    snap = load_snapshot(args.snapshot_in)
    if args.verbose:
        print(f"loaded snapshot: {args.snapshot_in}")
    run_data = {"params": snap.params, "initial_values": snap.initial_values}
    system_data = {"program": snap.program, "_processes": snap.processes}
    indicators_data = {"indicators": snap.indicators}

    report = validate_all(run_data, system_data, indicators_data)
    if args.validate:
        if report.ok():
            print("OK: validation passed")
        else:
            print("Validation errors:")
            for err in report.errors:
                print(f"- {err}")
        if report.warnings:
            print("Validation warnings:")
            for warn in report.warnings:
                print(f"- {warn}")
        return 1 if not report.ok() else 0

    if not report.ok():
        print("Validation errors:")
        for err in report.errors:
            print(f"- {err}")
        return 1

    engine = Engine(snap)
    log_fn = print if args.verbose else None

    state_file = args.state_file or args.checkpoint_out or ".simfarm_state.yaml"

    resume = load_checkpoint(args.resume) if args.resume else None
    if args.resume and args.verbose:
        print(f"loaded resume checkpoint: {args.resume}")
    if snap and snap.checkpoint:
        resume = snap.checkpoint
        if args.verbose:
            print("loaded embedded checkpoint from snapshot")

    def checkpoint_cb(cp: Checkpoint, reason: str) -> None:
        save_checkpoint(state_file, cp)
        if args.verbose:
            print(f"persisted state: {state_file}")
        if args.checkpoint_out and args.checkpoint_out != state_file:
            save_checkpoint(args.checkpoint_out, cp)
            if args.verbose:
                print(f"persisted checkpoint copy: {args.checkpoint_out}")
        if args.verbose:
            print(f"checkpoint saved ({reason}) -> {state_file}")

    if args.snapshot_out:
        snap_out = build_snapshot(run_data, system_data, indicators_data, checkpoint=resume)
        save_snapshot(args.snapshot_out, snap_out)

    mode = args.decision_mode
    if args.iterative:
        mode = "iterative"
    interactive_decisions = (mode == "iterative") and (not args.non_interactive) and sys.stdin.isatty()
    result = engine.run(
        log_fn=log_fn,
        resume=resume,
        mode=mode,
        checkpoint_cb=checkpoint_cb,
        checkpoint_every=args.checkpoint_every,
        pause_on_checkpoint=args.pause_at_checkpoint,
    )

    while result["stop_reason"].type == "decision_required":
        pending = result.get("pending_decision", {})
        decision_id = pending.get("id")
        kind = pending.get("kind")
        options = pending.get("options", [])
        default = pending.get("default")
        if not interactive_decisions:
            print(f"decision required: {decision_id} ({kind})")
            print(f"resume state saved at: {state_file}")
            return 1
        prompt = f"Decision {decision_id} ({kind})"
        if options:
            prompt += f" options={options}"
        if default is not None:
            prompt += f" default={default}"
        prompt += ": "
        raw = input(prompt).strip()
        if raw == "" and default is not None:
            value = default
        else:
            if kind == "bool":
                low = raw.lower()
                if low in {"true", "t", "1", "yes", "y"}:
                    value = True
                elif low in {"false", "f", "0", "no", "n"}:
                    value = False
                else:
                    print("Invalid boolean value")
                    continue
            elif kind == "number":
                try:
                    value = float(raw)
                except ValueError:
                    print("Invalid numeric value")
                    continue
            elif kind == "enum":
                if raw not in options:
                    print(f"Invalid option, expected one of {options}")
                    continue
                value = raw
            else:
                print("Unknown decision kind")
                return 1

        snap.decisions[decision_id] = value
        if args.verbose:
            print(f"decision set: {decision_id}={value}")
        resume = Checkpoint(
            next_point=ResumePoint(
                round=pending.get("context", {}).get("round", 1),
                step=pending.get("context", {}).get("step_idx", 0),
                process=pending.get("context", {}).get("process_idx", 0),
            ),
            values=result["snapshots"][-1].values if result["snapshots"] else {},
            decisions=snap.decisions,
        )
        save_checkpoint(state_file, resume)
        if args.verbose:
            print(f"persisted state after decision: {state_file}")
        result = engine.run(
            log_fn=log_fn,
            resume=resume,
            mode=mode,
            checkpoint_cb=checkpoint_cb,
            checkpoint_every=args.checkpoint_every,
            pause_on_checkpoint=args.pause_at_checkpoint,
        )

    def _build_table(snapshots, indicator_ids):
        if not snapshots:
            return ""
        headers = ["round"] + indicator_ids

        rows = []
        for snap in snapshots:
            row = [str(snap.round)]
            for ind in indicator_ids:
                row.append(str(snap.values.get(ind, "")))
            rows.append(row)

        widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(cell))

        def _fmt_row(row):
            return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

        lines = [_fmt_row(headers), "-+-".join("-" * w for w in widths)]
        for row in rows:
            lines.append(_fmt_row(row))
        return "\n".join(lines)

    affected = None
    if args.affected_only:
        affected = set()
        for step in system_data.get("program", system_data).get("steps", []):
            for process in step.get("processes", []):
                when_expr = process.get("when")
                if when_expr:
                    affected.update(extract_names(when_expr))
                if "use" in process:
                    params = process.get("params", {})
                    for key, val in params.items():
                        if key.endswith("_indicator"):
                            affected.add(val)
                        if key.endswith("_expr"):
                            affected.update(extract_names(val))
                    continue
                for effect in process.get("effects", []):
                    affected.add(effect["indicator"])
                    affected.update(extract_names(effect["expression"]))
    if not result["snapshots"]:
        print("No snapshots were produced (execution stopped before first round snapshot).")
        return 0
    all_ids = set(result["snapshots"][0].values.keys())
    indicator_ids = (
        sorted(affected.intersection(all_ids)) if affected is not None else sorted(all_ids)
    )

    if args.show == "all":
        if args.pause:
            for snap in result["snapshots"]:
                print(_build_table([snap], indicator_ids))
                print()
                try:
                    input("Press Enter for next round...")
                except EOFError:
                    pass
        else:
            print(_build_table(result["snapshots"], indicator_ids))
    else:
        snap = result["snapshots"][-1]
        print(_build_table([snap], indicator_ids))

    stop = result["stop_reason"]
    if stop.type == "threshold":
        print(f"stopped on threshold: {stop.indicator}={stop.value}")
    elif stop.type == "decision_required":
        print(f"stopped on decision: {stop.decision_id}")
    elif stop.type == "paused":
        print("stopped early: step condition failed")
    else:
        print("stopped after rounds")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
