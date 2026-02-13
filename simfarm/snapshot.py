from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import yaml

from .checkpoint import Checkpoint, ResumePoint


@dataclass
class ProgramSnapshot:
    version: str
    program: Dict[str, Any]
    processes: List[Dict[str, Any]]
    indicators: List[Dict[str, Any]]
    params: Dict[str, Any]
    initial_values: Dict[str, Any]
    decisions: Dict[str, Any]
    checkpoint: Optional[Checkpoint] = None


def build_snapshot(
    run_data: Dict[str, Any],
    system_data: Dict[str, Any],
    indicators_data: Dict[str, Any],
    checkpoint: Checkpoint | None = None,
) -> ProgramSnapshot:
    program = system_data.get("program", system_data)
    processes = system_data.get("_processes", [])
    indicators = indicators_data.get("indicators", [])
    params = run_data.get("params", {})
    initial_values = run_data.get("initial_values", {})
    decisions = run_data.get("decisions", {})
    return ProgramSnapshot(
        version="1.0",
        program=program,
        processes=processes,
        indicators=indicators,
        params=params,
        initial_values=initial_values,
        decisions=decisions,
        checkpoint=checkpoint,
    )


def save_snapshot(path: str, snapshot: ProgramSnapshot) -> None:
    data: Dict[str, Any] = {
        "version": snapshot.version,
        "program": snapshot.program,
        "processes": snapshot.processes,
        "indicators": snapshot.indicators,
        "params": snapshot.params,
        "initial_values": snapshot.initial_values,
        "decisions": snapshot.decisions,
    }
    if snapshot.checkpoint:
        data["checkpoint"] = {
            "next": {
                "round": snapshot.checkpoint.next_point.round,
                "step": snapshot.checkpoint.next_point.step,
                "process": snapshot.checkpoint.next_point.process,
            },
            "values": snapshot.checkpoint.values,
        }
        if snapshot.checkpoint.next_point.sub_step is not None:
            data["checkpoint"]["next"]["sub_step"] = snapshot.checkpoint.next_point.sub_step
        if snapshot.checkpoint.next_point.sub_process is not None:
            data["checkpoint"]["next"]["sub_process"] = snapshot.checkpoint.next_point.sub_process

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def load_snapshot(path: str) -> ProgramSnapshot:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    checkpoint = None
    if "checkpoint" in data:
        rp = data["checkpoint"]["next"]
        checkpoint = Checkpoint(
            next_point=ResumePoint(
                round=rp["round"],
                step=rp["step"],
                process=rp["process"],
                sub_step=rp.get("sub_step"),
                sub_process=rp.get("sub_process"),
            ),
            values=data["checkpoint"]["values"],
        )

    return ProgramSnapshot(
        version=data.get("version", "1.0"),
        program=data["program"],
        processes=data.get("processes", []),
        indicators=data.get("indicators", []),
        params=data.get("params", {}),
        initial_values=data.get("initial_values", {}),
        decisions=data.get("decisions", {}),
        checkpoint=checkpoint,
    )
