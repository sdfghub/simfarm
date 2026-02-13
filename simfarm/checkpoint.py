from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import yaml


@dataclass
class ResumePoint:
    round: int
    step: int
    process: int
    sub_step: Optional[int] = None
    sub_process: Optional[int] = None


@dataclass
class Checkpoint:
    next_point: ResumePoint
    values: Dict[str, float]
    decisions: Dict[str, Any] | None = None
    pending_decision: Dict[str, Any] | None = None


def load_checkpoint(path: str) -> Checkpoint:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    rp = data["next"]
    next_point = ResumePoint(
        round=rp["round"],
        step=rp["step"],
        process=rp["process"],
        sub_step=rp.get("sub_step"),
        sub_process=rp.get("sub_process"),
    )
    return Checkpoint(
        next_point=next_point,
        values=data["values"],
        decisions=data.get("decisions"),
        pending_decision=data.get("pending_decision"),
    )


def save_checkpoint(path: str, checkpoint: Checkpoint) -> None:
    data: Dict[str, Any] = {
        "next": {
            "round": checkpoint.next_point.round,
            "step": checkpoint.next_point.step,
            "process": checkpoint.next_point.process,
        },
        "values": checkpoint.values,
    }
    if checkpoint.decisions is not None:
        data["decisions"] = checkpoint.decisions
    if checkpoint.pending_decision is not None:
        data["pending_decision"] = checkpoint.pending_decision
    if checkpoint.next_point.sub_step is not None:
        data["next"]["sub_step"] = checkpoint.next_point.sub_step
    if checkpoint.next_point.sub_process is not None:
        data["next"]["sub_process"] = checkpoint.next_point.sub_process
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
