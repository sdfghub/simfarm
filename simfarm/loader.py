from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import yaml


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_run(run_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    run_path = run_path.resolve()
    run_data = _load_yaml(run_path)

    system_path = (run_path.parent / run_data["system"]).resolve()
    indicators_path = (run_path.parent / run_data["indicators"]).resolve()

    system_data = _load_yaml(system_path)
    indicators_data = _load_yaml(indicators_path)

    processes_ref = system_data.get("processes")
    processes: list[dict[str, Any]] = []
    if processes_ref:
        processes_path = (system_path.parent / processes_ref).resolve()
        if processes_path.is_dir():
            for path in sorted(processes_path.glob("*.yaml")):
                data = _load_yaml(path)
                if "program" in data:
                    processes.append(data["program"])
        else:
            data = _load_yaml(processes_path)
            if "program" in data:
                processes.append(data["program"])
            else:
                processes.extend(data.get("processes", []))
    system_data["_processes"] = processes

    return run_data, system_data, indicators_data
