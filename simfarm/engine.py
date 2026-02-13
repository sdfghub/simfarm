from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from pint import Quantity

from .dsl import DecisionContext, DecisionRequired, safe_eval
from .checkpoint import Checkpoint, ResumePoint
from .snapshot import ProgramSnapshot
from .units import build_unit_registry


@dataclass
class StopReason:
    type: str
    indicator: Optional[str] = None
    value: Optional[float] = None
    decision_id: Optional[str] = None


@dataclass
class Snapshot:
    round: int
    values: Dict[str, float]


class Engine:
    def __init__(self, snapshot: ProgramSnapshot):
        self.snapshot = snapshot
        self.program = snapshot.program
        self.indicators = {"indicators": snapshot.indicators}
        self.ureg = build_unit_registry()

        self._indicator_specs = {i["id"]: i for i in snapshot.indicators}
        self._processes = {s["id"]: s for s in snapshot.processes}
        self._system_params = {p["id"]: p for p in self.program.get("params", [])}

    def _initial_state(self, overrides: Dict[str, Any]) -> Dict[str, Quantity]:
        state: Dict[str, Quantity] = {}
        for ind_id, spec in self._indicator_specs.items():
            value = overrides.get(ind_id, spec.get("initial"))
            if value is None:
                raise ValueError(f"Missing initial value for indicator: {ind_id}")
            unit = spec["unit"]
            state[ind_id] = value * self.ureg(unit)
        return state

    def _check_thresholds(self, state: Dict[str, Quantity]) -> Optional[StopReason]:
        for ind_id, spec in self._indicator_specs.items():
            thresholds = spec.get("thresholds", {})
            val = state[ind_id].magnitude
            if "min" in thresholds and thresholds["min"] is not None and val < thresholds["min"]:
                return StopReason(type="threshold", indicator=ind_id, value=val)
            if "max" in thresholds and thresholds["max"] is not None and val > thresholds["max"]:
                return StopReason(type="threshold", indicator=ind_id, value=val)
        return None

    def run(
        self,
        log_fn=None,
        resume: Checkpoint | None = None,
        mode: str = "auto",
        checkpoint_cb=None,
        checkpoint_every: str = "round",
        pause_on_checkpoint: bool = False,
    ) -> Dict[str, Any]:
        run_data = {
            "params": self.snapshot.params,
            "initial_values": self.snapshot.initial_values,
        }
        rounds = int(run_data.get("params", {}).get("rounds", 0))
        stop_on_threshold = bool(run_data.get("params", {}).get("stop_on_threshold", True))
        state = self._initial_state(run_data.get("initial_values", {}))
        snapshots: List[Snapshot] = []
        params = self._build_params(run_data.get("params", {}))
        resume_point = resume.next_point if resume else None
        decisions = dict(self.snapshot.decisions or {})
        if resume and resume.decisions:
            decisions.update(resume.decisions)
        decisions_ctx = DecisionContext(mode=mode, values=decisions)
        if resume:
            for k, v in resume.values.items():
                if k in state:
                    state[k] = v * self.ureg(self._indicator_specs[k]["unit"])

        def log(msg: str) -> None:
            if log_fn:
                log_fn(msg)

        def should_run_outer(r, s, p) -> bool:
            if not resume_point:
                return True
            return r == resume_point.round and s == resume_point.step and p == resume_point.process

        resume_active = resume_point is not None

        def checkpoint(next_point: ResumePoint, reason: str) -> None:
            if not checkpoint_cb:
                return
            values = {k: v.magnitude for k, v in state.items()}
            cp = Checkpoint(next_point=next_point, values=values, decisions=decisions)
            checkpoint_cb(cp, reason)
            if pause_on_checkpoint:
                raise StopIteration

        steps = self.program.get("steps", [])
        current_ctx = {
            "round": 0,
            "step_id": None,
            "process_id": None,
            "step_idx": 0,
            "process_idx": 0,
        }

        last_round_idx = 0
        try:
            for round_idx in range(1, rounds + 1):
                last_round_idx = round_idx
                log(f"round {round_idx}")
                program_locals = self._eval_locals(
                    self.program.get("locals", []), state, params, {}, decisions_ctx
                )
                for step_idx, step in enumerate(steps):
                    current_ctx["round"] = round_idx
                    current_ctx["step_id"] = step.get("id", "<unnamed>")
                    current_ctx["step_idx"] = step_idx
                    decisions_ctx.set_context(round_idx, current_ctx["step_id"], "")
                    log(f"  step {step.get('id', '<unnamed>')}")
                    deltas: Dict[str, Quantity] = {}
                    step_locals = self._eval_locals(
                        step.get("locals", []), state, params, program_locals, decisions_ctx
                    )
                    step_when = step.get("when")
                    if step_when:
                        variables = {k: v for k, v in state.items()}
                        variables.update(params)
                        variables.update(program_locals)
                        variables.update(step_locals)
                        cond = safe_eval(step_when, variables, self.ureg, decisions=decisions_ctx)
                        if not isinstance(cond, bool):
                            raise ValueError(f"Step 'when' must evaluate to boolean: {step_when}")
                        if not cond:
                            log(f"    step when: {step_when} -> False (skipped)")
                            if step.get("stop_on_false"):
                                raise StopIteration
                            continue
                        log(f"    step when: {step_when} -> True")

                    for process_idx, process in enumerate(step.get("processes", [])):
                        current_ctx["process_id"] = process.get("id", "<unnamed>")
                        current_ctx["process_idx"] = process_idx
                        decisions_ctx.set_context(round_idx, current_ctx["step_id"], current_ctx["process_id"])
                        if "use" in process:
                            log(f"    process {process.get('id','<unnamed>')} (uses: {process.get('use')})")
                        else:
                            log(f"    process {process.get('id','<unnamed>')}")
                        if process.get("use"):
                            expanded = self._expand_subsystem(process)
                            bound_vals = self._build_bound_values(
                                expanded["bound"],
                                state,
                                params,
                                {},
                                decisions_ctx,
                            )
                            log(f"      params: {bound_vals}")
                        elif process.get("params"):
                            log(f"      params: {process.get('params')}")
                        if resume_active and not should_run_outer(round_idx, step_idx, process_idx):
                            continue
                        process_locals = self._eval_locals(
                            process.get("locals", []), state, params, step_locals, decisions_ctx
                        )
                        when_expr = process.get("when")
                        if when_expr:
                            variables = {k: v for k, v in state.items()}
                            variables.update(params)
                            variables.update(program_locals)
                            variables.update(step_locals)
                            variables.update(process_locals)
                            cond = safe_eval(when_expr, variables, self.ureg, decisions=decisions_ctx)
                            if not isinstance(cond, bool):
                                raise ValueError(f"Process 'when' must evaluate to boolean: {when_expr}")
                            if not cond:
                                log(f"      when: {when_expr} -> False (skipped)")
                                continue
                            log(f"      when: {when_expr} -> True")
                        if "use" in process:
                            last_sub = self._run_subsystem(
                                process,
                                state,
                                deltas,
                                params,
                                process_locals,
                                step_locals,
                                log,
                                round_idx,
                                step_idx,
                                process_idx,
                                resume_active,
                                resume_point,
                                decisions_ctx,
                            )
                            resume_active = False
                            if checkpoint_every == "subprocess" and last_sub is not None:
                                checkpoint(last_sub, "subprocess")
                            continue

                        effects = process.get("effects", [])
                        if process.get("log_only") and not effects:
                            log(f"      log-only process {process.get('id','<unnamed>')}")
                            resume_active = False
                            continue
                        for effect in effects:
                            target = effect["indicator"]
                            expr = effect["expression"]
                            expected_unit = effect.get("unit") or self._indicator_specs[target]["unit"]

                            variables = {k: v for k, v in state.items()}
                            variables.update(params)
                            variables.update(program_locals)
                            variables.update(step_locals)
                            variables.update(process_locals)
                            result = safe_eval(expr, variables, self.ureg, decisions=decisions_ctx)

                            if not isinstance(result, Quantity):
                                raise ValueError(f"Expression must return a quantity: {expr}")

                            try:
                                result_in_unit = result.to(expected_unit)
                            except Exception as exc:
                                raise ValueError(
                                    f"Expression unit mismatch for {target}: {result.units} vs {expected_unit}"
                                ) from exc

                            log(f"      effect {target} += {expr} -> {result_in_unit}")
                            deltas[target] = deltas.get(target, 0 * result_in_unit.units) + result_in_unit

                    for ind_id, delta in deltas.items():
                        before = state[ind_id]
                        state[ind_id] = state[ind_id] + delta
                        log(f"    apply {ind_id}: {before} + {delta} = {state[ind_id]}")

                    resume_active = False

                    if checkpoint_every == "process":
                        next_point = self._next_point(round_idx, step_idx, process_idx, steps)
                        checkpoint(next_point, "process")

                if stop_on_threshold:
                    stop = self._check_thresholds(state)
                    if stop:
                        snapshots.append(self._snapshot(round_idx, state))
                        return {
                            "snapshots": snapshots,
                            "stop_reason": stop,
                            "round": round_idx,
                        }

            snapshots.append(self._snapshot(round_idx, state))
            log(f"  snapshot round {round_idx}: {snapshots[-1].values}")
            if checkpoint_every == "round":
                next_point = self._next_point(round_idx, len(steps) - 1, len(steps[-1].get("processes", [])) - 1, steps)
                checkpoint(next_point, "round")
        except StopIteration:
            snapshots.append(self._snapshot(last_round_idx, state))
            log(f"  snapshot round {last_round_idx}: {snapshots[-1].values}")
            return {
                "snapshots": snapshots,
                "stop_reason": StopReason(type="paused"),
                "round": last_round_idx,
            }
        except DecisionRequired as dec:
            snapshots.append(self._snapshot(last_round_idx or 1, state))
            pending = {
                "id": dec.decision_id,
                "kind": dec.kind,
                "options": dec.options,
                "default": dec.default,
                "context": current_ctx,
            }
            if checkpoint_cb:
                cp = Checkpoint(
                    next_point=ResumePoint(
                        round=current_ctx["round"] or 1,
                        step=current_ctx["step_idx"],
                        process=current_ctx["process_idx"],
                    ),
                    values={k: v.magnitude for k, v in state.items()},
                    decisions=decisions,
                    pending_decision=pending,
                )
                checkpoint_cb(cp, "decision_required")
            return {
                "snapshots": snapshots,
                "stop_reason": StopReason(type="decision_required", decision_id=dec.decision_id),
                "pending_decision": pending,
                "round": last_round_idx or 1,
                "decisions": decisions,
            }

        return {
            "snapshots": snapshots,
            "stop_reason": StopReason(type="rounds"),
            "round": rounds,
        }

    def _snapshot(self, round_idx: int, state: Dict[str, Quantity]) -> Snapshot:
        values = {k: v.magnitude for k, v in state.items()}
        return Snapshot(round=round_idx, values=values)

    def _expand_subsystem(self, process: Dict[str, Any]) -> Dict[str, Any]:
        use_id = process.get("use")
        if use_id not in self._processes:
            raise ValueError(f"Unknown process: {use_id}")

        subsystem = self._processes[use_id]
        params = process.get("params", {})

        bound: Dict[str, str] = {}
        for param in subsystem.get("params", []):
            name = param["id"]
            param_type = param.get("type")
            expr_key = f"{name}_expr"
            ind_key = f"{name}_indicator"

            has_expr = expr_key in params
            has_ind = ind_key in params
            if has_expr == has_ind:
                raise ValueError(f"Subsystem {use_id}: provide exactly one of {expr_key} or {ind_key}")

            if has_ind:
                ind_id = params[ind_key]
                if ind_id not in self._indicator_specs:
                    raise ValueError(f"Subsystem {use_id}: unknown indicator {ind_id}")
                bound[name] = ind_id
            else:
                bound[name] = params[expr_key]

            if param_type == "indicator" and has_expr:
                raise ValueError(f"Subsystem {use_id}: {expr_key} not allowed for indicator param {name}")

        return {"program": subsystem, "bound": bound}

    def _run_subsystem(
        self,
        process: Dict[str, Any],
        state: Dict[str, Quantity],
        deltas: Dict[str, Quantity],
        params: Dict[str, Any],
        parent_process_locals: Dict[str, Any],
        parent_step_locals: Dict[str, Any],
        log,
        round_idx: int,
        step_idx: int,
        process_idx: int,
        resume_active: bool,
        resume_point: ResumePoint | None,
        decisions_ctx: DecisionContext,
    ) -> ResumePoint | None:
        expanded = self._expand_subsystem(process)
        subsystem = expanded["program"]
        bound = expanded["bound"]

        bound_values = self._build_bound_values(
            bound,
            state,
            params,
            {**parent_process_locals, **parent_step_locals},
            decisions_ctx,
        )

        steps = subsystem.get("steps", [])
        last_checkpoint: ResumePoint | None = None

        def should_run_sub(ss, sp) -> bool:
            if not resume_active or not resume_point:
                return True
            return (
                round_idx == resume_point.round
                and step_idx == resume_point.step
                and process_idx == resume_point.process
                and resume_point.sub_step == ss
                and resume_point.sub_process == sp
            )

        process_locals = self._eval_locals(
            subsystem.get("locals", []),
            state,
            params,
            {**parent_process_locals, **parent_step_locals, **bound_values},
            decisions_ctx,
        )
        for sub_step_idx, step in enumerate(steps):
            log(f"      used step {step.get('id', '<unnamed>')}")
            step_locals = self._eval_locals(
                step.get("locals", []),
                state,
                params,
                {**parent_process_locals, **parent_step_locals, **bound_values, **process_locals},
                decisions_ctx,
            )
            decisions_ctx.set_context(round_idx, step.get("id", "<unnamed>"), "")
            step_when = step.get("when")
            if step_when:
                variables = {k: v for k, v in state.items()}
                variables.update(params)
                variables.update(parent_process_locals)
                variables.update(parent_step_locals)
                variables.update(bound_values)
                variables.update(process_locals)
                variables.update(step_locals)
                cond = safe_eval(step_when, variables, self.ureg, decisions=decisions_ctx)
                if not isinstance(cond, bool):
                    raise ValueError(f"Step 'when' must evaluate to boolean: {step_when}")
                if not cond:
                    log(f"        step when: {step_when} -> False (skipped)")
                    if step.get("stop_on_false"):
                        raise StopIteration
                    continue
                log(f"        step when: {step_when} -> True")
            for sub_proc_idx, subproc in enumerate(step.get("processes", [])):
                log(f"        used process {subproc.get('id','<unnamed>')}")
                decisions_ctx.set_context(
                    round_idx, step.get("id", "<unnamed>"), subproc.get("id", "<unnamed>")
                )
                if resume_active and not should_run_sub(sub_step_idx, sub_proc_idx):
                    continue
                sub_when = subproc.get("when")
                if sub_when:
                    variables = {k: v for k, v in state.items()}
                    variables.update(params)
                    variables.update(parent_process_locals)
                    variables.update(parent_step_locals)
                    variables.update(bound_values)
                    variables.update(process_locals)
                    variables.update(step_locals)
                    cond = safe_eval(sub_when, variables, self.ureg, decisions=decisions_ctx)
                    if not isinstance(cond, bool):
                        raise ValueError(f"Process 'when' must evaluate to boolean: {sub_when}")
                    if not cond:
                        log(f"          when: {sub_when} -> False (skipped)")
                        continue
                    log(f"          when: {sub_when} -> True")
                if "use" in subproc:
                    resolved = dict(subproc)
                    resolved_params = self._resolve_params(subproc.get("params", {}), bound)
                    resolved["params"] = resolved_params
                    self._run_subsystem(
                        resolved,
                        state,
                        deltas,
                        params,
                        {**parent_process_locals, **process_locals},
                        step_locals,
                        log,
                        round_idx,
                        step_idx,
                        process_idx,
                        resume_active,
                        resume_point,
                        decisions_ctx,
                    )
                    resume_active = False
                    continue
                for effect in subproc.get("effects", []):
                    target = effect["indicator"].format(**bound)
                    expr = effect["expression"].format(**bound)
                    expected_unit = effect.get("unit") or self._indicator_specs[target]["unit"]

                    variables = {k: v for k, v in state.items()}
                    variables.update(params)
                    variables.update(parent_process_locals)
                    variables.update(parent_step_locals)
                    variables.update(bound_values)
                    variables.update(process_locals)
                    variables.update(step_locals)
                    result = safe_eval(expr, variables, self.ureg, decisions=decisions_ctx)

                    if not isinstance(result, Quantity):
                        raise ValueError(f"Expression must return a quantity: {expr}")

                    try:
                        result_in_unit = result.to(expected_unit)
                    except Exception as exc:
                        raise ValueError(
                            f"Expression unit mismatch for {target}: {result.units} vs {expected_unit}"
                        ) from exc

                    log(f"          effect {target} += {expr} -> {result_in_unit}")
                    deltas[target] = deltas.get(target, 0 * result_in_unit.units) + result_in_unit
                last_checkpoint = ResumePoint(
                    round=round_idx,
                    step=step_idx,
                    process=process_idx,
                    sub_step=sub_step_idx,
                    sub_process=sub_proc_idx,
                )
                resume_active = False
        return last_checkpoint

    def _build_params(self, values: Dict[str, Any]) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        for name, spec in self._system_params.items():
            if name not in values:
                continue
            val = values[name]
            unit = spec.get("unit")
            if unit:
                params[name] = val * self.ureg(unit)
            else:
                params[name] = val
        return params

    def _build_bound_values(
        self,
        bound: Dict[str, str],
        state: Dict[str, Quantity],
        params: Dict[str, Any],
        parent_locals: Dict[str, Any],
        decisions_ctx: DecisionContext,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        env = {k: v for k, v in state.items()}
        env.update(params)
        env.update(parent_locals)
        for name, ref in bound.items():
            if ref in self._indicator_specs:
                out[name] = state[ref]
            else:
                out[name] = safe_eval(ref, env, self.ureg, decisions=decisions_ctx)
            env[name] = out[name]
        return out

    def _resolve_params(self, params_map: Dict[str, Any], bound: Dict[str, str]) -> Dict[str, Any]:
        if not params_map:
            return {}
        out: Dict[str, Any] = {}
        for key, val in params_map.items():
            if isinstance(val, str) and val in bound:
                out[key] = bound[val]
            else:
                out[key] = val
        return out

    def _eval_locals(
        self,
        locals_spec: List[Dict[str, Any]],
        state: Dict[str, Quantity],
        params: Dict[str, Any],
        parent_locals: Dict[str, Any],
        decisions_ctx: DecisionContext,
    ) -> Dict[str, Any]:
        if not locals_spec:
            return {}
        env = {k: v for k, v in state.items()}
        env.update(params)
        env.update(parent_locals)
        out: Dict[str, Any] = {}
        for item in locals_spec:
            name = item["id"]
            expr = item["expression"]
            val = safe_eval(expr, env, self.ureg, decisions=decisions_ctx)
            out[name] = val
            env[name] = val
        return out

    def _next_point(self, round_idx: int, step_idx: int, process_idx: int, steps: List[Dict[str, Any]]) -> ResumePoint:
        next_round = round_idx
        next_step = step_idx
        next_process = process_idx + 1

        if next_process >= len(steps[step_idx].get("processes", [])):
            next_step += 1
            next_process = 0
        if next_step >= len(steps):
            next_round += 1
            next_step = 0
            next_process = 0
        return ResumePoint(round=next_round, step=next_step, process=next_process)
