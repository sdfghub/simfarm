from __future__ import annotations

from dataclasses import dataclass
from string import Formatter
from typing import Any, Dict, List, Tuple

from pint import Quantity

from .dsl import extract_names, safe_eval
from .units import build_unit_registry


@dataclass
class ValidationReport:
    errors: List[str]
    warnings: List[str]

    def ok(self) -> bool:
        return not self.errors


def _path(path: str) -> str:
    return path


def validate_all(
    run_data: Dict[str, Any],
    system_data: Dict[str, Any],
    indicators_data: Dict[str, Any],
) -> ValidationReport:
    errors: List[str] = []
    warnings: List[str] = []
    ureg = build_unit_registry()

    indicators = indicators_data.get("indicators") or []
    indicator_ids = [i.get("id") for i in indicators]

    if len(set(indicator_ids)) != len(indicator_ids):
        errors.append(_path("indicators.yaml: duplicate indicator id"))

    indicator_specs = {i["id"]: i for i in indicators if "id" in i}

    # Indicator checks
    for ind_id, spec in indicator_specs.items():
        if "unit" not in spec:
            errors.append(_path(f"indicators.yaml: {ind_id} missing unit"))
            continue
        try:
            ureg(spec["unit"])
        except Exception as exc:
            errors.append(_path(f"indicators.yaml: {ind_id} invalid unit '{spec['unit']}' ({exc})"))

        thresholds = spec.get("thresholds", {})
        if thresholds:
            min_v = thresholds.get("min")
            max_v = thresholds.get("max")
            if min_v is not None and max_v is not None and min_v > max_v:
                errors.append(_path(f"indicators.yaml: {ind_id} thresholds min>max"))

        if spec.get("constraints", {}).get("integer"):
            init = spec.get("initial")
            if init is not None and int(init) != init:
                errors.append(_path(f"indicators.yaml: {ind_id} initial not integer"))

    program = system_data.get("program", system_data)
    processes = {s["id"]: s for s in system_data.get("_processes", [])}
    fmt = Formatter()
    system_params_specs = {p["id"]: p for p in program.get("params", [])}
    system_params = set(system_params_specs.keys())
    program_locals = _validate_locals(
        program.get("locals", []),
        set(indicator_specs.keys()) | system_params,
        errors,
        "system.yaml: program locals",
    )

    # Subsystem checks
    for sub_id, sub in processes.items():
        params = [p["id"] for p in sub.get("params", [])]
        sub_program_locals = _validate_locals(
            sub.get("locals", []),
            set(params),
            errors,
            f"processes: {sub_id} program locals",
        )
        if not sub.get("steps"):
            errors.append(_path(f"processes: {sub_id} missing steps"))
            continue
        for step in sub.get("steps", []):
            step_locals = _validate_locals(
                step.get("locals", []),
                set(params) | sub_program_locals,
                errors,
                f"processes: {sub_id} step {step.get('id','<unknown>')} locals",
            )
            step_when = step.get("when")
            if step_when:
                names = extract_names(step_when)
                unknown = names.difference(params).difference(sub_program_locals).difference(step_locals)
                if unknown:
                    errors.append(_path(f"processes: {sub_id} step {step.get('id','<unknown>')} when uses unknown {sorted(unknown)}"))
            for process in step.get("processes", []):
                process_locals = _validate_locals(
                    process.get("locals", []),
                    set(params) | sub_program_locals | step_locals,
                    errors,
                    f"processes: {sub_id} step {step.get('id','<unknown>')} process {process.get('id','<unknown>')} locals",
                )
                process_when = process.get("when")
                if process_when:
                    names = extract_names(process_when)
                    unknown = names.difference(params).difference(sub_program_locals).difference(step_locals).difference(process_locals)
                    if unknown:
                        errors.append(_path(f"processes: {sub_id} process {process.get('id','<unknown>')} when uses unknown {sorted(unknown)}"))
                if "use" in process:
                    use_id = process.get("use")
                    if use_id not in processes:
                        errors.append(_path(f"processes: {sub_id} process {process.get('id','<unknown>')} unknown process {use_id}"))
                        continue
                    params_map = process.get("params", {})
                    for param in processes[use_id].get("params", []):
                        name = param["id"]
                        expr_key = f"{name}_expr"
                        ind_key = f"{name}_indicator"
                        if (expr_key in params_map) == (ind_key in params_map):
                            errors.append(_path(f"processes: {sub_id} process {use_id} requires exactly one of {expr_key} or {ind_key}"))
                        if ind_key in params_map:
                            ind_val = params_map[ind_key]
                            if ind_val not in params:
                                errors.append(
                                    _path(
                                        f"processes: {sub_id} process {use_id} param {ind_key} unknown indicator {ind_val}"
                                    )
                                )
                        if expr_key in params_map:
                            names = extract_names(params_map[expr_key])
                            unknown = names.difference(params).difference(sub_program_locals).difference(step_locals).difference(process_locals)
                            if unknown:
                                errors.append(_path(f"processes: {sub_id} process {use_id} param {expr_key} uses unknown {sorted(unknown)}"))
                    continue
                for effect in process.get("effects", []):
                    indicator_tmpl = effect.get("indicator")
                    expr_tmpl = effect.get("expression")
                    if not indicator_tmpl or not expr_tmpl:
                        errors.append(_path(f"processes: {sub_id} effect missing indicator/expression"))
                        continue

                    # Indicator template must be a single param field: "{stock}"
                    fields = [fname for _, fname, _, _ in fmt.parse(indicator_tmpl) if fname]
                    if len(fields) != 1 or indicator_tmpl.strip() != f"{{{fields[0]}}}":
                        errors.append(
                            _path(f"processes: {sub_id} effect indicator must be a single param field")
                        )
                    elif fields[0] not in params:
                        errors.append(
                            _path(f"processes: {sub_id} effect indicator uses unknown param {fields[0]}")
                        )

                    # Expression template should only reference params
                    expr_for_check = expr_tmpl
                    for field in [fname for _, fname, _, _ in fmt.parse(expr_tmpl) if fname]:
                        expr_for_check = expr_for_check.replace(f"{{{field}}}", field)
                    names = extract_names(expr_for_check)
                    unknown = names.difference(params).difference(sub_program_locals).difference(step_locals).difference(process_locals)
                    if unknown:
                        errors.append(
                            _path(f"processes: {sub_id} expression uses unknown names {sorted(unknown)}")
                        )

    # System structure
    steps = program.get("steps", [])
    for step in steps:
        if "id" not in step:
            errors.append(_path("system.yaml: step missing id"))
        step_locals = _validate_locals(
            step.get("locals", []),
            set(indicator_specs.keys()) | system_params | program_locals,
            errors,
            f"system.yaml: step {step.get('id','<unknown>')} locals",
        )
        step_when = step.get("when")
        if step_when:
            names = extract_names(step_when)
            unknown = (
                names.difference(indicator_specs.keys())
                .difference(system_params)
                .difference(program_locals)
                .difference(step_locals)
            )
            if unknown:
                errors.append(_path(f"system.yaml: step {step.get('id','<unknown>')} when uses unknown {sorted(unknown)}"))
        step_processes = step.get("processes", [])
        for process in step_processes:
            if "use" in process and "effects" in process:
                errors.append(_path(f"system.yaml: process {process.get('id','<unknown>')} has both use and effects"))
                continue
            if "use" not in process and "effects" not in process and not process.get("log_only"):
                errors.append(_path(f"system.yaml: process {process.get('id','<unknown>')} missing effects"))
                continue
            process_locals = _validate_locals(
                process.get("locals", []),
                set(indicator_specs.keys()) | system_params | program_locals | step_locals,
                errors,
                f"system.yaml: step {step.get('id','<unknown>')} process {process.get('id','<unknown>')} locals",
            )
            if "use" in process:
                use_id = process.get("use")
                if use_id not in processes:
                    errors.append(
                        _path(f"system.yaml: process {process.get('id','<unknown>')} unknown process {use_id}")
                    )
                    continue
                params = process.get("params", {})
                for param in processes[use_id].get("params", []):
                    name = param["id"]
                    expr_key = f"{name}_expr"
                    ind_key = f"{name}_indicator"
                    if (expr_key in params) == (ind_key in params):
                        errors.append(
                            _path(
                                f"system.yaml: process {use_id} requires exactly one of {expr_key} or {ind_key}"
                            )
                        )
                    if ind_key in params and params[ind_key] not in indicator_specs:
                        errors.append(
                            _path(
                                f"system.yaml: process {use_id} param {ind_key} unknown indicator {params[ind_key]}"
                            )
                        )
                    if expr_key in params:
                        names = extract_names(params[expr_key])
                        unknown = (
                            names.difference(indicator_specs.keys())
                            .difference(system_params)
                            .difference(program_locals)
                            .difference(step_locals)
                            .difference(process_locals)
                        )
                        if unknown:
                            errors.append(_path(f"system.yaml: process {use_id} param {expr_key} uses unknown {sorted(unknown)}"))
                continue
            when_expr = process.get("when")
            if when_expr:
                names = extract_names(when_expr)
                unknown = (
                    names.difference(indicator_specs.keys())
                    .difference(system_params)
                    .difference(program_locals)
                    .difference(step_locals)
                    .difference(process_locals)
                )
                if unknown:
                    errors.append(
                        _path(f"system.yaml: process {process.get('id','<unknown>')} when uses unknown {sorted(unknown)}")
                    )
            for effect in process.get("effects", []):
                target = effect.get("indicator")
                if not target:
                    errors.append(_path("system.yaml: effect missing indicator"))
                    continue
                if target not in indicator_specs:
                    errors.append(_path(f"system.yaml: effect target {target} not in indicators"))
                    continue
                expr = effect.get("expression")
                unit = effect.get("unit")
                if expr is None or unit is None:
                    errors.append(_path(f"system.yaml: effect {target} missing expression/unit"))
                    continue

                # Check expression references
                names = extract_names(expr)
                unknown = (
                    names.difference(indicator_specs.keys())
                    .difference(system_params)
                    .difference(program_locals)
                    .difference(step_locals)
                    .difference(process_locals)
                )
                if unknown:
                    errors.append(_path(f"system.yaml: effect {target} uses unknown {sorted(unknown)}"))
                    continue

                # Check unit compatibility
                variables = {
                    k: (1 * ureg(spec["unit"])) for k, spec in indicator_specs.items() if "unit" in spec
                }
                try:
                    result = safe_eval(expr, variables, ureg)
                except Exception as exc:
                    errors.append(_path(f"system.yaml: effect {target} invalid expression ({exc})"))
                    continue
                if not isinstance(result, Quantity):
                    errors.append(_path(f"system.yaml: effect {target} expression is not a quantity"))
                    continue
                try:
                    result.to(unit)
                except Exception as exc:
                    errors.append(
                        _path(f"system.yaml: effect {target} unit mismatch {result.units} vs {unit} ({exc})")
                    )
                    continue
                try:
                    ureg(unit)
                except Exception as exc:
                    errors.append(_path(f"system.yaml: effect {target} invalid unit '{unit}' ({exc})"))
                    continue

                target_unit = indicator_specs[target].get("unit")
                if target_unit and target_unit != unit:
                    errors.append(
                        _path(f"system.yaml: effect {target} unit {unit} does not match indicator unit {target_unit}")
                    )

    # Run checks
    run_params = run_data.get("params", {})
    rounds = run_data.get("rounds", run_params.get("rounds"))
    if rounds is None or int(rounds) <= 0:
        errors.append(_path("run.yaml: rounds must be > 0"))

    # System params presence and units
    for name, spec in system_params_specs.items():
        if name not in run_params and name not in run_data:
            errors.append(_path(f"run.yaml: missing param {name}"))
        unit = spec.get("unit")
        if unit:
            try:
                ureg(unit)
            except Exception as exc:
                errors.append(_path(f"system.yaml: param {name} invalid unit '{unit}' ({exc})"))

    initial_values = run_data.get("initial_values", {})
    for key in initial_values.keys():
        if key not in indicator_specs:
            errors.append(_path(f"run.yaml: initial_values unknown indicator {key}"))

    for ind_id, spec in indicator_specs.items():
        if ind_id not in initial_values and spec.get("initial") is None:
            errors.append(_path(f"run.yaml: missing initial value for {ind_id}"))

        if spec.get("constraints", {}).get("integer"):
            val = initial_values.get(ind_id, spec.get("initial"))
            if val is not None and int(val) != val:
                errors.append(_path(f"run.yaml: {ind_id} initial not integer"))

    return ValidationReport(errors=errors, warnings=warnings)


def _validate_locals(locals_spec, allowed, errors, context) -> set[str]:
    out: set[str] = set()
    scope = set(allowed)
    for item in locals_spec or []:
        name = item.get("id")
        expr = item.get("expression")
        if not name or expr is None:
            errors.append(_path(f"{context}: local missing id/expression"))
            continue
        names = extract_names(expr)
        unknown = names.difference(scope)
        if unknown:
            errors.append(_path(f"{context}: local {name} uses unknown {sorted(unknown)}"))
        out.add(name)
        scope.add(name)
    return out
