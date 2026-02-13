from __future__ import annotations

import ast
import random
from typing import Any, Dict

from pint import Quantity, UnitRegistry


class ExpressionError(ValueError):
    pass


class DecisionRequired(ExpressionError):
    def __init__(self, decision_id: str, kind: str, options: list[str] | None = None, default: Any = None):
        super().__init__(f"Decision required: {decision_id}")
        self.decision_id = decision_id
        self.kind = kind
        self.options = options or []
        self.default = default


class DecisionContext:
    def __init__(self, mode: str = "auto", values: Dict[str, Any] | None = None):
        self.mode = mode
        self.values = values or {}
        self.round = 0
        self.step_id = ""
        self.process_id = ""

    def set_context(self, round_idx: int, step_id: str, process_id: str) -> None:
        self.round = round_idx
        self.step_id = step_id or ""
        self.process_id = process_id or ""

    def _scoped_id(self, decision_id: str, scope: str) -> str:
        if scope == "global":
            return decision_id
        if scope == "round":
            return f"{decision_id}@round={self.round}"
        if scope == "invocation":
            return (
                f"{decision_id}@round={self.round}"
                f":step={self.step_id}"
                f":process={self.process_id}"
            )
        raise ExpressionError(f"Unknown decision scope: {scope}")

    def _get(self, decision_id: str, scope: str) -> Any | None:
        return self.values.get(self._scoped_id(decision_id, scope))

    def decision_bool(self, decision_id: str, default: bool | None = None, scope: str = "global") -> bool:
        scoped_id = self._scoped_id(decision_id, scope)
        val = self._get(decision_id, scope)
        if val is not None:
            if isinstance(val, bool):
                return val
            raise ExpressionError(f"Decision {scoped_id} expects bool")
        if self.mode == "iterative":
            raise DecisionRequired(scoped_id, "bool", default=default)
        if default is None:
            return random.random() > 0.5
        return default

    def decision_number(
        self,
        decision_id: str,
        default: float | int | None = None,
        scope: str = "global",
    ) -> float | int:
        scoped_id = self._scoped_id(decision_id, scope)
        val = self._get(decision_id, scope)
        if val is not None:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return val
            raise ExpressionError(f"Decision {scoped_id} expects number")
        if self.mode == "iterative":
            raise DecisionRequired(scoped_id, "number", default=default)
        if default is None:
            raise ExpressionError(f"Missing decision value for {decision_id}")
        return default

    def decision_enum(
        self,
        decision_id: str,
        options: list[str],
        default: str | None = None,
        scope: str = "global",
    ) -> str:
        scoped_id = self._scoped_id(decision_id, scope)
        val = self._get(decision_id, scope)
        if val is not None:
            if isinstance(val, str) and val in options:
                return val
            raise ExpressionError(f"Decision {scoped_id} expects one of {options}")
        if self.mode == "iterative":
            raise DecisionRequired(scoped_id, "enum", options=options, default=default)
        if default is None:
            if not options:
                raise ExpressionError(f"Decision {decision_id} has empty options")
            idx = int(random.random() * len(options))
            return options[idx]
        if default not in options:
            raise ExpressionError(f"Default for {decision_id} not in options")
        return default


ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Call,
    ast.Compare,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
)


def _rand(ureg: UnitRegistry, a: Any, b: Any) -> Any:
    if isinstance(a, Quantity) and isinstance(b, Quantity):
        try:
            b_conv = b.to(a.units)
        except Exception as exc:
            raise ExpressionError("rand() arguments must have compatible units") from exc
        low = a.magnitude
        high = b_conv.magnitude
        return (low + (high - low) * random.random()) * a.units
    if isinstance(a, Quantity) or isinstance(b, Quantity):
        raise ExpressionError("rand() cannot mix unit and non-unit arguments")
    return a + (b - a) * random.random()

def _max(*args: Any) -> Any:
    if not args:
        raise ExpressionError("max() requires at least one argument")
    return max(args)


def _min(*args: Any) -> Any:
    if not args:
        raise ExpressionError("min() requires at least one argument")
    return min(args)


def safe_eval(
    expr: str,
    variables: Dict[str, Any],
    ureg: UnitRegistry,
    decisions: DecisionContext | None = None,
) -> Any:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"Invalid expression: {expr}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ExpressionError(f"Unsupported expression element: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in {
                "rand",
                "max",
                "min",
                "decision_bool",
                "decision_number",
                "decision_enum",
                "decision_bool_global",
                "decision_bool_round",
                "decision_bool_invocation",
                "decision_number_global",
                "decision_number_round",
                "decision_number_invocation",
                "decision_enum_global",
                "decision_enum_round",
                "decision_enum_invocation",
            }:
                raise ExpressionError(
                    "Only rand, max, min and decision_* functions are allowed"
                )

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ExpressionError(f"Unknown variable: {node.id}")
            return variables[node.id]
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
            if isinstance(node.op, ast.Mod):
                return left % right
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return +operand
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op, comparator in zip(node.ops, node.comparators):
                right = _eval(comparator)
                if isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                elif isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                else:
                    raise ExpressionError(f"Unsupported comparator: {type(op).__name__}")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(_eval(v) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(_eval(v) for v in node.values)
        if isinstance(node, ast.Call):
            args = [_eval(a) for a in node.args]
            func = node.func.id
            if func == "rand":
                return _rand(ureg, *args)
            if func == "max":
                return _max(*args)
            if func == "min":
                return _min(*args)
            if decisions is None:
                raise ExpressionError("Decision functions require decision context")
            if func == "decision_bool":
                if len(args) == 1:
                    return decisions.decision_bool(args[0], None, scope="global")
                if len(args) == 2:
                    return decisions.decision_bool(args[0], args[1], scope="global")
                raise ExpressionError("decision_bool(id[, default])")
            if func == "decision_bool_global":
                if len(args) == 1:
                    return decisions.decision_bool(args[0], None, scope="global")
                if len(args) == 2:
                    return decisions.decision_bool(args[0], args[1], scope="global")
                raise ExpressionError("decision_bool_global(id[, default])")
            if func == "decision_bool_round":
                if len(args) == 1:
                    return decisions.decision_bool(args[0], None, scope="round")
                if len(args) == 2:
                    return decisions.decision_bool(args[0], args[1], scope="round")
                raise ExpressionError("decision_bool_round(id[, default])")
            if func == "decision_bool_invocation":
                if len(args) == 1:
                    return decisions.decision_bool(args[0], None, scope="invocation")
                if len(args) == 2:
                    return decisions.decision_bool(args[0], args[1], scope="invocation")
                raise ExpressionError("decision_bool_invocation(id[, default])")
            if func == "decision_number":
                if len(args) == 1:
                    return decisions.decision_number(args[0], None, scope="global")
                if len(args) == 2:
                    return decisions.decision_number(args[0], args[1], scope="global")
                raise ExpressionError("decision_number(id[, default])")
            if func == "decision_number_global":
                if len(args) == 1:
                    return decisions.decision_number(args[0], None, scope="global")
                if len(args) == 2:
                    return decisions.decision_number(args[0], args[1], scope="global")
                raise ExpressionError("decision_number_global(id[, default])")
            if func == "decision_number_round":
                if len(args) == 1:
                    return decisions.decision_number(args[0], None, scope="round")
                if len(args) == 2:
                    return decisions.decision_number(args[0], args[1], scope="round")
                raise ExpressionError("decision_number_round(id[, default])")
            if func == "decision_number_invocation":
                if len(args) == 1:
                    return decisions.decision_number(args[0], None, scope="invocation")
                if len(args) == 2:
                    return decisions.decision_number(args[0], args[1], scope="invocation")
                raise ExpressionError("decision_number_invocation(id[, default])")
            if func == "decision_enum":
                if len(args) == 2:
                    return decisions.decision_enum(args[0], args[1], None, scope="global")
                if len(args) == 3:
                    return decisions.decision_enum(args[0], args[1], args[2], scope="global")
                raise ExpressionError("decision_enum(id, options[, default])")
            if func == "decision_enum_global":
                if len(args) == 2:
                    return decisions.decision_enum(args[0], args[1], None, scope="global")
                if len(args) == 3:
                    return decisions.decision_enum(args[0], args[1], args[2], scope="global")
                raise ExpressionError("decision_enum_global(id, options[, default])")
            if func == "decision_enum_round":
                if len(args) == 2:
                    return decisions.decision_enum(args[0], args[1], None, scope="round")
                if len(args) == 3:
                    return decisions.decision_enum(args[0], args[1], args[2], scope="round")
                raise ExpressionError("decision_enum_round(id, options[, default])")
            if func == "decision_enum_invocation":
                if len(args) == 2:
                    return decisions.decision_enum(args[0], args[1], None, scope="invocation")
                if len(args) == 3:
                    return decisions.decision_enum(args[0], args[1], args[2], scope="invocation")
                raise ExpressionError("decision_enum_invocation(id, options[, default])")

        raise ExpressionError(f"Unsupported expression element: {type(node).__name__}")

    return _eval(tree)


def extract_names(expr: str) -> set[str]:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"Invalid expression: {expr}") from exc

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
    # Filter out allowed function names
    names.difference_update(
        {
            "rand",
            "max",
            "min",
            "decision_bool",
            "decision_number",
            "decision_enum",
            "decision_bool_global",
            "decision_bool_round",
            "decision_bool_invocation",
            "decision_number_global",
            "decision_number_round",
            "decision_number_invocation",
            "decision_enum_global",
            "decision_enum_round",
            "decision_enum_invocation",
        }
    )
    return names
