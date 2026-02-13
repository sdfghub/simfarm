from __future__ import annotations

import ast
import random
from typing import Any, Dict

from pint import Quantity, UnitRegistry


class ExpressionError(ValueError):
    pass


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


def safe_eval(expr: str, variables: Dict[str, Any], ureg: UnitRegistry) -> Any:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"Invalid expression: {expr}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ExpressionError(f"Unsupported expression element: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in {"rand", "max", "min"}:
                raise ExpressionError("Only rand(a,b), max(...), min(...) are allowed as functions")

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
    names.difference_update({"rand", "max", "min"})
    return names
