"""Arithmetic on an explicit AST allowlist. No eval, no names, bounded exponents."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable

_BIN: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_FUNCS: dict[str, Callable[..., float]] = {"max": max, "min": min, "round": round, "abs": abs}


class CalculatorError(ValueError):
    pass


def _eval(node: ast.expr) -> float:
    match node:
        case ast.Constant(value=bool()):
            raise CalculatorError("booleans are not numbers")
        case ast.Constant(value=int() | float() as value):
            return value
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_eval(operand)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BIN:
            a, b = _eval(left), _eval(right)
            if isinstance(op, ast.Pow) and (abs(b) > 10 or abs(a) > 1e6):
                raise CalculatorError("exponent out of range")
            return _BIN[type(op)](a, b)
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _FUNCS and args:
            return float(_FUNCS[name](*[_eval(a) for a in args]))
        case _:
            raise CalculatorError(f"unsupported expression: {ast.dump(node)[:60]}")


def calculate(expression: str) -> float:
    if len(expression) > 200:
        raise CalculatorError("expression too long")
    try:
        value = _eval(ast.parse(expression.strip(), mode="eval").body)
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError, RecursionError) as exc:
        raise CalculatorError(f"cannot evaluate {expression!r}: {exc}") from exc
    if isinstance(value, complex):
        raise CalculatorError("result is not a real number")
    return round(value, 6)


def format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)
