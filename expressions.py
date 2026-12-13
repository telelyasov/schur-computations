"""Чтение точных арифметических выражений из JSON без выполнения кода Python."""

import ast
import operator

import sympy as sp

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "atan": sp.atan,
    "asin": sp.asin,
    "acos": sp.acos,
}


def expression(value, *variables):
    """Разобрать целое число или строку с указанными переменными и константами."""
    names = {str(v): v for v in variables}
    names.update(pi=sp.pi, E=sp.E, I=sp.I)

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return sp.Integer(node.value)
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            term = visit(node.operand)
            return -term if isinstance(node.op, ast.USub) else term
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](visit(node.left), visit(node.right))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS
            and len(node.args) == 1
            and not node.keywords
        ):
            return _FUNCTIONS[node.func.id](visit(node.args[0]))
        raise ValueError(
            f"Недопустимое выражение {value!r}. Дроби записывайте как 3/4, степени как x**2."
        )

    if type(value) is int:
        return sp.Integer(value)
    if not isinstance(value, str):
        raise ValueError(
            f"Ожидалось целое число или строка с точным выражением, получено {value!r}"
        )
    try:
        tree = ast.parse(value.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Ошибка в выражении {value!r}") from exc
    result = visit(tree.body)
    if result.has(sp.zoo, sp.oo, -sp.oo, sp.nan, sp.Float):
        raise ValueError(f"Выражение {value!r} не даёт точного конечного значения")
    return result
