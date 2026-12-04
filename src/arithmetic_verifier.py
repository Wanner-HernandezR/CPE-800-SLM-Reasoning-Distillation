"""Experimental arithmetic-consistency checker.

Detects candidate numerical inconsistencies.
Does not verify logical reasoning or word-problem semantics.
"""

import ast
import operator
import re
from decimal import Decimal

NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

PATTERN = re.compile(
    rf"(?<![\w.,/%+\-*/×])"
    rf"(?P<lhs>{NUM}(?:\s*[+\-*/x×]\s*{NUM})+)"
    rf"\s*=\s*\$?(?P<rhs>-?{NUM}(?:\s*/\s*{NUM})?)"
    rf"(?:\s*%)?(?![\w.,/%+\-*/×])"
)

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv
}


def calculate(expression):
    expression = (
        expression.replace(",", "")
        .replace("×", "*")
        .replace("x", "*")
    )

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)

        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float):
                return Decimal(str(node.value))

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -walk(node.operand)

        if isinstance(node, ast.BinOp):
            operation = OPS.get(type(node.op))
            if operation is not None:
                return operation(
                    walk(node.left),
                    walk(node.right)
                )

        raise ValueError("Unsupported expression")

    return walk(ast.parse(expression, mode="eval"))


def find_arithmetic_flags(response):
    flags = []

    for match in PATTERN.finditer(response):
        if "%" in match.group(0):
            continue

        try:
            calculated = calculate(match.group("lhs"))
            stated = calculate(match.group("rhs"))
        except (
            ValueError,
            SyntaxError,
            ArithmeticError
        ):
            continue

        tolerance = max(
            Decimal("0.02"),
            abs(stated) * Decimal("0.001")
        )

        if abs(calculated - stated) > tolerance:
            flags.append({
                "equation": match.group(0),
                "calculated": str(calculated),
                "stated": str(stated)
            })

    return flags
