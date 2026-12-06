"""Restricted equation consistency checker for K/A/R.

Checks equations using an explicitly supplied variable value.
This does not prove full reasoning or word-problem correctness.
"""

import ast
import re
from decimal import Decimal
from fractions import Fraction


def equation_values(equation, variable, answer):
    if not re.fullmatch(r"[A-Za-z]", variable):
        raise ValueError("Variable must be one letter")

    if len(equation) > 256:
        raise ValueError("Equation too long")

    parts = (
        equation
        .replace("$", "")
        .replace("×", "*")
        .split("=")
    )

    if len(parts) < 2 or any(not p.strip() for p in parts):
        raise ValueError("Expected a complete equation")

    variable_value = Fraction(Decimal(str(answer)))

    def compute(source):
        source = re.sub(
            rf"(?<=\d)(?={re.escape(variable)}\b)",
            "*",
            source
        )

        try:
            root = ast.parse(source.strip(), mode="eval")
        except SyntaxError as exc:
            raise ValueError(
                "Unsupported equation syntax"
            ) from exc

        if sum(1 for _ in ast.walk(root)) > 60:
            raise ValueError("Equation too complex")

        def walk(node):
            if isinstance(node, ast.Expression):
                return walk(node.body)

            if (
                isinstance(node, ast.Constant)
                and type(node.value) in (int, float)
            ):
                return Fraction(Decimal(str(node.value)))

            if (
                isinstance(node, ast.Name)
                and node.id == variable
            ):
                return variable_value

            if (
                isinstance(node, ast.UnaryOp)
                and isinstance(node.op, ast.USub)
            ):
                return -walk(node.operand)

            if isinstance(node, ast.BinOp):
                left = walk(node.left)
                right = walk(node.right)

                if isinstance(node.op, ast.Add):
                    return left + right

                if isinstance(node.op, ast.Sub):
                    return left - right

                if isinstance(node.op, ast.Mult):
                    return left * right

                if isinstance(node.op, ast.Div) and right != 0:
                    return left / right

            raise ValueError("Unsupported expression")

        return walk(root)

    return [compute(part) for part in parts]


def equation_holds(equation, variable, answer):
    values = equation_values(equation, variable, answer)

    return all(
        value == values[0]
        for value in values[1:]
    )
