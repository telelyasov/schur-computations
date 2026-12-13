"""Проверки ввода, краткой сводки и восстановления из JSON."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import sympy as sp

from demo import example, main, reconstruct_file, user_input
from expressions import expression
from symbols import x

EXAMPLE = Path(__file__).resolve().parents[1] / "example.json"


class InputTests(unittest.TestCase):
    def test_exact_expressions(self):
        self.assertEqual(expression("3*x/2", x), sp.Rational(3, 2) * x)
        self.assertEqual(expression("sin(x)/(1-x)", x), sp.sin(x) / (1 - x))
        self.assertEqual(user_input(EXAMPLE), example("cusp"))

    def test_forbidden_expressions(self):
        for value in (0.25, "0.25", "x + Y", "x.diff()", "other(x)", "1/0", "x^2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                expression(value, x)

    def test_json_round_trip(self):
        with TemporaryDirectory() as folder:
            report = Path(folder) / "result.json"
            restored = Path(folder) / "restored.json"
            stream = io.StringIO()
            with redirect_stdout(stream):
                main(
                    [
                        "--input",
                        str(EXAMPLE),
                        "--depth",
                        "4",
                        "--summary",
                        "--frames",
                        "--output",
                        str(report),
                    ]
                )
            self.assertIn("X**2 - Y**3", stream.getvalue())
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertIn("wave_H", data)
            self.assertEqual(data["characteristic"], "(X**2 - Y**3)**2")
            main(["--reconstruct", str(report), "--output", str(restored)])
            result = json.loads(restored.read_text(encoding="utf-8"))
            self.assertEqual(result["depth"], 4)
            for name in ("reconstructed_P", "reconstructed_Q"):
                self.assertEqual(result[name], data[name])
            with self.assertRaises(ValueError):
                reconstruct_file(report, depth=5)

    def test_without_curve(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            main(["--example", "nonreduced"])
        data = json.loads(stream.getvalue())
        self.assertEqual(data["minimal"], "(X**2 - Y**3)**2")
        self.assertNotIn("residual_series", data)
