"""Проверки алгебры символов, деления и восстановления операторов."""

import unittest

import sympy as sp

from schur import check_pair, classify, differential_product, reconstruct, residual_from_parameters
from spectral import right_divide
from symbols import Algebra, X, Y, x


class SymbolTests(unittest.TestCase):
    def test_leibniz_rule(self):
        """При композиции A∂ и B∂² производная действует и на матрицу B."""
        ring = Algebra(2, 3)
        A = sp.Matrix([[x, 1], [0, x**2]])
        B = sp.Matrix([[0, x], [x**2, 1]])
        left, right = {1: A}, {2: B}
        expected = {3: A * B, 2: A * B.diff(x)}
        self.assertEqual(differential_product(left, right), expected)
        product = ring.mul(ring.encode(left), ring.encode(right))
        self.assertEqual(ring.decode(product), expected)

    def test_weyl_relation(self):
        """Вложение сохраняет соотношение [∂, x] = 1 при разных периодах."""
        for m, n in [(1, 1), (2, 3), (3, 2)]:
            with self.subTest(m=m, n=n):
                ring = Algebra(m, n)
                self.assertEqual(ring.delta(ring.shift(1)), ring.shift(0))

    def test_divided_powers(self):
        """x E₀₁ ∂² переводит e₄ v₁ в 3 e₃ v₀ и обнуляет e₁ v₁."""
        ring = Algebra(2, 3)
        symbol = ring.encode({2: sp.Matrix([[0, x], [0, 0]])})
        self.assertEqual(ring.apply_basis(symbol, 2 * 4 + 1), {2 * 3: 3})
        self.assertEqual(ring.apply_basis(symbol, 2 * 1 + 1), {})

    def test_exact_input(self):
        """Числа с плавающей точкой нарушают точность символьного расчёта."""
        with self.assertRaises(ValueError):
            Algebra(1, 1).encode({0: [[0.5]]})


class OperatorTests(unittest.TestCase):
    def test_right_division(self):
        """Для Q = ∂² + xN верно ∂³ = ∂Q − xN∂ − N."""
        I = sp.eye(2)
        N = sp.Matrix([[0, 1], [0, 0]])
        quotient, remainder = right_divide({3: I}, {2: I, 0: x * N})
        self.assertEqual(quotient, {1: I})
        self.assertEqual(remainder, {1: -x * N, 0: -N})

    def test_noncommuting_pair(self):
        """Пара ∂ и ∂² + x имеет ненулевой коммутатор."""
        I = sp.eye(2)
        with self.assertRaises(ValueError):
            check_pair({1: I}, {2: I, 0: x * I})

    def test_schur_precision(self):
        """Увеличение глубины сохраняет уже вычисленные веса ряда Шура."""
        Q = {2: sp.eye(1), 0: sp.Matrix([[1 / (1 - x)]])}
        short = classify(Q, Q, X - Y, depth=2)
        long = classify(Q, Q, X - Y, depth=5)
        self.assertEqual(short.S, long.ring.window(long.S, -2))
        self.assertTrue(long.ring.component(long.S, -5))

    def test_residual_parameter(self):
        """Свободный параметр в позиции (1, 0) меняет оба оператора."""
        ring = Algebra(2, 4)
        value = sp.Rational(-2, 3)
        N = sp.Matrix([[0, 0], [value, 0]])
        residual = residual_from_parameters(ring, 6, {(2, 1, 1, 0): value})
        P, Q, _, _ = reconstruct(ring, 6, X**2 - Y**3, ring.shift(6), residual, depth=3)
        self.assertEqual(ring.decode(P), {6: sp.eye(2), 4: 6 * N})
        self.assertEqual(ring.decode(Q), {4: sp.eye(2), 2: 4 * N})

    def test_residual_boundaries(self):
        """Свободный коэффициент требует 0 < c < min(k, r) и 0 ≤ i, j < m."""
        ring = Algebra(2, 4)
        for key in [(2, 0, 0, 1), (1, 1, 0, 1), (3, 2, 0, 1), (2, 1, 2, 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                residual_from_parameters(ring, 6, {key: 1})
