"""Матрицы начальных производных, волновые данные, спектральные уравнения и ветвь на бесконечности."""

from math import gcd

import sympy as sp

from schur import (
    check_curve,
    check_pair,
    differential_order,
    differential_product,
    evaluate_zero,
    interpolate,
    symmetric_schur,
)
from symbols import Algebra, X, Y, clean, exact, x, z


def jet_matrix(ring, centralizer_symbol):
    """Строит матрицу символа, коммутирующего с D^n, по первым mn выходным строкам."""
    if ring.guard(centralizer_symbol) or ring.commutator(centralizer_symbol, ring.shift(ring.n)):
        raise ValueError("Требуется допустимый символ из централизатора D^n")
    matrix = sp.zeros(ring.period)
    for (shift, output), coefficient in centralizer_symbol.items():
        power, column = divmod(output + shift, ring.period)
        if power >= 0:
            matrix[output, column] += coefficient * Y**power
    return matrix


def from_jet_matrix(ring, matrix):
    matrix = sp.Matrix(matrix)
    if matrix.shape != (ring.period, ring.period):
        raise ValueError("Неверный размер матрицы начальных производных")
    return clean(
        {
            (ring.period * k + b - a, a): coefficient
            for a in range(ring.period)
            for b in range(ring.period)
            for (k,), coefficient in sp.Poly(exact(matrix[a, b]), Y).terms()
        }
    )


def right_divide(operator, Q):
    """Делит справа и возвращает (S, R) из равенства operator = S·Q + R."""
    n = differential_order(Q)
    if n < 1:
        raise ValueError("Порядок Q должен быть положительным")
    m = sp.Matrix(Q[n]).rows
    if sp.Matrix(Q[n]) != sp.eye(m):
        raise ValueError("Старший коэффициент Q должен быть единичной матрицей")
    quotient = {}
    remainder = {
        k: sp.Matrix(matrix).applyfunc(exact)
        for k, matrix in operator.items()
        if not sp.Matrix(matrix).is_zero_matrix
    }
    for k in range(differential_order(remainder), n - 1, -1):
        leading = remainder.get(k)
        if leading is None:
            continue
        step = {k - n: leading}
        quotient.update(step)
        for a, product in differential_product(step, Q).items():
            difference = (remainder.get(a, sp.zeros(m)) - product).applyfunc(sp.simplify)
            if difference.is_zero_matrix:
                remainder.pop(a, None)
            else:
                remainder[a] = difference
    return quotient, remainder


def jet_by_right_division(P, Q):
    """Вычисляет действие P на решениях Qf = Yf в базисе начальных производных при PQ = QP."""
    n = differential_order(Q)
    if n < 1:
        raise ValueError("Порядок Q должен быть положительным")
    m = sp.Matrix(Q[n]).rows
    matrix = sp.zeros(m * n)
    for a in range(n):
        dividend = differential_product({a: sp.eye(m)}, P)
        power = 0
        while dividend:
            dividend, remainder = right_divide(dividend, Q)
            for b, coefficient in remainder.items():
                block = matrix[a * m : (a + 1) * m, b * m : (b + 1) * m]
                matrix[a * m : (a + 1) * m, b * m : (b + 1) * m] = (
                    block + coefficient.subs(x, 0) * Y**power
                )
            power += 1
    return matrix


def spectral_polynomials(matrix):
    """Вычисляет характеристический и приведённый минимальный многочлены над полем K(Y)."""
    matrix = sp.Matrix(matrix).applyfunc(exact)
    if matrix.rows != matrix.cols or matrix.rows == 0:
        raise ValueError("Требуется непустая квадратная матрица")
    n = matrix.rows
    characteristic = matrix.charpoly(X).as_expr().expand()
    power = sp.eye(n)
    columns = [power.reshape(n * n, 1)]
    for k in range(1, n + 1):
        power *= matrix
        vector = power.reshape(n * n, 1)
        try:
            answers = sp.Matrix.hstack(*columns).gauss_jordan_solve(-vector)[0]
        except ValueError:
            columns.append(vector)
            continue
        minimal = sp.cancel(X**k + sum(coefficient * X**j for j, coefficient in enumerate(answers)))
        return characteristic, minimal
    raise ArithmeticError(
        "Не удалось получить зависимость степеней матрицы по теореме Кэли — Гамильтона"
    )


def wave_data(P, Q, z_depth=6):
    """Возвращает A(Y), H(z), B(z), W и матрицу действия P на начальных производных.

    Ряды Лорана H и B вычисляются до степени z^(-z_depth) включительно.
    Матрица A и матрица действия P вычисляются точно для заданной пары P, Q.
    """
    ring, d = check_pair(P, Q)
    if z_depth < 0:
        raise ValueError("Глубина z_depth должна быть неотрицательной")
    m, n = ring.m, ring.n
    depth = max(d + n - 1, n - 1 + z_depth, d + z_depth)
    qs = ring.encode(Q, n - depth)
    ps = ring.encode(P, min(1 - n, -z_depth))
    S = symmetric_schur(ring, qs, depth)
    T = interpolate(ring, evaluate_zero(ring, S), depth)
    W = ring.decode(T, differential=False)
    J = jet_matrix(ring, ring.conjugate(ps, S, 1 - n))
    H = []
    change = sp.eye(ring.period)
    for a in range(n):
        block = z**a * sp.eye(m)
        for b in range(1, a + 1):
            for j in range(1, z_depth + a - b + 1):
                coefficient = W.get(-j, sp.zeros(m)).diff(x, b).subs(x, 0)
                block += sp.binomial(a, b) * coefficient * z ** (a - b - j)
        for k, previous in enumerate(H):
            coefficient = block.applyfunc(lambda value: value.expand().coeff(z, k))
            change[a * m : (a + 1) * m, k * m : (k + 1) * m] = coefficient
            block -= coefficient * previous
        H.append(block.applyfunc(sp.expand))
    A = (change.inv() * J * change).applyfunc(sp.expand)
    B = _constant_laurent(ring, ring.conjugate(ps, T, -z_depth))
    return A, H, B, W, J


def _constant_laurent(ring, symbol):
    matrix = sp.zeros(ring.m)
    for exponent, coefficient in ring.decode(symbol, differential=False).items():
        if coefficient.has(x):
            raise ValueError("Коэффициенты классического символа должны быть постоянными")
        matrix += coefficient * z**exponent
    return matrix.applyfunc(sp.expand)


def _laurent_floor(value, floor):
    inverse = sp.Dummy("w")
    expanded = sp.series(value.subs(z, 1 / inverse), inverse, 0, max(1, 1 - floor)).removeO()
    terms = sp.Add.make_args(sp.expand(expanded.subs(inverse, 1 / z)))
    return sp.Add(*(term for term in terms if term.as_powers_dict().get(z, 0) >= floor))


def reconstruct_wave(A, H, d, depth, *, check_identity=True):
    """Восстанавливает пару по точным волновым данным в тех же пределах весов, что и reconstruct.

    При check_identity=False достаточно задать отрезок ряда Лорана H.
    Требования к глубине разложения приведены в README.
    """
    H = [sp.Matrix(block).applyfunc(exact) for block in H]
    if not H or d < 1 or depth < 0:
        raise ValueError("Требуются непустой набор H, d ≥ 1 и depth ≥ 0")
    m = H[0].rows
    ring = Algebra(m, len(H))
    A = sp.Matrix(A).applyfunc(exact)
    if A.shape != (ring.period, ring.period) or any(not v.is_polynomial(Y) for v in A):
        raise ValueError("Нужна полиномиальная матрица A(Y) размера mn × mn")
    if (
        H[0] != sp.eye(m)
        or any(block.shape != (m, m) for block in H)
        or any(
            block.applyfunc(lambda v: _laurent_floor(v, 0)) != z**a * sp.eye(m)
            for a, block in enumerate(H)
        )
    ):
        raise ValueError("Неверный старший член или полиномиальная часть ряда H")
    rows = sp.Matrix.vstack(*H)
    product = A.subs(Y, z**ring.n) * rows
    B = product[:m, :].applyfunc(sp.cancel)
    if B.applyfunc(lambda v: _laurent_floor(v, d)) != z**d * sp.eye(m):
        raise ValueError("Ряд B должен иметь степень d и единичный старший коэффициент")
    if check_identity and any(sp.cancel(v) != 0 for v in product - rows * B):
        raise ValueError("Точное тождество AH = HB не выполняется")

    def lift(polynomial):
        result = sp.zeros(m)
        while polynomial != sp.zeros(m):
            top = max(int(sp.degree(value, z)) for value in polynomial if value)
            coefficient = polynomial.applyfunc(lambda v: v.coeff(z, top))
            k, a = divmod(top, ring.n)
            term = z ** (ring.n * k) * coefficient * H[a]
            result += term
            polynomial -= term.applyfunc(lambda v: _laurent_floor(v, 0))
        return result

    U = [sp.eye(m)]
    W = {0: sp.eye(m)}
    for k in range(1, depth):
        previous = sum((z**b * U[k - b] / sp.factorial(b) for b in range(1, k + 1)), sp.zeros(m))
        polynomial = previous.applyfunc(lambda v: _laurent_floor(v, 0))
        current = (lift(polynomial) - previous).applyfunc(lambda v: _laurent_floor(v, k - depth))
        U.append(current)
        for j in range(1, depth - k + 1):
            coefficient = current.applyfunc(lambda v: v.coeff(z, -j))
            W[-j] = W.get(-j, sp.zeros(m)) + coefficient * x**k
    T = ring.encode(W, -depth)
    B = B.applyfunc(lambda v: _laurent_floor(v, d - depth))
    Pb = ring.encode({a: B.applyfunc(lambda v: v.coeff(z, a)) for a in range(d - depth, d + 1)})
    P = ring.conjugate(Pb, T, d - depth, inverse_left=False)
    Q = ring.conjugate(ring.shift(ring.n), T, ring.n - depth, inverse_left=False)
    if not ring.fixed_order(P, d, monic=True) or not ring.fixed_order(Q, ring.n, normalized=True):
        raise ValueError("Восстановленные члены нарушают условия дифференциальности или нормировки")
    return ring, P, Q


def preserves_marking(F, p, q, shift, h):
    """Проверяет, сохраняет ли треугольная замена образующих спектральное уравнение."""
    check_curve(F, p, q)
    shift, h = exact(shift), exact(h)
    small, large = (X, Y) if p <= q else (Y, X)
    if shift.has(X, Y) or h.has(large) or not h.is_polynomial(small):
        raise ValueError(
            "Для младшей образующей нужен сдвиг на константу, для старшей — на многочлен от младшей"
        )
    if h and min(p, q) * sp.degree(h, small) >= max(p, q):
        return False
    transformed = exact(F).subs({small: small + shift, large: large + h}, simultaneous=True)
    return sp.expand(transformed - F) == 0


def infinity_branch(F, p, q, depth=6):
    """Вычисляет параметризацию (u(z), v(z)) единственной ветви на бесконечности.

    Начальный коэффициент u равен единице. Возвращает точку, отрезки рядов,
    кратность и пары порядков при раздутиях до гладкости строгого прообраза.
    """
    if min(p, q) < 1 or gcd(p, q) != 1 or depth < 0:
        raise ValueError(
            "Параметры p и q должны быть взаимно простыми и положительными, глубина — неотрицательной"
        )
    check_curve(F, p, q)
    chart = "[0:1:0]"
    if p == q == 1:
        c = sp.Poly(F - X + Y, X, Y).as_expr()
        return "[1:1:0]", 1 - c * z, z, 1, [(1, 1)]
    if p > q:
        chart = "[1:0:0]"
        p, q = q, p
        F = -F.subs({X: Y, Y: X}, simultaneous=True)
    remainder = sp.Poly(F - X**q + Y**p, X, Y)
    a = sp.Symbol("a")
    equation = (
        a**q
        - 1
        + sum(c * a**i * z ** (p * q - p * i - q * j) for (i, j), c in remainder.terms() if c)
    )
    unit = sp.S.One
    for k in range(1, depth + 1):
        error = sp.series(equation.subs(a, unit), z, 0, k + 1).removeO().expand().coeff(z, k)
        unit -= error * z**k / q
    pairs = [(q - p, q)]
    while min(pairs[-1]) > 1:
        first, second = pairs[-1]
        pairs.append((first - second, second) if first > second else (first, second - first))
    return chart, sp.expand(z ** (q - p) * unit), z**q, q - p, pairs
