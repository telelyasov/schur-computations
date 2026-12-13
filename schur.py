"""Операторы Шура, частичные нормальные формы и классификация при заданной кривой."""

from dataclasses import dataclass
from math import gcd

import sympy as sp

from symbols import Algebra, X, Y, add, exact, scale, u, x


def differential_product(left, right):
    """Точная композиция дифференциальных операторов с коэффициентами, зависящими от x."""
    result = {}
    for a, first in left.items():
        for b, second in right.items():
            first, second = sp.Matrix(first).applyfunc(exact), sp.Matrix(second).applyfunc(exact)
            for h in range(a + 1):
                position = a + b - h
                term = sp.binomial(a, h) * first * second.diff(x, h)
                result[position] = result.get(position, sp.zeros(first.rows)) + term
    result = {k: matrix.applyfunc(sp.simplify) for k, matrix in result.items()}
    return {k: matrix for k, matrix in result.items() if not matrix.is_zero_matrix}


def differential_order(operator):
    if any(not isinstance(a, int) or a < 0 for a in operator):
        raise ValueError("Степени производной должны быть целыми неотрицательными числами")
    return max((a for a, c in operator.items() if not sp.Matrix(c).is_zero_matrix), default=-1)


def check_pair(P, Q):
    d, n = differential_order(P), differential_order(Q)
    m = sp.Matrix(Q[n]).rows if n >= 1 else 0
    if min(d, n) < 1 or sp.Matrix(Q[n]) != sp.eye(m) or sp.Matrix(P[d]) != sp.eye(m):
        raise ValueError("Нужны монические операторы одного размера с положительными порядками")
    if not sp.Matrix(Q.get(n - 1, sp.zeros(m))).is_zero_matrix:
        raise ValueError("Сначала нормализуйте Q с помощью normalize_pair")
    left, right = differential_product(P, Q), differential_product(Q, P)
    if any(
        not (left.get(k, sp.zeros(m)) - right.get(k, sp.zeros(m)))
        .applyfunc(sp.simplify)
        .is_zero_matrix
        for k in left.keys() | right.keys()
    ):
        raise ValueError("Не удалось символьно подтвердить равенство PQ = QP")
    return Algebra(m, n), d


def normalize_pair(P, Q, x_degree):
    """Калибровка при J(0) = I. Возвращает J⁻¹PJ и J⁻¹QJ до степени x_degree по x, а также J."""
    n = differential_order(Q)
    if n < 1 or x_degree < 0:
        raise ValueError(
            "Порядок Q должен быть положительным, а степень разложения Тейлора неотрицательной"
        )
    m = sp.Matrix(Q[n]).rows
    if sp.Matrix(Q[n]) != sp.eye(m):
        raise ValueError("Старший коэффициент Q должен быть единичной матрицей")
    max_order = max(differential_order(P), n)
    steps = x_degree + max_order
    next_to_top = sp.Matrix(Q.get(n - 1, sp.zeros(m))).applyfunc(
        lambda value: sp.series(exact(value), x, 0, steps).removeO().expand()
    )
    a = [next_to_top.applyfunc(lambda value: value.coeff(x, k)) for k in range(steps)]
    coefficients = [sp.eye(m)]
    for k in range(steps):
        numerator = sum((a[j] * coefficients[k - j] for j in range(k + 1)), sp.zeros(m))
        coefficients.append((-numerator / (n * (k + 1))).applyfunc(sp.expand))
    inverse = [sp.eye(m)]
    for k in range(1, x_degree + 1):
        inverse.append(
            -sum((coefficients[j] * inverse[k - j] for j in range(1, k + 1)), sp.zeros(m))
        )
    lift = sum((c * x**k for k, c in enumerate(coefficients)), sp.zeros(m))
    lower = sum((c * x**k for k, c in enumerate(inverse)), sp.zeros(m))

    def transform(operator):
        conjugated = differential_product({0: lower}, differential_product(operator, {0: lift}))
        result = {
            a: c.applyfunc(lambda v: sp.series(v, x, 0, x_degree + 1).removeO().expand())
            for a, c in conjugated.items()
        }
        return {a: c for a, c in result.items() if not c.is_zero_matrix}

    return transform(P), transform(Q), lift


def symmetric_schur(ring, Q, depth):
    """Строит S_* из QS_* = S_* D^n до веса -depth с нормировкой по начальным производным."""
    if depth < 0:
        raise ValueError("Глубина depth должна быть неотрицательной")
    n = ring.n
    if ring.window(Q, n - 1) != ring.shift(n) or not ring.aq(Q, n, differential=True):
        raise ValueError("Требуется нормализованный монический символ Q")
    if any(
        matrix != sp.zeros(ring.m) for power, matrix in ring.decode(Q).items() if power == n - 1
    ):
        raise ValueError("Коэффициент Q при производной порядка n − 1 должен быть нулевым")
    partial = ring.shift(0)
    perturbation = add(Q, scale(ring.shift(n), -1))
    for k in range(2, depth + 1):
        rhs = scale(ring.component(ring.mul(perturbation, partial, n - k), n - k), -1)
        partial = add(partial, ring.difference_step(rhs, -k))
    return partial


def evaluate_zero(ring, symbol):
    """Вычисляет каждый коэффициент при нулевом значении исходной переменной Эйлера u."""
    return ring.pack({key: value.subs(u, 0) for key, value in ring.unpack(symbol).items()})


def interpolate(ring, delta, depth):
    """Находит до веса -depth единственный классический T с T(0) = 1 и допустимым T·delta."""
    if ring.weight(add(delta, scale(ring.shift(0), -1))) >= 0:
        raise ValueError("Ряд delta должен состоять из единицы и членов отрицательного веса")
    entries = ring.unpack(delta)
    if any(f.has(u) or weight < 0 and c == 0 for (weight, c, _, _), f in entries.items()):
        raise ValueError(
            "Коэффициенты delta должны быть постоянными, а поправки при c = 0 нулевыми"
        )
    T = ring.shift(0)
    for k in range(1, depth + 1):
        terms = ring.unpack(ring.component(ring.mul(T, delta, -k), -k))
        coefficients = {}
        for i in range(ring.m):
            for j in range(ring.m):
                values = [
                    (h, -terms.get((-k, h % ring.n, i, j), sp.S.Zero).subs(u, h)) for h in range(k)
                ]
                if any(value for _, value in values):
                    polynomial = sp.interpolate(values, u).expand()
                    coefficients.update({(-k, c, i, j): polynomial for c in range(ring.n)})
        T = add(T, ring.pack(coefficients))
    return T


def classical_schur(ring, Q, depth):
    """Строит классический символ W с w_j(0) = 0 до веса -depth по x."""
    S = symmetric_schur(ring, Q, depth)
    return interpolate(ring, evaluate_zero(ring, S), depth)


def partial_normal_form(ring, P, S, d, depth):
    """Нормализует M и S по циклам преобразования c ↦ c + d по модулю n."""
    n, m = ring.n, ring.m
    r = gcd(d, n)
    floor = 1 - n
    if depth < d - floor:
        raise ValueError("Для полной конечной нормальной формы требуется depth ≥ d + n − 1")
    M = ring.conjugate(P, S, floor)
    for k in range(1, n):
        leading = ring.unpack(ring.component(M, d - k))
        current = ring.unpack(ring.component(S, -k))
        correction = {}
        for i in range(m):
            for j in range(m):
                for alpha in range(r):
                    c = alpha
                    value = -current.get((-k, c, i, j), sp.S.Zero).subs(u, 0) if c >= k else 0
                    for _ in range(n // r):
                        correction[-k, c, i, j] = value
                        next_c = (c + d) % n
                        if next_c < k:
                            value = 0
                        elif next_c < r:
                            value = -current.get((-k, next_c, i, j), sp.S.Zero).subs(u, 0)
                        else:
                            value -= leading.get((d - k, c, i, j), 0)
                        c = next_c
        step = add(ring.shift(0), ring.pack(correction))
        S = ring.mul(S, step, -depth)
        M = ring.conjugate(M, step, floor)
    return M, S


def relation(ring, F, P, Q, lo=None):
    """Вычисляет F(P, Q), сохраняя порядок множителей P^a Q^b."""
    if not P or not Q:
        raise ValueError("Оба входных символа должны быть ненулевыми")
    result = {}
    for (a, b), coefficient in sp.Poly(exact(F), X, Y).terms():
        left_floor = None if lo is None else lo - b * ring.weight(Q)
        right_floor = None if lo is None else lo - a * ring.weight(P)
        first = ring.power(P, a, left_floor)
        second = ring.power(Q, b, right_floor)
        result = add(result, scale(ring.mul(first, second, lo), coefficient))
    return result


def check_curve(F, p, q):
    remainder = sp.Poly(exact(F) - X**q + Y**p, X, Y)
    if any(coefficient and p * a + q * b >= p * q for (a, b), coefficient in remainder.terms()):
        raise ValueError("Старшая весовая часть F должна равняться X^q − Y^p")


def branch(ring, F, d, depth):
    """Строит до веса d − depth моническую скалярную ветвь L(D^r) уравнения F(L, D^n) = 0."""
    n = ring.n
    r = gcd(d, n)
    p, q = d // r, n // r
    check_curve(F, p, q)
    L = ring.shift(d)
    Q = ring.shift(n)
    for k in range(r, depth + 1, r):
        weight = d * q - k
        error = ring.component(relation(ring, F, L, Q, weight), weight)
        value = error.get((ring.m * weight, 0), 0)
        if value:
            L = add(L, scale(ring.shift(d - k), -value / q))
    return L


def intertwiner(ring, M, L, d, depth):
    """Решает GM = LG с нормировкой на первых m·r выходных вычетах."""
    r = gcd(d, ring.n)
    projector = ring.projector(ring.m * r)

    def blocks(A):
        terms = []
        for j in range(ring.n // r):
            part = ring.power(A, j, j * d - depth)
            left = ring.mul(ring.shift(-j * d), projector)
            terms.append(ring.mul(left, part, -depth))
        return add(*terms)

    return ring.mul(ring.inverse(blocks(L), depth), blocks(M), -depth)


def _validate_M(ring, M, F, d):
    r = gcd(d, ring.n)
    check_curve(F, d // r, ring.n // r)
    terms = ring.unpack(M)
    if ring.window(M, d) != ring.shift(d) or ring.guard(M):
        raise ValueError("Для M требуются моничность по весу относительно x и граничные нули")
    for (a, c, _, _), f in terms.items():
        if f.has(u) or a < 1 - ring.n:
            raise ValueError(
                "Нужен конечный символ M из централизатора с постоянными коэффициентами"
            )
        k = d - a
        if 1 <= k < ring.n and (c + d) % ring.n >= max(k, r):
            raise ValueError("Символ M нарушает условия частичной нормализации")
    if relation(ring, F, M, ring.shift(ring.n)):
        raise ValueError("Значение F(M, D^n) отлично от нуля")


def _validate_residual(ring, residual, r):
    if ring.window(residual, 0) != ring.shift(0):
        raise ValueError("Остаточный ряд должен состоять из единицы и членов отрицательного веса")
    data = ring.unpack(residual)
    for (a, c, i, j), f in data.items():
        if a >= 0:
            continue
        if f.has(u) or c % r == 0 or -a <= c % r:
            raise ValueError("Коэффициент остаточного ряда должен быть нулевым в этой позиции")
        if any(data.get((a, b, i, j), 0) != f for b in range(c % r, ring.n, r)):
            raise ValueError(
                "Нарушена периодичность остаточного ряда с периодом r по исходному выходному вычету"
            )


def residual_from_parameters(ring, d, parameters):
    """Кодирует свободные параметры {(k, c, i, j): y}, заданные на одном периоде r."""
    r = gcd(d, ring.n)
    entries = {}
    for (k, c, i, j), value in parameters.items():
        if not (k >= 1 and 0 < c < min(k, r) and 0 <= i < ring.m and 0 <= j < ring.m):
            raise ValueError(
                f"Коэффициент {(k, c, i, j)} не входит в число свободных параметров остаточного ряда"
            )
        for row in range(c, ring.n, r):
            entries[-k, row, i, j] = exact(value)
    result = add(ring.shift(0), ring.pack(entries))
    _validate_residual(ring, result, r)
    return result


@dataclass(frozen=True)
class Classification:
    ring: Algebra
    d: int
    depth: int
    M: dict
    residual: dict
    S: dict
    T: dict
    L: dict
    G: dict


def classify(P, Q, F, depth=6):
    """Вычисляет M целиком, а остаточный ряд и символы S, T, G до веса -depth."""
    ring, d = check_pair(P, Q)
    if depth < 0:
        raise ValueError("Глубина depth должна быть неотрицательной")
    guard_depth = max(depth, d + ring.n - 1)
    Qs = ring.encode(Q, ring.n - guard_depth)
    Ps = ring.encode(P, 1 - ring.n)
    S0 = symmetric_schur(ring, Qs, guard_depth)
    M, S = partial_normal_form(ring, Ps, S0, d, guard_depth)
    _validate_M(ring, M, F, d)
    S = ring.window(S, -depth)
    delta = evaluate_zero(ring, S)
    L = branch(ring, F, d, depth)
    G = intertwiner(ring, M, L, d, depth)
    residual = ring.mul(delta, ring.inverse(G, depth), -depth)
    _validate_residual(ring, residual, gcd(ring.n, d))
    return Classification(ring, d, depth, M, residual, S, interpolate(ring, delta, depth), L, G)


def reconstruct(ring, d, F, M, residual, depth):
    """Восстанавливает P и Q в диапазонах весов [d−depth, d] и [n−depth, n], а также S и T."""
    if depth < 0:
        raise ValueError("Глубина depth должна быть неотрицательной")
    _validate_M(ring, M, F, d)
    _validate_residual(ring, residual, gcd(ring.n, d))
    L = branch(ring, F, d, depth)
    G = intertwiner(ring, M, L, d, depth)
    delta = ring.mul(residual, G, -depth)
    T = interpolate(ring, delta, depth)
    S = ring.mul(T, delta, -depth)
    P = ring.conjugate(M, S, d - depth, inverse_left=False)
    Q = ring.conjugate(ring.shift(ring.n), S, ring.n - depth, inverse_left=False)
    if (
        ring.guard(S)
        or not ring.fixed_order(P, d, monic=True)
        or not ring.fixed_order(Q, ring.n, normalized=True)
    ):
        raise ArithmeticError(
            "При восстановлении нарушены граничные условия или требования к порядку операторов"
        )
    return P, Q, S, T
