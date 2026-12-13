"""Скалярные периодические символы с точными коэффициентами в конечном диапазоне весов.

Ключ (b, h) задаёт слагаемое f(Z) π_h D^b, где h — выходной вычет.
Словарь задаёт конечную сумму. В заданном диапазоне весов возвращаются
только известные коэффициенты. Правила точности приведены в README.
"""

from dataclasses import dataclass
from functools import lru_cache

import sympy as sp

x, Z, u, X, Y, z = sp.symbols("x Z u X Y z")


@lru_cache(maxsize=1024)
def falling(variable, count):
    return sp.expand(sp.prod(variable - k for k in range(count)))


def exact(value):
    value = sp.sympify(value)
    if value.has(sp.Float):
        raise ValueError("Используйте целые числа или точные дроби, например Rational(3, 2)")
    return value


def clean(terms):
    result = {}
    for key, value in terms.items():
        value = sp.expand(value)
        if value != 0:
            result[key] = value
    return result


def add(*terms):
    result = {}
    for series in terms:
        for key, value in series.items():
            result[key] = result.get(key, 0) + value
    return clean(result)


def scale(terms, coefficient):
    return clean({key: value * coefficient for key, value in terms.items()})


def falling_coefficients(polynomial):
    """Разлагает многочлен по падающим факториалам, используя его значения в целых точках."""
    polynomial = sp.Poly(polynomial, u)
    if polynomial.is_zero:
        return []
    values = []
    for s in range(polynomial.degree() + 1):
        previous = sum(value * falling(u, k).subs(u, s) for k, value in enumerate(values))
        values.append(sp.expand((polynomial.eval(s) - previous) / sp.factorial(s)))
    return values


@dataclass(frozen=True)
class Algebra:
    m: int
    n: int

    def __post_init__(self):
        if self.m < 1 or self.n < 1:
            raise ValueError("Параметры m и n должны быть положительными")

    @property
    def period(self):
        return self.m * self.n

    def indices(self, shift, h):
        i = h % self.m
        j = (h + shift) % self.m
        return (shift + i - j) // self.m, h // self.m, i, j

    def pack(self, folded):
        """Преобразует записи (вес, вычет строки, i, j) ↦ f(u) в скалярный символ."""
        return clean(
            {
                (self.m * weight + j - i, self.m * c + i): exact(f).subs(u, (Z - i) / self.m)
                for (weight, c, i, j), f in folded.items()
            }
        )

    def unpack(self, symbol):
        return clean(
            {
                (weight, c, i, j): f.subs(Z, self.m * u + i)
                for (shift, h), f in symbol.items()
                for weight, c, i, j in [self.indices(shift, h)]
            }
        )

    def shift(self, weight):
        """Степени D^weight в исходной переменной x отвечает скалярный сдвиг m·weight."""
        return {(self.m * weight, h): sp.S.One for h in range(self.period)}

    def projector(self, count):
        return {(0, h): sp.S.One for h in range(count)}

    def weight(self, symbol):
        return max((self.indices(*key)[0] for key in symbol), default=-sp.oo)

    def window(self, symbol, lo, hi=None):
        return {
            key: value
            for key, value in symbol.items()
            if lo <= self.indices(*key)[0] and (hi is None or self.indices(*key)[0] <= hi)
        }

    def component(self, symbol, weight):
        return self.window(symbol, weight, weight)

    def mul(self, left, right, lo=None):
        terms = {}
        by_row = {}
        for (shift, row), coefficient in right.items():
            by_row.setdefault(row, []).append((shift, coefficient))
        for (shift, row), coefficient in left.items():
            for right_shift, other in by_row.get((row + shift) % self.period, ()):
                key = (shift + right_shift, row)
                if lo is None or self.indices(*key)[0] >= lo:
                    terms[key] = terms.get(key, 0) + coefficient * other.subs(Z, Z + shift)
        return clean(terms)

    def commutator(self, left, right, lo=None):
        return add(self.mul(left, right, lo), scale(self.mul(right, left, lo), -1))

    def power(self, symbol, exponent, lo=None):
        if exponent < 0:
            raise ValueError("Показатель степени должен быть неотрицательным")
        result = self.shift(0)
        if not symbol and exponent > 0:
            return {}
        top = self.weight(symbol)
        for j in range(exponent):
            floor = None if lo is None else lo - (exponent - j - 1) * top
            result = self.mul(result, symbol, floor)
        return result if lo is None else self.window(result, lo)

    def inverse(self, symbol, depth):
        """Обращает до веса -depth ряд с единицей и членами строго отрицательного веса по x."""
        remainder = add(self.shift(0), scale(symbol, -1))
        if depth < 0 or self.weight(remainder) >= 0:
            raise ValueError(
                "Нужны неотрицательная глубина и ряд из единицы и членов отрицательного веса"
            )
        result = tail = self.shift(0)
        for _ in range(depth):
            tail = self.mul(tail, remainder, -depth)
            if not tail:
                break
            result = add(result, tail)
        return result

    def conjugate(self, symbol, change, lo, *, inverse_left=True):
        if not symbol:
            return {}
        inverse = self.inverse(change, max(0, self.weight(symbol) - lo))
        left, right = (inverse, change) if inverse_left else (change, inverse)
        return self.mul(self.mul(left, symbol, lo), right, lo)

    def guard(self, symbol):
        """Возвращает тройки (сдвиг, вычет, выходной индекс), нарушающие граничное условие."""
        return [
            (b, h, k)
            for (b, h), f in symbol.items()
            for k in range(h, -b, self.period)
            if f.subs(Z, k) != 0
        ]

    def apply_basis(self, symbol, k):
        """Вычисляет действие допустимого символа на k-ю разделённую степень."""
        result = {}
        for (b, h), coefficient in symbol.items():
            output = k - b
            if output >= 0 and output % self.period == h:
                result[output] = coefficient.subs(Z, output)
        return clean(result)

    def no_residue_dependence(self, symbol):
        """Проверяет независимость от c при фиксированных i, j, то есть скалярный период m."""
        entries = self.unpack(symbol)
        return all(
            f == entries.get((a, 0, i, j), 0)
            and all(f == entries.get((a, b, i, j), 0) for b in range(self.n))
            for (a, _, i, j), f in entries.items()
        )

    def aq(self, symbol, top=None, *, differential=False):
        """Проверяет условие A_n^mat(0), при differential=True также отсутствие нетривиальных сдвигов."""
        top = self.weight(symbol) if top is None else top
        if not symbol or top < 0 or self.weight(symbol) != top or self.guard(symbol):
            return False
        if not self.no_residue_dependence(self.component(symbol, top)):
            return False
        for (a, _, _, _), f in self.unpack(symbol).items():
            if sp.degree(f, u) > 0 and a == top:
                return False
            if a < top and sp.degree(f, u) >= top - a:
                return False
        return not differential or self.no_residue_dependence(symbol)

    def x_m(self):
        return self.pack({(-1, c, i, i): u for c in range(self.n) for i in range(self.m)})

    def delta(self, symbol, count=1):
        if count < 0:
            raise ValueError("Число итераций count должно быть неотрицательным")
        coordinate = self.x_m()
        for _ in range(count):
            symbol = self.commutator(symbol, coordinate)
        return symbol

    def fixed_order(self, symbol, order, *, monic=False, normalized=False):
        """Проверяет порядок конечного символа. Неизвестный остаток ряда не учитывается."""
        if order < 0 or normalized and order < 1 or self.guard(symbol):
            return False
        if normalized:
            return self.delta(symbol, order - 1) == scale(self.shift(1), sp.factorial(order))
        if monic:
            return self.delta(symbol, order) == scale(self.shift(0), sp.factorial(order))
        return not self.delta(symbol, order + 1)

    def scalar_top_injective(self, symbol):
        """Проверяет инъективность правого действия старшего скалярного сдвига на ℚ[∂]."""
        if not symbol:
            return False
        b = max(shift for shift, _ in symbol)
        if b < 0:
            return False
        for residue in range(self.period):
            polynomial = sp.Poly(symbol.get((b, residue), 0), Z, domain=sp.QQ)
            if polynomial.is_zero:
                return False
            if any(
                root.is_Integer and root >= 0 and root % self.period == residue
                for root in polynomial.ground_roots()
            ):
                return False
        return True

    def differential_bound(self, symbol):
        """Находит наименьшую верхнюю границу дифференциального порядка конечного символа."""
        if self.guard(symbol) or not self.no_residue_dependence(symbol):
            raise ValueError(
                "Нарушено граничное условие или условие скалярной периодичности с периодом m"
            )
        return max(
            (a + sp.degree(f, u) for (a, c, _, _), f in self.unpack(symbol).items() if c == 0),
            default=-sp.oo,
        )

    def encode(self, coefficients, lo=None):
        """Кодирует оператор, заданный матрицами размера m × m при степенях производной.

        Отрицательные степени задают формальные псевдодифференциальные операторы.
        При lo=None коэффициенты должны быть многочленами. Если lo задано, ряд
        Тейлора вычисляется лишь до степеней, нужных для весов не ниже lo.
        """
        entries = {}
        for exponent, matrix in coefficients.items():
            matrix = sp.Matrix(matrix)
            if matrix.shape != (self.m, self.m):
                raise ValueError(f"Ожидается матрица размера {(self.m, self.m)}")
            for i in range(self.m):
                for j in range(self.m):
                    coefficient = exact(matrix[i, j])
                    if coefficient == 0 or lo is not None and exponent < lo:
                        continue
                    if lo is not None:
                        coefficient = sp.series(coefficient, x, 0, exponent - lo + 1).removeO()
                    for (s,), value in sp.Poly(coefficient, x).terms():
                        weight = exponent - s
                        key = (weight, i, j)
                        entries[key] = entries.get(key, 0) + value * falling(u, s)
        return self.pack(
            {(a, c, i, j): f for (a, i, j), f in entries.items() for c in range(self.n)}
        )

    def decode(self, symbol, *, differential=True):
        """Восстанавливает коэффициенты по конечному набору весов символа скалярного периода m."""
        if not self.no_residue_dependence(symbol):
            raise ValueError("Коэффициент всё ещё зависит от выходного вычета c")
        result = {}
        for (a, c, i, j), f in self.unpack(symbol).items():
            if c != 0:
                continue
            for s, value in enumerate(falling_coefficients(f)):
                if value == 0:
                    continue
                exponent = a + s
                if differential and exponent < 0:
                    raise ValueError(
                        "После декодирования осталась отрицательная степень производной"
                    )
                result.setdefault(exponent, sp.zeros(self.m))[i, j] += value * x**s
        return {
            b: matrix.applyfunc(sp.expand) for b, matrix in sorted(result.items(), reverse=True)
        }

    def difference_step(self, rhs, weight):
        """Решает [D^n, H] = rhs при H_weight(c) = 0 на первом выходном индексе каждого вычета."""
        if self.guard(rhs) or self.component(rhs, weight + self.n) != rhs:
            raise ValueError("Правая часть должна быть допустимым символом одного веса")
        solution = {}
        for (_, c, i, j), f in self.unpack(rhs).items():
            remainder = sp.Poly(f, u)
            value = sp.S.Zero
            while not remainder.is_zero:
                degree = remainder.degree() + 1
                term = remainder.LC() * u**degree / (degree * self.n)
                value += term
                remainder -= sp.Poly(term.subs(u, u + self.n) - term, u)
            solution[weight, c, i, j] = value - value.subs(u, c)
        return self.pack(solution)
