"""Schur Computations. Спектральные данные и нормальные формы матричных дифференциальных операторов."""

import argparse
import json
from pathlib import Path

import sympy as sp

from expressions import expression
from schur import (
    check_pair,
    classify,
    differential_product,
    evaluate_zero,
    interpolate,
    normalize_pair,
    reconstruct,
    relation,
    residual_from_parameters,
    symmetric_schur,
)
from spectral import (
    from_jet_matrix,
    infinity_branch,
    jet_by_right_division,
    jet_matrix,
    preserves_marking,
    reconstruct_wave,
    spectral_polynomials,
    wave_data,
)
from symbols import Algebra, X, Y, Z, add, x, z

EXAMPLES = ("cusp", "residual", "reducible", "nonreduced")


def example(name):
    """Вернуть пару P, Q и спектральное уравнение F, если оно задано."""
    if name not in EXAMPLES:
        raise ValueError(f"Неизвестный пример {name!r}")
    I = sp.eye(2)
    N = sp.Matrix([[0, 1], [0, 0]])
    if name == "cusp":
        return (
            {3: I, 1: sp.Rational(3, 2) * x * N, 0: sp.Rational(3, 4) * N},
            {2: I, 0: x * N},
            X**2 - Y**3,
        )
    if name == "residual":
        return {6: I, 4: 6 * N}, {4: I, 2: 4 * N}, X**2 - Y**3
    if name == "reducible":
        return {1: I, 0: sp.diag(0, 1)}, {1: I}, None
    return {3: I, 0: N}, {2: I}, None


def read_json(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("На верхнем уровне JSON ожидается объект")
    return data


def user_input(path):
    """Прочитать матричные коэффициенты P, Q и необязательный многочлен F."""
    data = read_json(path)

    def decode_operator(raw):
        if not isinstance(raw, dict) or not raw:
            raise ValueError("Оператор задаётся непустым словарём матричных коэффициентов")
        result = {}
        for key, matrix in raw.items():
            power = int(key)
            if power < 0 or power in result:
                raise ValueError(f"Недопустимая или повторная степень производной {key!r}")
            if (
                not isinstance(matrix, list)
                or not matrix
                or any(not isinstance(row, list) or len(row) != len(matrix) for row in matrix)
            ):
                raise ValueError(f"При степени {power} нужна непустая квадратная матрица")
            result[power] = sp.Matrix([[expression(v, x) for v in row] for row in matrix])
        return result

    P, Q = decode_operator(data["P"]), decode_operator(data["Q"])
    if len({a.shape for a in (*P.values(), *Q.values())}) != 1:
        raise ValueError("Все коэффициенты P и Q должны иметь одинаковый размер")
    F = expression(data["F"], X, Y) if "F" in data else None
    return P, Q, F


def as_scalar_rows(symbol, period):
    return [
        {"shift": b, "output_residue": h, "period": period, "polynomial": str(value)}
        for (b, h), value in sorted(symbol.items(), reverse=True)
    ]


def as_coefficients(coefficients):
    return {
        str(a): [[str(v) for v in row] for row in matrix.tolist()]
        for a, matrix in coefficients.items()
    }


def parse_scalar_rows(rows, ring):
    terms = {}
    for row in rows:
        b, h = row["shift"], row["output_residue"]
        if not isinstance(b, int) or not isinstance(h, int) or not 0 <= h < ring.period:
            raise ValueError(f"Некорректный сдвиг или вычет в строке {row}")
        if row.get("period", ring.period) != ring.period or (b, h) in terms:
            raise ValueError(f"Неверный период или повтор строки {row}")
        terms[b, h] = sp.Poly(expression(row["polynomial"], Z), Z).as_expr()
    return terms


def reconstruct_file(path, depth=None):
    """Восстановить пару по сохранённой классификации с заданным F."""
    data = read_json(path)
    if "F" not in data:
        raise ValueError("Для восстановления нужен отчёт с заданным F")
    if depth is None:
        depth = data.get("depth", 5)
    ring = Algebra(data["m"], data["n"])
    if "depth" in data and depth > data["depth"]:
        raise ValueError("Запрошенная глубина больше глубины сохранённого отчёта")
    F = expression(data["F"], X, Y)
    M = parse_scalar_rows(data["partial_normal_form"], ring)
    residual = parse_scalar_rows(data["residual_series"], ring)
    P, Q, _, _ = reconstruct(ring, data["d"], F, M, residual, depth)
    return {
        "m": ring.m,
        "d": data["d"],
        "n": ring.n,
        "depth": depth,
        "reconstructed_P": as_coefficients(ring.decode(P)),
        "reconstructed_Q": as_coefficients(ring.decode(Q)),
    }


def symmetric_data(P, Q, depth):
    ring, d = check_pair(P, Q)
    guard_depth = max(depth, d + ring.n - 1)
    qs = ring.encode(Q, ring.n - guard_depth)
    S = symmetric_schur(ring, qs, guard_depth)
    M = ring.conjugate(ring.encode(P, 1 - ring.n), S, 1 - ring.n)
    return ring, d, S, M


def report(P, Q, F, depth, frames=False):
    ring, d, S, M = symmetric_data(P, Q, depth)
    jet = jet_matrix(ring, M)
    characteristic, minimal = spectral_polynomials(jet)

    def display(symbol):
        return as_scalar_rows(symbol, ring.period)

    result = {
        "m": ring.m,
        "n": ring.n,
        "d": d,
        "depth": depth,
        "embedding_P": display(ring.encode(P, d - depth)),
        "embedding_Q": display(ring.encode(Q, ring.n - depth)),
        "symmetric_S_star": display(ring.window(S, -depth)),
        "jet_matrix": as_coefficients({0: jet})["0"],
        "characteristic": str(sp.factor(characteristic)),
        "minimal": str(sp.factor(minimal)),
    }
    if F is not None:
        data = classify(P, Q, F, depth)
        p1, q1, _, _ = reconstruct(ring, d, F, data.M, data.residual, depth)
        if p1 != ring.encode(P, d - depth) or q1 != ring.encode(Q, ring.n - depth):
            raise ArithmeticError("Восстановленная пара отличается от исходной в вычисленных весах")
        r = sp.igcd(ring.n, d)
        chart, pu, pv, mult, orders = infinity_branch(F, d // r, ring.n // r, depth)
        result.update(
            F=str(F),
            partial_normal_form=display(data.M),
            residual_series=display(data.residual),
            normalized_S=display(data.S),
            classical_W=as_coefficients(ring.decode(data.T, differential=False)),
            formal_L=display(data.L),
            formal_G=display(data.G),
            reconstructed_P=as_coefficients(ring.decode(p1)),
            reconstructed_Q=as_coefficients(ring.decode(q1)),
            infinity={
                "point": chart,
                "u(z)": str(pu),
                "v(z)": str(pv),
                "multiplicity": mult,
                "blowup_orders": orders,
            },
        )
    else:
        W = interpolate(ring, evaluate_zero(ring, ring.window(S, -depth)), depth)
        result["classical_W"] = as_coefficients(ring.decode(W, differential=False))
    if frames:
        A, H, B, W, _ = wave_data(P, Q, depth)
        result.update(
            wave_A=as_coefficients({0: A})["0"],
            wave_H=as_coefficients(dict(enumerate(H))),
            wave_B=as_coefficients({0: B})["0"],
            wave_W=as_coefficients(W),
        )
    return result


def self_check():
    # Сопоставляем два способа построения матрицы и два способа восстановления пары.
    for name in EXAMPLES:
        P, Q, F = example(name)
        ring, d, _, M = symmetric_data(P, Q, 5)
        jet = jet_matrix(ring, M)
        assert from_jet_matrix(ring, jet) == M
        assert jet == jet_by_right_division(P, Q)
        characteristic, minimal = spectral_polynomials(jet)
        expected = {
            "cusp": X**2 - Y**3,
            "residual": X**2 - Y**3,
            "reducible": (X - Y) * (X - Y - 1),
            "nonreduced": (X**2 - Y**3) ** 2,
        }[name]
        assert sp.expand(minimal - expected) == 0
        if F is not None:
            data = classify(P, Q, F, 5)
            p1, q1, schur, classical = reconstruct(ring, d, F, data.M, data.residual, 5)
            assert p1 == ring.encode(P, d - 5) and q1 == ring.encode(Q, ring.n - 5)
            assert schur == data.S and classical == data.T
            assert not relation(ring, F, data.M, ring.shift(ring.n))
            assert sp.expand(characteristic - F ** (ring.m * sp.igcd(d, ring.n))) == 0
        A, H, _, _, _ = wave_data(P, Q, 6)
        assert sp.expand(spectral_polynomials(A)[1] - minimal) == 0
        ring2, p2, q2 = reconstruct_wave(A, H, d, 4)
        assert p2 == ring2.encode(P, d - 4) and q2 == ring2.encode(Q, ring2.n - 4)

    # Проверяем остаточный ряд и граничное условие при h=2.
    P, Q, F = example("residual")
    data = classify(P, Q, F, 5)
    ring = data.ring
    expected_residual = add(ring.shift(0), {(-3, h): sp.S.One for h in (2, 6)})
    assert data.residual == expected_residual
    assert residual_from_parameters(ring, 6, {(2, 1, 0, 1): 1}) == expected_residual
    pure_p, pure_q, _, _ = reconstruct(ring, 6, F, data.M, ring.shift(0), 5)
    assert pure_p == ring.shift(6) and pure_q == ring.shift(4)
    assert data.T == add(ring.shift(0), {(-3, h): -Z / 2 for h in (0, 2, 4, 6)})
    assert not ring.guard(data.S) and ring.guard(data.T) == [(-3, 2, 2)]

    # Проверяем формальный ряд и пример с неинъективным старшим символом.
    a = Algebra(2, 2)
    non_polynomial = {2: sp.eye(2), 0: sp.diag(1 / (1 - x), 0)}
    prefix = a.encode(non_polynomial, -4)
    assert a.fixed_order(prefix, 2, monic=True)
    assert a.decode(prefix)[0][0, 0] == sum(x**k for k in range(5))
    scalar_shift = {(0, h): sp.S.One if h % 2 == 0 else sp.S.Zero for h in range(4)}
    assert a.fixed_order(scalar_shift, 0)
    sparse = a.encode({3: sp.diag(1, 0), 0: sp.diag(0, x)})
    assert not a.fixed_order(sparse, 3, monic=True)
    assert not a.scalar_top_injective(sparse) and a.scalar_top_injective(prefix)
    assert a.differential_bound(prefix) == 2
    test_formal_coefficients()
    print(
        "Проверки пройдены. Воспроизведены четыре примера, оба способа восстановления, калибровка и ветвь на бесконечности."
    )


def test_formal_coefficients():
    Q = {2: sp.eye(2), 0: sp.Matrix([[0, 1 / (1 - x)], [0, x]])}
    P = differential_product(Q, Q)
    F = X - Y**2
    data = classify(P, Q, F, 5)
    p1, q1, _, _ = reconstruct(data.ring, 4, F, data.M, data.residual, 5)
    assert p1 == data.ring.encode(P, -1) and q1 == data.ring.encode(Q, -3)
    A, H, _, _, _ = wave_data(P, Q, 8)
    ring, p2, q2 = reconstruct_wave(A, H, 4, 4, check_identity=False)
    assert p2 == ring.encode(P, 0) and q2 == ring.encode(Q, -2)
    R = {1: sp.eye(2), 0: x * sp.eye(2)}
    P0, Q0, _ = normalize_pair(R, R, 4)
    assert P0 == Q0 == {1: sp.eye(2)}
    assert preserves_marking(X**3 - Y, 1, 3, 2, (X + 2) ** 3 - X**3)
    assert not preserves_marking(X**3 - Y**2, 2, 3, 1, 0)
    _, a, b, multiplicity, orders = infinity_branch(X**5 - Y**2 + X, 2, 5, 8)
    assert multiplicity == 3 and orders == [(3, 5), (3, 2), (1, 2)]
    assert sp.series(a**5 - b**3 + a * b**4, z, 0, 24).removeO() == 0


def summary(result):
    """Сводка для терминала. В самом отчёте сохраняются все коэффициенты."""
    m, d, n, k = (result[key] for key in ("m", "d", "n", "depth"))
    lines = [f"Матрицы {m} × {m}   |   ord P = {d}   |   ord Q = {n}   |   глубина {k}"]
    if "minimal" in result:
        lines.extend(
            [
                f"Минимальный многочлен       {result['minimal']}",
                f"Характеристический          {result['characteristic']}",
            ]
        )
    if "residual_series" in result:
        tail = [row for row in result["residual_series"] if row["shift"] != 0]
        if tail:
            lines.append("Поправки к единице в остаточном ряде")
            for row in tail:
                lines.append(
                    f"  сдвиг {row['shift']}, вычет {row['output_residue']} "
                    f"по модулю {row['period']}, коэффициент {row['polynomial']}"
                )
        else:
            lines.append("Остаточный ряд равен единице в вычисленных весах.")
        lines.append("Восстановленные коэффициенты совпали с исходными.")
    if "reconstructed_P" in result:
        lines.append(f"Вычислены веса P от {d - k} до {d} и Q от {n - k} до {n}.")
        if "minimal" not in result:
            for name in ("P", "Q"):
                for power, matrix in result["reconstructed_" + name].items():
                    entries = ", ".join("[" + ", ".join(row) + "]" for row in matrix)
                    lines.append(f"  {name}[{power}] = [{entries}]")
    if "wave_A" in result:
        lines.append("Вычислены волновые данные A, H, B и W.")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    options = parser.add_argument_group("Параметры")
    options.add_argument("-h", "--help", action="help", help="показать справку")
    source = options.add_mutually_exclusive_group()
    source.add_argument("--example", choices=EXAMPLES, help="встроенная пара (по умолчанию cusp)")
    source.add_argument("--input", type=Path, metavar="ФАЙЛ", help="JSON с P, Q и необязательным F")
    source.add_argument(
        "--reconstruct", type=Path, metavar="ОТЧЁТ", help="восстановить пару по отчёту с F"
    )
    source.add_argument(
        "--self-check", action="store_true", help="проверить четыре примера и алгоритмы"
    )
    options.add_argument(
        "--depth", type=int, metavar="K", help="глубина вычислений (5 или глубина отчёта)"
    )
    options.add_argument("--frames", action="store_true", help="вычислить волновые данные")
    options.add_argument(
        "--summary", action="store_true", help="вывести краткий результат в терминал"
    )
    options.add_argument("--output", type=Path, metavar="ФАЙЛ", help="сохранить полный JSON")
    args = parser.parse_args(argv)
    if args.self_check:
        if not __debug__:
            parser.error("Для проверок запустите Python без флага -O")
        self_check()
        return
    if args.depth is not None and args.depth < 0:
        parser.error("Глубина должна быть неотрицательной")
    if args.reconstruct and args.frames:
        parser.error("Волновые данные вычисляются для исходной пары")
    try:
        if args.reconstruct:
            result = reconstruct_file(args.reconstruct, args.depth)
        else:
            problem = user_input(args.input) if args.input else example(args.example or "cusp")
            depth = 5 if args.depth is None else args.depth
            result = report(*problem, depth, frames=args.frames)
        if args.output:
            output = json.dumps(result, ensure_ascii=False, indent=2)
            args.output.write_text(output + "\n", encoding="utf-8")
        if args.summary:
            print(summary(result))
        elif not args.output:
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except KeyError as exc:
        parser.error(f"В JSON отсутствует обязательное поле {exc}")
    except (OSError, ValueError, TypeError, ArithmeticError, sp.PolynomialError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
