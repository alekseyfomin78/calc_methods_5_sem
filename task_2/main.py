"""Задание № 7, вариант 8. Вычисление определённого интеграла."""

from math import acos, cos, exp, log2, pi, sin, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

A, B = 1.8, 2.3  # границы интегрирования по x
BETA = 3 / 5     # показатель степени в знаменателе веса
EPS = 1e-6       # допустимая абсолютная погрешность


def f(x):
    """Вычислить гладкую часть подынтегральной функции варианта 8.

    Args:
        x (float): Точка на отрезке [A, B].

    Returns:
        float: Значение f(x) без весового множителя.
    """
    return 3.7 * cos(1.5*x) * exp(-4*x/3) + 2.4 * sin(4.5*x) * exp(2*x/3) + 4


def left(n):
    """Вычислить интеграл без веса методом левых прямоугольников.

    Args:
        n (int): Положительное число равных частей отрезка [A, B].

    Returns:
        float: Приближённое значение интеграла от f(x) на [A, B].
    """
    h = (B - A) / n
    return h * sum(f(A + i*h) for i in range(n))


def middle(n):
    """Вычислить интеграл без веса методом средних прямоугольников.

    Args:
        n (int): Положительное число равных частей отрезка [A, B].

    Returns:
        float: Приближённое значение интеграла от f(x) на [A, B].
    """
    h = (B - A) / n
    return h * sum(f(A + (i + 0.5)*h) for i in range(n))


def trapezoid(n):
    """Вычислить интеграл без веса методом трапеций.

    Args:
        n (int): Положительное число равных частей отрезка [A, B].

    Returns:
        float: Приближённое значение интеграла от f(x) на [A, B].
    """
    h = (B - A) / n
    # Концы всего отрезка входят в одну трапецию, внутренние узлы — в две.
    return h * ((f(A) + f(B))/2 + sum(f(A + i*h) for i in range(1, n)))


def simpson(n):
    """Вычислить интеграл без веса по формуле Симпсона.

    Args:
        n (int): Положительное число равных частей отрезка [A, B].

    Returns:
        float: Приближённое значение интеграла от f(x) на [A, B].
    """
    # На каждом из n отрезков берём оба конца и середину.
    # После сложения получаем коэффициенты 1, 4, 1 с общим множителем h/6.
    return (trapezoid(n) + 2 * middle(n)) / 3


def moments(left_t, right_t, count):
    """Вычислить моменты веса t^(-BETA) после замены t = B - x.

    Args:
        left_t (float): Левая граница отрезка в переменной t.
        right_t (float): Правая граница отрезка в переменной t.
        count (int): Количество моментов, начиная с нулевого.

    Returns:
        np.ndarray: Моменты от μ₀ до μ_(count-1) на заданном отрезке.
    """
    mu = []
    for k in range(count):
        # Интегрируем t^(k - BETA) и подставляем границы отрезка.
        power = k + 1 - BETA
        mu.append((right_t**power - left_t**power) / power)
    return np.array(mu)


def cardano(a, b, c):
    """Найти три различных действительных корня кубического уравнения по Кардано.

    Args:
        a (float): Коэффициент при t² в уравнении t³ + a*t² + b*t + c = 0.
        b (float): Коэффициент при t.
        c (float): Свободный член.

    Returns:
        np.ndarray: Три корня уравнения, служащие узлами формулы Гаусса.
    """
    # Подстановка t = y - a/3 даёт y^3 + p*y + q = 0.
    p = b - a*a/3
    q = 2*a**3/27 - a*b/3 + c
    radius = sqrt(-p/3)
    angle = acos(-q / (2 * radius**3)) / 3
    return np.array([2*radius*cos(angle + 2*pi*k/3) - a/3 for k in range(3)])


def newton_cotes(l, r):
    """Построить трёхточечную формулу Ньютона — Котеса с весом t^(-BETA).

    Args:
        l (float): Левый конец малого отрезка в переменной t.
        r (float): Правый конец малого отрезка в переменной t.

    Returns:
        tuple: Два массива NumPy с узлами и соответствующими им весами.
    """
    mu = moments(l, r, 3)
    nodes = np.array([l, (l + r)/2, r])
    # Подбираем веса так, чтобы формула была точна для 1, t и t².
    weights = np.linalg.solve([np.ones(3), nodes, nodes**2], mu)
    return nodes, weights


def gauss(l, r):
    """Построить трёхточечную формулу Гаусса с весом t^(-BETA).

    Args:
        l (float): Левый конец малого отрезка в переменной t.
        r (float): Правый конец малого отрезка в переменной t.

    Returns:
        tuple: Два массива NumPy с узлами и соответствующими им весами.
    """
    # Для определения трёх узлов и трёх весов нужны моменты от μ₀ до μ₅.
    mu = moments(l, r, 6)
    # Кубический многочлен ортогонален 1, t и t^2 с данным весом.
    matrix = [mu[0:3], mu[1:4], mu[2:5]]
    c, b, a = np.linalg.solve(matrix, -mu[3:6])
    nodes = cardano(a, b, c)
    # Подбираем веса так, чтобы формула была точна для 1, t и t².
    weights = np.linalg.solve([np.ones(3), nodes, nodes**2], mu[:3])
    return nodes, weights


def weighted(n, rule):
    """Вычислить интеграл с весом, складывая квадратурные суммы малых отрезков.

    Args:
        n (int): Положительное число равных частей отрезка [0, B - A].
        rule (callable): Функция newton_cotes или gauss, возвращающая узлы и веса.

    Returns:
        float: Приближённое значение интеграла от f(x) с весом (B - x)^(-BETA).
    """
    h = (B - A) / n
    total = 0
    for i in range(n):
        nodes, weights = rule(i*h, (i + 1)*h)
        for t, w in zip(nodes, weights):
            # Возвращаемся к x = B - t. Вес t^(-BETA) уже учтён в коэффициенте w.
            total += w * f(B - t)
    return total


def accuracy(rule, reference):
    """Удваивать число разбиений, пока оценка ошибки не станет меньше или равна EPS.

    Args:
        rule (callable): Функция newton_cotes или gauss, возвращающая узлы и веса.
        reference (float): Эталон интеграла с весом только для вывода фактической ошибки.

    Returns:
        tuple: Приближение интеграла на последней сетке и число разбиений n.

    Raises:
        ValueError: Если при n до 1024 включительно точность не достигнута.
    """
    # Три сетки с шагами 4h, 2h, h. При удвоении n переиспользуем два последних результата.
    s1 = weighted(1, rule)
    s2 = weighted(2, rule)
    n = 4
    print("  N         h          S(h)          m      Ричардсон   |J - S(h)|")
    while n <= 1024:
        s3 = weighted(n, rule)
        # При уменьшении шага вдвое отношение разностей приближений близко к 2^m.
        ratio = (s1 - s2) / (s2 - s3)
        if ratio > 1:
            m = log2(ratio)  # правило Эйткена
            # Ричардсон, r = 2. Неизвестные: J, C_m*h^m, C_(m+1)*h^(m+1).
            # Добавляем сетку с шагом 4h/3, чтобы не повторять тройку Эйткена.
            extra = weighted(3*n//4, rule)
            matrix = [[1, -k**m, -k**(m+1)] for k in (2, 4/3, 1)]
            j, _, _ = np.linalg.solve(matrix, [s2, extra, s3])
            # Сравниваем уточнение Ричардсона с результатом на самой мелкой сетке.
            error = abs(j - s3)
            print(f"{n:3}  {(B-A)/n:10.7f}  {s3:14.11f}  {m:7.3f}  "
                  f"{error:11.3e}  {abs(reference-s3):11.3e}")
            if error <= EPS:
                return s3, n
        s1, s2 = s2, s3
        n *= 2
    raise ValueError("На рассмотренных сетках точность не достигнута")


def main():
    """Вывести результаты частей 1 и 2 и построить графики абсолютной ошибки.

    Returns:
        None: Функция печатает таблицы и сохраняет шесть графиков в graphs.png.
    """
    # Эталоны для графиков и проверки. Для второго интеграла t = (B-A)*u^5.
    # Число 5 выбрано так, чтобы после замены в интеграле остался множитель u.
    u, w = np.polynomial.legendre.leggauss(32)
    # Переносим узлы и веса Гаусса — Лежандра с [-1, 1] на [0, 1].
    u = (u + 1) / 2
    w = w / 2
    d = B - A
    plain = d * sum(wi*f(A + d*ui) for ui, wi in zip(u, w))
    special = 5*d**(1-BETA) * sum(wi*ui*f(B - d*ui**5) for ui, wi in zip(u, w))
    print(f"Эталон без веса {plain:.13f}, с весом {special:.13f}")

    methods = [
        ("Левые прямоугольники", left, plain),
        ("Средние прямоугольники", middle, plain),
        ("Трапеции", trapezoid, plain),
        ("Симпсон", simpson, plain),
        ("Ньютон — Котес с весом", lambda n: weighted(n, newton_cotes), special),
        ("Гаусс с весом", lambda n: weighted(n, gauss), special),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), layout="constrained")
    ns = [1, 2, 4, 8, 16, 32]
    print("\nЧасть 1. Приближения при N = 32")
    for ax, (name, method, reference) in zip(axes.flat, methods):
        values = [method(n) for n in ns]
        errors = [abs(reference - value) for value in values]
        print(f"{name:28} {values[-1]:.12f}   ошибка {errors[-1]:.3e}")
        ax.loglog(ns, errors, "o-", color="#176b87")
        ax.set_xticks(ns, labels=ns)
        ax.set(title=name, xlabel="Число разбиений N", ylabel="Абсолютная ошибка")
        ax.grid(alpha=0.3)
    fig.savefig(Path(__file__).with_name("graphs.png"), dpi=160)

    print("\nЧасть 2. Ньютон — Котес")
    accuracy(newton_cotes, special)
    print("\nЧасть 2. Гаусс")
    accuracy(gauss, special)


if __name__ == "__main__":
    main()
