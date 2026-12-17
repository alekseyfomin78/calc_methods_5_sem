"""Задание № 7, вариант 8. Вычисление определённого интеграла."""

from math import acos, cos, exp, log2, pi, sin, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

A, B = 1.8, 2.3
BETA = 3 / 5
EPS = 1e-6


def f(x):
    return 3.7 * cos(1.5*x) * exp(-4*x/3) + 2.4 * sin(4.5*x) * exp(2*x/3) + 4


def left(n):
    h = (B - A) / n
    return h * sum(f(A + i*h) for i in range(n))


def middle(n):
    h = (B - A) / n
    return h * sum(f(A + (i + 0.5)*h) for i in range(n))


def trapezoid(n):
    h = (B - A) / n
    return h * ((f(A) + f(B))/2 + sum(f(A + i*h) for i in range(1, n)))


def simpson(n):
    # На каждом из n отрезков берём оба конца и середину.
    return (trapezoid(n) + 2 * middle(n)) / 3


def moments(left_t, right_t, count):
    """Моменты веса t^(-beta) после замены t = B - x."""
    mu = []
    for k in range(count):
        power = k + 1 - BETA
        mu.append((right_t**power - left_t**power) / power)
    return np.array(mu)


def cardano(a, b, c):
    """Три действительных корня t^3 + a*t^2 + b*t + c = 0."""
    # Подстановка t = y - a/3 даёт y^3 + p*y + q = 0.
    p = b - a*a/3
    q = 2*a**3/27 - a*b/3 + c
    radius = sqrt(-p/3)
    angle = acos(-q / (2 * radius**3)) / 3
    return np.array([2*radius*cos(angle + 2*pi*k/3) - a/3 for k in range(3)])


def newton_cotes(l, r):
    mu = moments(l, r, 3)
    nodes = np.array([l, (l + r)/2, r])
    weights = np.linalg.solve([np.ones(3), nodes, nodes**2], mu)
    return nodes, weights


def gauss(l, r):
    mu = moments(l, r, 6)
    # Кубический многочлен ортогонален 1, t и t^2 с данным весом.
    matrix = [mu[0:3], mu[1:4], mu[2:5]]
    c, b, a = np.linalg.solve(matrix, -mu[3:6])
    nodes = cardano(a, b, c)
    weights = np.linalg.solve([np.ones(3), nodes, nodes**2], mu[:3])
    return nodes, weights


def weighted(n, rule):
    """Суммируем малые квадратуры на [0, B - A] в переменной t."""
    h = (B - A) / n
    total = 0
    for i in range(n):
        nodes, weights = rule(i*h, (i + 1)*h)
        for t, w in zip(nodes, weights):
            total += w * f(B - t)
    return total


def accuracy(rule, reference):
    # Три сетки с шагами 4h, 2h, h. На каждом шаге добавляем одну сетку.
    s1 = weighted(1, rule)
    s2 = weighted(2, rule)
    n = 4
    print("  N         h          S(h)          m      Ричардсон   |J - S(h)|")
    while n <= 1024:
        s3 = weighted(n, rule)
        ratio = (s1 - s2) / (s2 - s3)
        if ratio > 1:
            m = log2(ratio)  # правило Эйткена
            # Ричардсон, r = 2. Неизвестные: J, C_m*h^m, C_(m+1)*h^(m+1).
            # Добавляем сетку с шагом 4h/3, чтобы не повторять тройку Эйткена.
            extra = weighted(3*n//4, rule)
            matrix = [[1, -k**m, -k**(m+1)] for k in (2, 4/3, 1)]
            j, _, _ = np.linalg.solve(matrix, [s2, extra, s3])
            error = abs(j - s3)
            print(f"{n:3}  {(B-A)/n:10.7f}  {s3:14.11f}  {m:7.3f}  "
                  f"{error:11.3e}  {abs(reference-s3):11.3e}")
            if error <= EPS:
                return s3, n
        s1, s2 = s2, s3
        n *= 2
    raise ValueError("На рассмотренных сетках точность не достигнута")


def main():
    # Эталоны для графиков и проверки. Для второго интеграла t = (B-A)*u^5.
    # Число 5 выбрано так, чтобы после замены в интеграле остался множитель u.
    u, w = np.polynomial.legendre.leggauss(32)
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
