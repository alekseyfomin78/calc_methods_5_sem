from math import ceil, cos, pi, sin, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import norm

# Вариант 8
A, B, XI = 1 / 12, 1 / 20, 1 / 12
Y0 = np.array([B * pi, A * pi])
END = pi
EPS = 1e-4       # допуск для полной погрешности
RHO = 1e-5       # допуск для локальной погрешности


def f(y):
    # Правая часть этой системы не зависит от x.
    return np.array([A * y[1], -B * y[0]])


def exact(y, h):
    """Точное решение через расстояние h от произвольного значения y."""
    w = sqrt(A * B)
    return y * cos(w * h) + np.array([A * y[1], -B * y[0]]) * sin(w * h) / w


def step(y, h, p, f0):
    # f0 = f(y) можно использовать и для шага h, и для первого полушага.
    k1 = h * f0
    if p == 2:
        k2 = h * f(y + XI * k1)
        b2 = 1 / (2 * XI)
        return y + (1 - b2) * k1 + b2 * k2

    # Классический РК4, формула (39)
    k2 = h * f(y + k1 / 2)
    k3 = h * f(y + k2 / 2)
    k4 = h * f(y + k3)
    return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6


def initial_step(p, tol):
    delta = (1 / END) ** (p + 1) + norm(f(Y0)) ** (p + 1)
    return (tol / delta) ** (1 / (p + 1))


def uniform_grid(p, n):
    h = END / n
    values = [Y0]
    for i in range(n):
        y = values[-1]
        values.append(step(y, h, p, f(y)))
    return values


def fixed(p, eps):
    # Пробный расчёт на двух сетках и подбор шага по формуле (72).
    n = ceil(END / initial_step(p, eps))
    coarse = uniform_grid(p, n)
    fine = uniform_grid(p, 2 * n)
    error = norm(fine[-1] - coarse[-1]) / (2 ** p - 1)
    h = END / (2 * n) * (eps / error) ** (1 / p)
    n = ceil(END / h)

    # Проверяем оценку для выбранной сетки из n шагов (грубой).
    while True:
        coarse = uniform_grid(p, n)
        fine = uniform_grid(p, 2 * n)
        estimate = norm(fine[-1] - coarse[-1]) / (1 - 2 ** (-p))
        if estimate <= eps:
            return np.linspace(0, END, n + 1), coarse, estimate
        n *= 2


def double_step(y, h, p):
    f0 = f(y)
    full = step(y, h, p, f0)
    middle = step(y, h / 2, p, f0)
    halves = step(middle, h / 2, p, f(middle))
    estimate = norm(halves - full) / (1 - 2 ** (-p))
    return full, halves, estimate


def adaptive(p, tol):
    x, y = 0.0, Y0
    h = initial_step(p, tol)
    calls = 1  # вычисление f при выборе начального шага
    xs = [x]
    ratios = []

    while x < END:
        h = min(h, END - x)
        full, halves, estimate = double_step(y, h, p)
        calls += 3 * p - 1

        if estimate > tol * 2 ** p:
            h /= 2
            continue  # повторяем шаг из той же точки
        if estimate > tol:
            new_y = halves
            next_h = h / 2
        elif estimate >= tol / 2 ** (p + 1):
            new_y = full
            next_h = h
        else:
            new_y = full
            next_h = 2 * h

        # В формуле (91) сравниваем ошибку и оценку одного и того же
        # полного шага, начиная с текущего численного значения y.
        local_error = norm(exact(y, h) - full)
        ratios.append(local_error / estimate if estimate else np.nan)
        x += h
        xs.append(x)
        y = new_y
        h = next_h

    return np.array(xs), y, ratios, calls


def main():
    np.set_printoptions(precision=12)
    print("РК4 при h = 1. Полный шаг, два полушага, оценка Рунге:")
    print(*double_step(Y0, 1, 4), sep="\n")
    target = exact(Y0, END)
    print("Точное решение при x = π:", target)

    plt.switch_backend("Agg")  # сохраняем графики в файл без окна
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    errors, steps, quality, cost = axes.flat
    tolerances = [10 ** (-i) for i in range(1, 9)]

    for p, style in [(2, "o-"), (4, "s--")]:
        label = f"РК{p}"
        xs, ys, estimate = fixed(p, EPS)
        true_errors = [norm(exact(Y0, x) - y) for x, y in zip(xs, ys)]
        print(f"\n{label}, постоянный шаг h = {xs[1]:.9f}")
        print("y(π) =", ys[-1])
        print(f"Оценка Рунге = {estimate:.6e}, ошибка = {true_errors[-1]:.6e}")
        errors.plot(xs, true_errors, style, label=label)

        xs, y, ratios, calls = adaptive(p, RHO)
        print(f"{label}, автоматический шаг, вызовов f = {calls}")
        print("Шаги:", np.diff(xs))
        print("y(π) =", y, "полная ошибка =", norm(target - y))
        print("Отношения по (91):", np.array(ratios))
        steps.stairs(np.diff(xs), xs, baseline=None, label=label, linewidth=2)
        quality.plot(xs[1:], ratios, style, label=label)

        counts = [adaptive(p, tol)[-1] for tol in tolerances]
        print("Вызовы f для допусков от 1e-1 до 1e-8:", counts)
        cost.semilogx(tolerances, counts, style, label=label)

    errors.set(title="Постоянный шаг", xlabel="x", ylabel="Норма полной ошибки")
    steps.set(title="Автоматический выбор шага", xlabel="x", ylabel="Длина шага h")
    quality.set(title="Точность оценки Рунге", xlabel="Конец шага x", ylabel="Ошибка / оценка")
    quality.axhline(1, color="gray", linestyle=":")
    quality.ticklabel_format(useOffset=False)
    cost.set(title="Вычислительные затраты", xlabel="Локальный допуск", ylabel="Число вызовов f")
    cost.invert_xaxis()
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.savefig(Path(__file__).with_name("graphs.png"), dpi=160)


if __name__ == "__main__":
    main()
