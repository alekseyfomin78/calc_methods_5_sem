"""Задание № 8, вариант 8. Решение задачи Коши методами РК2 и РК4.

Вектор y хранит обе неизвестные функции в порядке [y1, y2].
Во всех расчётах p — порядок метода (2 или 4), h — длина шага по x.
Погрешность измеряем евклидовой нормой вектора ошибок двух компонент.
"""

from math import ceil, cos, pi, sin, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import norm

# A и B задают систему уравнений, XI задаёт положение второй стадии РК2.
A, B, XI = 1 / 12, 1 / 20, 1 / 12
Y0 = np.array([B * pi, A * pi])
END = pi
EPS = 1e-4       # допуск для полной погрешности
RHO = 1e-5       # допуск для локальной погрешности


def f(y):
    """Вернуть вектор производных [y1', y2'] для текущего значения y.

    Args:
        y (np.ndarray): Значения [y1, y2] в текущей точке x.

    Returns:
        np.ndarray: Вектор производных [y1', y2'] в точке x.
    """
    # Правая часть этой системы не зависит от x.
    return np.array([A * y[1], -B * y[0]])


def exact(y, h):
    """Вычислить точное решение в точке x + h, если в точке x оно равно y.

    Для проверки полной ошибки начинаем с Y0, для локальной — со значения
    в начале текущего шага. При выборе шага точное решение не используем.

    Args:
        y (np.ndarray): Значения [y1, y2] в текущей точке x.
        h (float): Длина полного шага по x.

    Returns:
        np.ndarray: Точные значения [y1, y2] в точке x + h.
    """
    # Из системы следует y'' = -A * B * y для обеих компонент.
    # Поэтому решение выражается через синус и косинус с частотой w.
    w = sqrt(A * B)
    return y * cos(w * h) + np.array([A * y[1], -B * y[0]]) * sin(w * h) / w


def step(y, h, p, f0):
    """Выполнить один шаг РК2 или РК4 и вернуть обе компоненты нового y.

    Args:
        y (np.ndarray): Значения [y1, y2] в текущей точке x.
        h (float): Длина полного шага по x.
        p (int): Порядок метода Рунге — Кутты (2 или 4).
        f0 (np.ndarray): Заранее вычисленный вектор производных f(y).

    Returns:
        np.ndarray: Приближённые значения [y1, y2] в точке x + h.
    """
    # В каждом k уже есть множитель h. При сложении повторно он не нужен.
    k1 = h * f0
    if p == 2:
        # Из условий второго порядка при XI = 1/12 получаем b2 = 6, b1 = -5.
        k2 = h * f(y + XI * k1)
        b2 = 1 / (2 * XI)
        return y + (1 - b2) * k1 + b2 * k2

    # Классический РК4, формула (39). Для k2 и k3 оцениваем производные
    # в середине шага с разными приближениями y, для k4 — в конце шага.
    k2 = h * f(y + k1 / 2)
    k3 = h * f(y + k2 / 2)
    k4 = h * f(y + k3)
    return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6


def initial_step(p, tol):
    """Подобрать начальную длину шага по алгоритму со стр. 15 методички.

    Args:
        p (int): Порядок метода Рунге — Кутты (2 или 4).
        tol (float): Допуск на полную ошибку при постоянном шаге
            или на локальную ошибку при автоматическом выборе шага.

    Returns:
        float: Начальная длина шага по x.
    """
    # Здесь x0 = 0, поэтому max(|x0|, |xk|) = END.
    # Обе начальные производные ненулевые, пробный шаг Эйлера не нужен.
    delta = (1 / END) ** (p + 1) + norm(f(Y0)) ** (p + 1)
    return (tol / delta) ** (1 / (p + 1))


def uniform_grid(p, n):
    """Разбить [0, π] на n равных шагов и вычислить решение в узлах.

    Args:
        p (int): Порядок метода Рунге — Кутты (2 или 4).
        n (int): Число равных шагов на отрезке [0, π], больше нуля.

    Returns:
        list[np.ndarray]: Решение во всех n + 1 узлах, включая оба конца отрезка.
    """
    h = END / n
    # Первый элемент — начальное условие, последний — приближение в точке π.
    values = [Y0]
    for i in range(n):
        y = values[-1]
        values.append(step(y, h, p, f(y)))
    return values


def fixed(p, eps):
    """Подобрать постоянный шаг с допуском eps на полную ошибку в точке π.

    Args:
        p (int): Порядок метода Рунге — Кутты (2 или 4).
        eps (float): Допустимая полная погрешность в точке π.

    Returns:
        tuple: Результаты расчёта на равномерной сетке в следующем порядке:
            - xs (np.ndarray): координаты узлов от 0 до π.
            - coarse (list[np.ndarray]): значения [y1, y2] в этих узлах.
            - estimate (float): оценка полной ошибки в точке π по методу Рунге.
    """
    # Округляем число шагов вверх, чтобы попасть точно в π и не увеличить шаг.
    n = ceil(END / initial_step(p, eps))
    # Решаем задачу дважды на всём отрезке. На мелкой сетке шаг вдвое меньше.
    coarse = uniform_grid(p, n)
    fine = uniform_grid(p, 2 * n)
    # Сначала оцениваем ошибку мелкой сетки (68). Полная ошибка
    # пропорциональна h**p, отсюда пересчёт шага по формуле (72).
    error = norm(fine[-1] - coarse[-1]) / (2 ** p - 1)
    h = END / (2 * n) * (eps / error) ** (1 / p)
    n = ceil(END / h)

    # Возвращаем решение на n шагах, поэтому теперь нужен знаменатель
    # для грубой сетки. Расчёт с 2*n шагами служит для проверки.
    while True:
        coarse = uniform_grid(p, n)
        fine = uniform_grid(p, 2 * n)
        estimate = norm(fine[-1] - coarse[-1]) / (1 - 2 ** (-p))
        if estimate <= eps:
            return np.linspace(0, END, n + 1), coarse, estimate
        n *= 2


def double_step(y, h, p):
    """Сравнить один шаг h с двумя шагами h/2 из одной начальной точки.

    Args:
        y (np.ndarray): Значения [y1, y2] в текущей точке x.
        h (float): Длина полного шага по x.
        p (int): Порядок метода Рунге — Кутты (2 или 4).

    Returns:
        tuple: Результаты двойного просчёта в следующем порядке:
            - full (np.ndarray): решение после одного шага h.
            - halves (np.ndarray): решение после двух шагов h/2.
            - estimate (float): оценка локальной ошибки полного шага по формуле (78).
    """
    # Начальная производная общая для полного шага и первого полушага.
    f0 = f(y)
    full = step(y, h, p, f0)
    middle = step(y, h / 2, p, f0)
    # Второй полушаг начинаем из середины, поэтому вычисляем f заново.
    halves = step(middle, h / 2, p, f(middle))
    estimate = norm(halves - full) / (1 - 2 ** (-p))
    return full, halves, estimate


def adaptive(p, tol):
    """Пройти от 0 до π с допуском tol на локальную ошибку.

    Args:
        p (int): Порядок метода Рунге — Кутты (2 или 4).
        tol (float): Допустимая локальная погрешность на одном шаге.

    Returns:
        tuple: Результаты интегрирования в следующем порядке:
            - xs (np.ndarray): начальная точка и концы принятых шагов.
            - y (np.ndarray): приближённое решение в точке π.
            - ratios (list[float]): отношения истинной ошибки полного шага
              к её оценке по формуле (91). При нулевой оценке записывается NaN.
            - calls (int): число вызовов f с учётом отклонённых шагов.
    """
    x, y = 0.0, Y0
    h = initial_step(p, tol)
    calls = 1  # вычисление f при выборе начального шага
    xs = [x]
    ratios = []

    while x < END:
        # Последний шаг может оказаться короче предложенного.
        h = min(h, END - x)
        full, halves, estimate = double_step(y, h, p)
        # У РК2 и РК4 число стадий совпадает с порядком p.
        # Три шага с одной общей производной дают 3*p - 1 вызовов f.
        # Учитываем затраты и на попытки, которые придётся повторить.
        calls += 3 * p - 1

        # Четыре случая со стр. 14–15 методички.
        if estimate > tol * 2 ** p:
            # Даже для двух полушагов оценка ошибки превышает допуск.
            h /= 2
            continue  # повторяем шаг из той же точки
        if estimate > tol:
            # Ошибка двух полушагов примерно в 2**p раз меньше.
            # Принимаем их результат в точке x + h, далее уменьшаем шаг.
            new_y = halves
            next_h = h / 2
        elif estimate >= tol / 2 ** (p + 1):
            # Полный шаг подходит, но удвоение может превысить допуск.
            new_y = full
            next_h = h
        else:
            # Локальная ошибка растёт как h**(p+1). Запаса хватает на удвоение.
            new_y = full
            next_h = 2 * h

        # В формуле (91) сравниваем ошибку и оценку одного и того же
        # полного шага, начиная с текущего численного значения y.
        local_error = norm(exact(y, h) - full)
        # При нулевой оценке отношение не определено. На графике будет пропуск.
        ratios.append(local_error / estimate if estimate else np.nan)
        # Сначала продвигаемся на принятый шаг h, затем меняем его длину.
        x += h
        xs.append(x)
        y = new_y
        h = next_h

    return np.array(xs), y, ratios, calls


def main():
    """Вывести результаты частей 0–3 и сохранить четыре графика в graphs.png.

    Returns:
        None: Функция выводит результаты в консоль и сохраняет графики в graphs.png.
    """
    np.set_printoptions(precision=12)
    print("РК4 при h = 1. Полный шаг, два полушага, оценка Рунге:")
    print(*double_step(Y0, 1, 4), sep="\n")
    target = exact(Y0, END)
    print("Точное решение при x = π:", target)

    plt.switch_backend("Agg")  # сохраняем графики в файл без окна
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    errors, steps, quality, cost = axes.flat
    # Допуски от 10⁻¹ до 10⁻⁸ позволяют сравнить затраты при разной точности.
    tolerances = [10 ** (-i) for i in range(1, 9)]

    for p, style in [(2, "o-"), (4, "s--")]:
        label = f"РК{p}"
        xs, ys, estimate = fixed(p, EPS)
        # Полная ошибка включает влияние всех шагов от 0 до текущего x.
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
        # Разности соседних узлов дают длины принятых шагов.
        # Отношение ошибок относим к концу шага, поэтому пропускаем x = 0.
        steps.stairs(np.diff(xs), xs, baseline=None, label=label, linewidth=2)
        quality.plot(xs[1:], ratios, style, label=label)

        # Последний элемент результата adaptive — число вызовов f за весь расчёт.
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
