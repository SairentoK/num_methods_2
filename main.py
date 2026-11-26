import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tochn import gauss
from bad_matrix import generate_system
from cond import condition_number


def create_graphs(records):
    output = Path(__file__).resolve().parent / "figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    sizes = sorted({r["n"] for r in records})
    eps_values = sorted({r["eps"] for r in records})

    def save(filename):
        plt.tight_layout()
        plt.savefig(output / filename, dpi=200)
        plt.close()

    # 1: Обусловленность от размерности при фиксированном параметре матрицы
    plt.figure(figsize=(9, 5.5))
    for eps in eps_values:
        data = sorted((r for r in records if r["eps"] == eps), key=lambda r: r["n"])
        plt.semilogy([r["n"] for r in data], [r["condition"] for r in data], "o-", label=f"ε = {eps:.0e}")
    plt.xlabel("Размерность n")
    plt.ylabel("Число обусловленности κ∞(A)")
    plt.title("Обусловленность от размерности матрицы")
    plt.legend()
    save("01_condition_vs_n.png")

    # 2: Погрешность Гаусса. symlog позволяет показывать нулевые значения.
    plt.figure(figsize=(9, 5.5))
    for eps in eps_values:
        data = sorted((r for r in records if r["eps"] == eps and math.isfinite(r["gauss_error"])), key=lambda r: r["n"])
        plt.plot([r["n"] for r in data], [r["gauss_error"] for r in data], "o-", label=f"ε = {eps:.0e}")
    plt.yscale("symlog", linthresh=1e-16)
    plt.xlabel("Размерность n")
    plt.ylabel("||x(Гаусс) − x*||∞")
    plt.title("Фактическая погрешность метода Гаусса")
    plt.legend()
    save("02_gauss_error_vs_n.png")

    # 3: Обусловленность от параметра ε при фиксированной размерности
    plt.figure(figsize=(9, 5.5))
    for n in sizes:
        data = sorted((r for r in records if r["n"] == n), key=lambda r: r["eps"])
        plt.loglog([r["eps"] for r in data], [r["condition"] for r in data], "o-", label=f"n = {n}")
    plt.xlabel("Параметр матрицы ε")
    plt.ylabel("Число обусловленности κ∞(A)")
    plt.title("Обусловленность от параметра матрицы")
    plt.legend()
    save("03_condition_vs_epsilon.png")

    # 4: Фактическая ошибка от обусловленности (нельзя трактовать как
    # монотонную функцию; логарифмическая ось не допускает нулей).
    plt.figure(figsize=(9, 5.5))
    zeros = 0
    for eps in eps_values:
        data = [r for r in records if r["eps"] == eps and r["gauss_error"] > 0 and math.isfinite(r["condition"])]
        zeros += sum(r["eps"] == eps and r["gauss_error"] == 0 for r in records)
        if data:
            plt.scatter([r["condition"] for r in data], [r["gauss_error"] for r in data], label=f"ε = {eps:.0e}")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Число обусловленности κ∞(A)")
    plt.ylabel("||x(Гаусс) − x*||∞")
    plt.title("Погрешность Гаусса и обусловленность")
    plt.legend()
    plt.figtext(0.11, 0.01, f"Нулевые ошибки ({zeros}) не отображаются на логарифмической шкале.", fontsize=8)
    save("04_error_vs_condition.png")

    # 5: Итерации Зейделя, только действительно достигнутые допуски.
    # Данные берутся из того же вызова seidel_tests, что и таблица.
    plt.figure(figsize=(9, 5.5))
    any_line = False
    for eps in eps_values:
        data = sorted((r for r in records if r["eps"] == eps and 1e-6 in r["seidel"]), key=lambda r: r["n"])
        if data:
            plt.plot([r["n"] for r in data], [r["seidel"][1e-6][0] for r in data], "o-", label=f"ε = {eps:.0e}")
            any_line = True
    plt.xlabel("Размерность n")
    plt.ylabel("Число итераций")
    plt.title("Метод Зейделя: итерации для допуска 10⁻⁶")
    if any_line:
        plt.legend()
    save("05_seidel_iterations_vs_n.png")
    print(f"\nПять графиков сохранены в {output}")


# Бесконечная норма вектора
def norm_inf(x):
    return max(abs(v) for v in x)


# Фактическая погрешность решения
def calculate_error(x, x_exact):
    return norm_inf([
        x[i] - x_exact[i]
        for i in range(len(x))
    ])


# Невязка системы
def calculate_residual(A, b, x):
    n = len(b)
    r = []

    for i in range(n):
        ax = 0.0

        for j in range(n):
            ax += A[i][j] * x[j]

        r.append(b[i] - ax)

    return norm_inf(r)


# Экспериментальная реализация метода Зейделя
def seidel_tests(A, b, tolerances, max_iter=500):
    n = len(b)
    x = [0.0] * n
    results = {}

    status = "лимит итераций"
    last_iteration = 0
    last_residual = float("nan")
    last_norm = float("nan")

    for iteration in range(1, max_iter + 1):
        old_x = x.copy()
        last_iteration = iteration

        # Одна итерация метода Зейделя
        for i in range(n):
            s = 0.0

            for j in range(n):
                if j != i:
                    s += A[i][j] * x[j]

            x[i] = (b[i] - s) / A[i][i]

        # Проверка переполнения
        if not all(math.isfinite(v) for v in x):
            status = "переполнение"
            break

        # Изменение последовательных приближений
        difference = norm_inf([
            x[i] - old_x[i] for i in range(n)
        ])

        # Невязка
        r = calculate_residual(A, b, x)

        last_residual = r
        last_norm = norm_inf(x)

        # Проверка заданных точностей
        for tol in tolerances:
            if tol not in results:
                if difference <= tol and r <= tol:
                    results[tol] = (x.copy(), iteration)

        if len(results) == len(tolerances):
            status = "все критерии выполнены"
            break

        # Защита от сильного роста приближений
        if last_norm > 1e15:
            status = "сильный рост приближений"
            break

    diagnostics = {
        "status": status,
        "iteration": last_iteration,
        "residual": last_residual,
        "norm": last_norm
    }

    return results, diagnostics


def main():
    # Размерности исследуемых матриц
    sizes = [3, 5, 10, 20, 50, 100]

    # Параметры плохо обусловленной системы
    matrix_eps_values = [1e-3, 1e-4, 1e-5, 1e-6]

    # Требуемая точность решения методом Зейделя
    tolerances = [10.0 ** (-k) for k in range(6, 13)]
    graph_records = []

    with open(
            "results.csv", "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file, delimiter=";")

        writer.writerow([
            "Размерность",
            "Параметр матрицы",
            "Число обусловленности",
            "Метод",
            "Требуемая точность",
            "Итерации",
            "Фактическая погрешность",
            "Невязка",
            "Статус"
        ])

        for matrix_eps in matrix_eps_values:
            print("\n" + "=" * 75)
            print(f"ПАРАМЕТР МАТРИЦЫ = {matrix_eps:.0e}")
            print("=" * 75)

            for n in sizes:
                A, b = generate_system(n, matrix_eps)

                # Аналитически известное решение
                x_exact = (
                        [0.0] * (n - 1)
                        + [1.0 / (1.0 + matrix_eps)]
                )

                print(f"\nРазмерность n = {n}")

                # ЧИСЛО ОБУСЛОВЛЕННОСТИ
                try:
                    cond = condition_number(A)
                    print(
                        f"Число обусловленности: {cond:.6e}"
                    )
                except (ValueError, ZeroDivisionError) as e:
                    cond = float("nan")
                    print("Ошибка вычисления обусловленности:", e)

                graph_record = {"n": n, "eps": matrix_eps, "condition": cond,
                                "gauss_error": float("nan"), "seidel": {}}

                # МЕТОД ГАУССА
                try:
                    x_g = gauss(A, b)

                    err_g = calculate_error(x_g, x_exact)
                    res_g = calculate_residual(A, b, x_g)
                    graph_record["gauss_error"] = err_g

                    print(
                        f"Гаусс: погрешность = {err_g:.4e}, "
                        f"невязка = {res_g:.4e}"
                    )

                    writer.writerow([
                        n, matrix_eps, cond, "Гаусс",
                        "", "", err_g, res_g, "успешно"
                    ])

                except (ValueError, ZeroDivisionError) as e:
                    print("Гаусс: ошибка:", e)

                    writer.writerow([
                        n, matrix_eps, cond, "Гаусс",
                        "", "", "", "", str(e)
                    ])

                # МЕТОД ЗЕЙДЕЛЯ
                results, diagnostics = seidel_tests(
                    A, b, tolerances
                )

                print(
                    f"{'Точность':<12}"
                    f"{'Итерации':<12}"
                    f"{'Погрешность':<18}"
                    f"{'Невязка':<18}"
                )

                for tol in tolerances:
                    if tol in results:
                        x_s, iterations = results[tol]

                        err_s = calculate_error(
                            x_s, x_exact
                        )
                        res_s = calculate_residual(
                            A, b, x_s
                        )

                        print(
                            f"{tol:<12.0e}"
                            f"{iterations:<12}"
                            f"{err_s:<18.4e}"
                            f"{res_s:<18.4e}"
                        )

                        writer.writerow([
                            n, matrix_eps, cond, "Зейдель",
                            tol, iterations,
                            err_s, res_s,
                            "критерии выполнены"
                        ])

                    else:
                        print(
                            f"{tol:<12.0e}"
                            f"{'Не достигнута':<12}"
                        )

                        writer.writerow([
                            n, matrix_eps, cond, "Зейдель",
                            tol,
                            diagnostics["iteration"],
                            "",
                            diagnostics["residual"],
                            diagnostics["status"]
                        ])

                graph_record["seidel"] = {tol: (iteration, calculate_error(x_s, x_exact))
                                          for tol, (x_s, iteration) in results.items()}
                graph_records.append(graph_record)

                # Диагностика Зейделя
                if diagnostics["status"] != "все критерии выполнены":
                    print(
                        f"Статус: {diagnostics['status']}"
                    )
                    print(
                        f"Последняя итерация: "
                        f"{diagnostics['iteration']}"
                    )
                    print(
                        f"Последняя невязка: "
                        f"{diagnostics['residual']:.4e}"
                    )
                    print(
                        f"Норма приближения: "
                        f"{diagnostics['norm']:.4e}"
                    )

    print("\nРезультаты сохранены в results.csv")
    create_graphs(graph_records)


if __name__ == "__main__":
    main()
