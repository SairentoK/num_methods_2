def seidel(A, b, eps=1e-6, max_iter=10000):
    n = len(b)

    for i in range(n):
        off_diagonal = 0.0

        for j in range(n):
            if i != j:
                off_diagonal += abs(A[i][j])

        if abs(A[i][i]) <= off_diagonal:
            raise ValueError(
                "Нет строгого диагонального преобладания"
            )

    q = 0.0

    for i in range(n):
        lower_sum = 0.0
        upper_sum = 0.0

        for j in range(i):
            lower_sum += abs(A[i][j])

        for j in range(i + 1, n):
            upper_sum += abs(A[i][j])

        qi = upper_sum / (abs(A[i][i]) - lower_sum)
        q = max(q, qi)

    x = [0.0] * n

    for iteration in range(1, max_iter + 1):
        old_x = x.copy()

        for i in range(n):
            s = 0.0

            for j in range(n):
                if j != i:
                    s += A[i][j] * x[j]

            x[i] = (b[i] - s) / A[i][i]

        difference = max(
            abs(x[i] - old_x[i])
            for i in range(n)
        )

        error_estimate = q / (1 - q) * difference

        if error_estimate <= eps:
            return x, iteration, error_estimate

    raise RuntimeError("Не достигнута заданная точность")



import math


def seidel_experiment(A, b, eps=1e-6, max_iter=10000):
    n = len(b)

    x = [0.0] * n

    # Проверяем диагональные элементы
    for i in range(n):
        if A[i][i] == 0:
            raise ValueError("Нулевой диагональный элемент")

    for iteration in range(1, max_iter + 1):
        old_x = x.copy()

        # Одна итерация Зейделя
        for i in range(n):
            s = 0.0

            for j in range(n):
                if j != i:
                    s += A[i][j] * x[j]

            x[i] = (b[i] - s) / A[i][i]

        # Защита от переполнения и NaN
        if not all(math.isfinite(v) for v in x):
            return x, iteration, "расходимость"

        # Изменение приближений
        difference = max(
            abs(x[i] - old_x[i])
            for i in range(n)
        )

        # Вычисление невязки
        residual = 0.0

        for i in range(n):
            ax = 0.0

            for j in range(n):
                ax += A[i][j] * x[j]

            residual = max(residual, abs(b[i] - ax))

        # Проверка остановки
        if difference <= eps and residual <= eps:
            return x, iteration, "критерии выполнены"

    return x, max_iter, "лимит итераций"
