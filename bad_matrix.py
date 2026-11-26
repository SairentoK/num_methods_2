def generate_system(n, matrix_eps):
    if n < 2:
        raise ValueError("Размерность должна быть >= 2")

    A = []

    for i in range(n):
        row = []

        for j in range(n):
            if i < j:
                value = -1.0 - matrix_eps

            elif i == j:
                value = 1.0 + matrix_eps

            else:
                value = matrix_eps

            row.append(value)

        A.append(row)

    # Правая часть: -1, -1, ..., -1, 1
    b = [-1.0] * (n - 1) + [1.0]

    return A, b
