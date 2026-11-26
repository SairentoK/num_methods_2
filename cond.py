from tochn import gauss


def matrix_norm_inf(A):
    maximum = 0.0

    for row in A:
        row_sum = sum(abs(value) for value in row)
        maximum = max(maximum, row_sum)

    return maximum


def inverse_matrix(A):
    n = len(A)
    inverse = [[0.0] * n for _ in range(n)]

    for j in range(n):
        # j-й столбец единичной матрицы
        e = [0.0] * n
        e[j] = 1.0

        # Решаем A*x = e
        x = gauss(A, e)

        # Записываем решение в j-й столбец
        for i in range(n):
            inverse[i][j] = x[i]

    return inverse


def condition_number(A):
    A_inv = inverse_matrix(A)

    return matrix_norm_inf(A) * matrix_norm_inf(A_inv)


if __name__ == "__main__":
    A = [
        [6.0, 1.0, 1.0],
        [1.0, 8.0, 1.0],
        [1.0, 1.0, 10.0]
    ]

    print("Число обусловленности:", condition_number(A))
