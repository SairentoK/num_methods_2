def gauss(A, b):
    n = len(b)
    A = [row.copy() for row in A]
    b = b.copy()

    # прямой ход
    for k in range(n):
        max_row = k

        for i in range(k + 1, n):
            if abs(A[i][k]) > abs(A[max_row][k]):
                max_row = i

        A[k], A[max_row] = A[max_row], A[k]
        b[k], b[max_row] = b[max_row], b[k]

        if abs(A[k][k]) < 1e-14:
            raise ValueError("Нулевой или слишком малый ведущий элемент")

        for i in range(k + 1, n):
            m = A[i][k] / A[k][k]

            A[i][k] = 0.0

            for j in range(k + 1, n):
                A[i][j] -= m * A[k][j]

            b[i] -= m * b[k]

    # обратный ход
    x = [0.0] * n

    for i in range(n - 1, -1, -1):
        s = 0.0

        for j in range(i + 1, n):
            s += A[i][j] * x[j]

        x[i] = (b[i] - s) / A[i][i]

    return x
