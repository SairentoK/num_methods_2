import csv
import math
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from tochn import gauss
from bad_matrix import generate_system
from cond import condition_number

matplotlib.use('Agg')
OUTPUT = Path(__file__).resolve().parent / 'figures'
SIZES = [3, 5, 10, 15, 20, 25, 30]
EPS_VALUES = [1e-6, 1e-5, 1e-4, 1e-3]


def norm_inf(v):
    return max(abs(value) for value in v)


def compute_experiments():
    records = []
    for eps in EPS_VALUES:
        for n in SIZES:
            A, b = generate_system(n, eps)
            x_exact = [0.0] * (n - 1) + [1.0 / (1.0 + eps)]
            x = gauss(A, b)
            delta = [x[i] - x_exact[i] for i in range(n)]
            residual = [b[i] - sum(A[i][j] * x[j] for j in range(n)) for i in range(n)]
            records.append({
                'n': n,
                'eps': eps,
                'cond_inf': condition_number(A),
                'error_inf': norm_inf(delta),
                'relative_error': norm_inf(delta) / norm_inf(x_exact),
                'residual_inf': norm_inf(residual),
                'is_exact_in_float': norm_inf(delta) == 0,
            })
    return records


def create_graphs(records):
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 120})

    def save(name):
        plt.tight_layout()
        plt.savefig(OUTPUT / name, dpi=220)
        plt.close()

    # 1. Главный график: рост обусловленности с размерностью
    plt.figure(figsize=(9, 5.5))
    for eps in EPS_VALUES:
        data = [r for r in records if r['eps'] == eps]
        plt.semilogy([r['n'] for r in data], [r['cond_inf'] for r in data], 'o-', label=f'ε = {eps:.0e}')
    plt.xlabel('Размерность системы n')
    plt.ylabel('Число обусловленности κ∞(A)')
    plt.title('Обусловленность матрицы в зависимости от размерности')
    plt.legend()
    save('01_condition_vs_n.png')

    # 2. Ошибка: нулевые результаты изображаются на горизонтальной оси 0,
    # а не пропадают из-за логарифмической шкалы.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for eps in EPS_VALUES:
        data = [r for r in records if r['eps'] == eps]
        ax.plot([r['n'] for r in data], [r['error_inf'] for r in data], 'o-', label=f'ε = {eps:.0e}')
    ax.set_yscale('symlog', linthresh=1e-16)
    ax.set_xlabel('Размерность системы n')
    ax.set_ylabel('Фактическая абсолютная погрешность ||x − x*||∞')
    ax.set_title('Погрешность метода Гаусса в зависимости от размерности')
    ax.legend()
    ax.text(0.01, 0.02, 'Нули сохранены. Нерегулярность связана с округлением.', transform=ax.transAxes, fontsize=8)
    save('02_gauss_error_vs_n.png')

    # 3. Зависимость обусловленности от параметра при фиксированных n
    plt.figure(figsize=(9, 5.5))
    for n in [3, 5, 10, 20, 30]:
        data = sorted([r for r in records if r['n'] == n], key=lambda r: r['eps'])
        plt.loglog([r['eps'] for r in data], [r['cond_inf'] for r in data], 'o-', label=f'n = {n}')
    plt.xlabel('Параметр матрицы ε')
    plt.ylabel('Число обусловленности κ∞(A)')
    plt.title('Обусловленность в зависимости от параметра матрицы')
    plt.legend()
    save('03_condition_vs_epsilon.png')

    # 4. Фактическая ошибка против обусловленности — только экспериментальные точки.
    # Соединять их линиями нельзя: ошибки округления не монотонны.
    plt.figure(figsize=(9, 5.5))
    for eps in EPS_VALUES:
        data = [r for r in records if r['eps'] == eps]
        positives = [r for r in data if r['error_inf'] > 0]
        plt.scatter([r['cond_inf'] for r in positives], [r['error_inf'] for r in positives], label=f'ε = {eps:.0e}',
                    s=45)
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Число обусловленности κ∞(A)')
    plt.ylabel('Фактическая погрешность ||x − x*||∞')
    plt.title('Обусловленность и фактическая ошибка метода Гаусса')
    plt.legend()
    plt.figtext(0.13, 0.01, 'Нулевые ошибки не отображаются на логарифмической оси; они сохранены в CSV.', fontsize=8)
    save('04_error_vs_condition.png')

    # Таблица всех численных значений (включая точные нули).
    with (OUTPUT / 'graph_data.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), delimiter=';')
        writer.writeheader()
        writer.writerows(records)


def main():
    records = compute_experiments()
    create_graphs(records)
    print(f'Готово: {len(records)} экспериментов, 4 графика и graph_data.csv в {OUTPUT}')
    for eps in EPS_VALUES:
        example = [r for r in records if r['eps'] == eps]
        print(f'ε={eps:.0e}: κ∞(n={SIZES[0]})={example[0]["cond_inf"]:.3e}; '
              f'κ∞(n={SIZES[-1]})={example[-1]["cond_inf"]:.3e}')


if __name__ == '__main__':
    main()
