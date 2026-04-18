import numpy as np
import matplotlib.pyplot as plt
import time

def f(x):
    """ Исходная измеримая функция f(x). """
    x = np.asarray(x)
    y = np.zeros_like(x)

    m1 = (x >= 0) & (x < 1)
    y[m1] = x[m1] ** 3

    m2 = (x >= 1) & (x <= 2.5)
    y[m2] = 2 * x[m2] ** 2

    m3 = (x > 2.5) & (x <= 4)
    y[m3] = 3

    return y


def f_n(x, n):
    """ Последовательность простых функций f_n(x). """
    fx = f(x)
    max_val = np.zeros_like(fx)
    for k in range(1, n + 1):
        gk = np.floor(k * fx) / k
        gk[fx >= k] = k
        max_val = np.maximum(max_val, gk)
    return max_val


def F(x):
    """ Функция F(x), порождающая меру Лебега-Стилтьеса. """
    return x * np.ceil(x)


# Построение графиков
x_plot = np.linspace(0, 4, 2000)

plt.figure(figsize=(10, 6))

# Функция f(x)
plt.plot(x_plot, f(x_plot), 'k-', linewidth=2, label='f(x)')

# Простые функции для разных n
colors = ['r', 'g', 'b']
for idx, n in enumerate([2, 5, 10]):
    plt.plot(x_plot, f_n(x_plot, n), color=colors[idx], linestyle='--',
             alpha=0.8, label=f'$f_n(x)$, n={n}')

plt.title('Аппроксимация измеримой функции $f(x)$ простыми функциями $f_n(x)$')
plt.xlabel('x')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig('fn_approximation.png')
plt.show()

# Численное интегрирование
eps = 1e-8
x_dense = np.arange(0, 4.0, 1e-5)
critical_points = np.array([1.0, 2.0, 2.5, 3.0, 4.0])
post_critical = critical_points + eps

x_dense = np.concatenate([x_dense, critical_points, post_critical])
x_dense = np.unique(x_dense)
x_dense.sort()

dx = np.diff(x_dense)
dF = np.diff(F(x_dense))

mask = x_dense[:-1] <= 4.0

analytical_L = 14.5
analytical_LS = 241 / 3  # ~ 80.3333

n_values = [10, 100, 1000]

print("\n--- Интеграл Лебега ---")
print(f"Аналитическое значение: {analytical_L}")
for n in n_values:
    t0 = time.time()
    fn_vals = f_n(x_dense[:-1][mask], n)
    int_L = np.sum(fn_vals * dx[mask])
    t1 = time.time()
    print(f"n={n:<4} | Значение: {int_L:.6f} | Ошибка: {abs(analytical_L - int_L):.6f} | Время: {t1 - t0:.4f} с")

print("\n--- Интеграл Лебега-Стилтьеса ---")
print(f"Аналитическое значение: {analytical_LS:.6f}")
for n in n_values:
    t0 = time.time()
    fn_vals = f_n(x_dense[:-1][mask], n)
    int_LS = np.sum(fn_vals * dF[mask])
    t1 = time.time()
    print(f"n={n:<4} | Значение: {int_LS:.6f} | Ошибка: {abs(analytical_LS - int_LS):.6f} | Время: {t1 - t0:.4f} с")