EPS = 1e-9
def zeros(n, m):
    # создание нулевой матрицы размера n x m
    return [[0.0] * m for _ in range(n)]

def identity(n):
    # создание единичной матрицы
    mat = zeros(n, n)
    for i in range(n):
        mat[i][i] = 1.0
    return mat

def mat_copy(a):
    # глубокое копирование матрицы, чтобы не менять оригинал
    return [row[:] for row in a]

def mat_sub(a, b):
    # поэлементное вычитание матриц a - b
    n, m = len(a), len(a[0])
    return [[a[i][j] - b[i][j] for j in range(m)] for i in range(n)]

def mat_mul(a, b):
    # матричное умножение c = a * b
    n, m, k = len(a), len(b), len(b[0])
    c = zeros(n, k)
    for i in range(n):
        for j in range(k):
            s = 0.0
            for t in range(m):
                s += a[i][t] * b[t][j]
            c[i][j] = s
    return c

def mat_vec_mul(a, v):
    # умножение матрицы a на вектор-столбец v (возвращает список)
    n = len(a)
    res = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(len(v)):
            s += a[i][j] * v[j]
        res[i] = s
    return res

def mat_pow(a, k):
    # возведение матрицы в степень k бинарным методом
    n = len(a)
    result = identity(n)
    base = mat_copy(a)
    while k > 0:
        if k % 2 == 1:
            result = mat_mul(result, base)
        base = mat_mul(base, base)
        k //= 2
    return result

def transpose(a):
    # транспонирование матрицы
    n, m = len(a), len(a[0])
    return [[a[i][j] for i in range(n)] for j in range(m)]

# метод гаусса, ранг, ядро, определитель

def gauss_rref(a):
    # приведение к упрощенному ступенчатому виду
    # возвращает приведенную матрицу и список индексов ведущих столбцов
    a = mat_copy(a)
    n, m = len(a), len(a[0])
    row = 0
    pivots = []
    for col in range(m):
        if row >= n:
            break
        # поиск пивота с максимальным модулем
        pivot_row = None
        max_val = EPS
        for i in range(row, n):
            if abs(a[i][col]) > max_val:
                max_val = abs(a[i][col])
                pivot_row = i
        if pivot_row is None:
            continue
        # перестановка строк
        a[row], a[pivot_row] = a[pivot_row], a[row]
        # нормировка ведущей строки
        div = a[row][col]
        for j in range(col, m):
            a[row][j] /= div
        # зануление столбца во всех остальных строках
        for i in range(n):
            if i != row:
                factor = a[i][col]
                for j in range(col, m):
                    a[i][j] -= factor * a[row][j]
        pivots.append(col)
        row += 1
    return a, pivots

def rank(a):
    # ранг матрицы = количество ведущих столбцов в rref
    _, pivots = gauss_rref(a)
    return len(pivots)

def null_space(a):
    # базис ядра (нуль-пространства) матрицы
    # возвращает список векторов-строк
    r, pivots = gauss_rref(a)
    n, m = len(a), len(a[0])
    free_vars = [j for j in range(m) if j not in pivots]
    basis = []
    for free in free_vars:
        vec = [0.0] * m
        vec[free] = 1.0
        # выражаем главные переменные через свободные
        for i, p in enumerate(pivots):
            vec[p] = -r[i][free]
        basis.append(vec)
    return basis

def det(a):
    # определитель через приведение к треугольному виду
    a = mat_copy(a)
    n = len(a)
    sign = 1
    for i in range(n):
        # поиск пивота
        pivot = i
        while pivot < n and abs(a[pivot][i]) < EPS:
            pivot += 1
        if pivot == n:
            return 0.0
        if pivot != i:
            a[i], a[pivot] = a[pivot], a[i]
            sign *= -1
        # зануление поддиагональных элементов
        div = a[i][i]
        for j in range(i + 1, n):
            factor = a[j][i] / div
            for k in range(i, n):
                a[j][k] -= factor * a[i][k]
    res = float(sign)
    for i in range(n):
        res *= a[i][i]
    return res

# поиск собственных значений через делители

def get_divisors(n):
    # нахождение всех целых делителей числа n
    n = int(round(abs(n)))
    if n == 0:
        return [0]
    divs = set()
    for i in range(1, int(n ** 0.5) + 1):
        if n % i == 0:
            divs.add(i)
            divs.add(-i)
            divs.add(n // i)
            divs.add(-(n // i))
    return sorted(list(divs))

def char_poly_eval(a, lam):
    # вычисление det(a - lam * i)
    n = len(a)
    identity_mat = identity(n)
    m = mat_sub(a, [[lam * identity_mat[i][j] for j in range(n)] for i in range(n)])
    return det(m)

def find_eigenvalues(a):
    # поиск целых собственных значений через делители определителя
    n = len(a)
    d = det(a)
    candidates = set()

    if abs(d) > EPS:
        # если det != 0, корни являются делителями определителя
        candidates.update(get_divisors(d))
    else:
        # если det == 0, то 0 точно является корнем
        candidates.add(0)
        # для поиска остальных корней используем след и ограниченный перебор
        tr = sum(a[i][i] for i in range(n))
        if abs(tr) > EPS:
            candidates.update(get_divisors(tr))
        for x in range(-50, 51):
            candidates.add(x)

    eigenvalues = []
    checked = set()
    for lam in candidates:
        if lam in checked:
            continue
        checked.add(lam)
        # проверяем, является ли lam корнем хар. многочлена
        if abs(char_poly_eval(a, lam)) < EPS:
            # находим алгебраическую кратность через стабилизацию ранга
            b = mat_sub(a, [[lam if i == j else 0 for j in range(n)] for i in range(n)])
            k = 1
            prev_rank = n
            while True:
                r = rank(mat_pow(b, k))
                if r == prev_rank:
                    break
                prev_rank = r
                k += 1
            alg_mult = n - prev_rank
            eigenvalues.extend([lam] * alg_mult)
    return sorted(eigenvalues)

# построение жорданова базиса (лестница)

def is_independent(vec, basis_list):
    # проверка линейной независимости вектора от набора
    if not basis_list:
        return True
    mat = transpose(basis_list + [vec])
    r_full = rank(mat)
    mat_base = transpose(basis_list)
    r_base = rank(mat_base)
    return r_full > r_base

def compute_jordan_basis_and_j(a, lam):
    # построение жорданова базиса и информации о блоках для конкретного lambda
    n = len(a)
    b = mat_sub(a, [[lam if i == j else 0 for j in range(n)] for i in range(n)])

    kernels = []
    ranks = []
    k = 0
    current_power = identity(n)

    # находим ядра и ранги степеней b до стабилизации
    while True:
        r = rank(current_power)
        ranks.append(r)
        ker = null_space(current_power)
        kernels.append(ker)
        if k > 0 and ranks[k] == ranks[k - 1]:
            q = k - 1
            break
        k += 1
        current_power = mat_mul(current_power, b)
        if k > n:
            q = k - 1
            break

    if 'q' not in locals():
        q = len(kernels) - 1

    chains = {i: [] for i in range(1, q + 1)}

    # строим лестницу сверху вниз (от q к 1)
    for k in range(q, 0, -1):
        ker_k = kernels[k]
        ker_prev = kernels[k - 1] if k > 1 else []

        # текущий базис начинается с базиса предыдущего ядра
        current_span = list(ker_prev)

        # добавляем образы генераторов с более высоких уровней j > k
        for j in range(k + 1, q + 1):
            for v in chains[j]:
                img = v[:]
                for _ in range(j - k):
                    img = mat_vec_mul(b, img)
                if is_independent(img, current_span):
                    current_span.append(img)

        # дополняем базис новыми векторами из ядра n_k
        new_generators = []
        for v in ker_k:
            if is_independent(v, current_span):
                current_span.append(v)
                new_generators.append(v)

        chains[k] = new_generators

    # формируем цепочки и блоки j
    p_cols = []
    j_blocks_info = []

    for k in range(1, q + 1):
        for v in chains[k]:
            chain = []
            cur = v[:]
            chain.append(cur)
            for _ in range(k - 1):
                cur = mat_vec_mul(b, cur)
                chain.append(cur)
            # разворачиваем: сначала собственный вектор, затем присоединенные
            chain.reverse()
            p_cols.extend(chain)
            j_blocks_info.append((lam, k))

    return p_cols, j_blocks_info

# сборка реза и вывод

def build_j(blocks_info):
    # сборка жордановой матрицы j
    total_size = sum(size for _, size in blocks_info)
    j = zeros(total_size, total_size)
    idx = 0
    for lam, size in blocks_info:
        for i in range(size):
            j[idx + i][idx + i] = lam
            if i < size - 1:
                j[idx + i][idx + i + 1] = 1.0
        idx += size
    return j

def print_matrix(m, title=""):
    # красивый вывод матрицы
    print(f"\n{title}")
    for row in m:
        formatted = "  ".join(f"{x:7.2f}" if abs(x) > EPS else "   0.00" for x in row)
        print(f"  [{formatted}]")

def run_lab(a, test_name):
    # запуск теста с проверкой a * p == p * j
    print("\n" + "=" * 60)
    print(f"тест: {test_name}")
    print_matrix(a, "исходная матрица a:")

    n = len(a)
    eigenvalues = find_eigenvalues(a)
    print(f"\nнайденные собственные значения (с учетом кратности): {eigenvalues}")

    all_p_cols = []
    all_j_blocks = []

    unique_lams = sorted(list(set(eigenvalues)))
    for lam in unique_lams:
        p_cols, j_blocks = compute_jordan_basis_and_j(a, lam)
        all_p_cols.extend(p_cols)
        all_j_blocks.extend(j_blocks)

    if len(all_p_cols) != n:
        print(f"ошибка: найдено {len(all_p_cols)} базисных векторов, а должно быть {n}.")
        return

    # формируем матрицу p (векторы-столбцы)
    p_matrix = [[all_p_cols[j][i] for j in range(n)] for i in range(n)]
    j_matrix = build_j(all_j_blocks)

    print_matrix(p_matrix, "матрица перехода p:")
    print_matrix(j_matrix, "жорданова нормальная форма j:")

    # проверка: a * p == p * j
    ap = mat_mul(a, p_matrix)
    pj = mat_mul(p_matrix, j_matrix)
    diff = mat_sub(ap, pj)
    max_err = max(abs(diff[i][j]) for i in range(n) for j in range(n))

    print(f"\nпроверка a * p == p * j:")
    print(f"максимальная погрешность: {max_err:.2e}")
    if max_err < 1e-5:
        print("матрицы совпадают с заданной точностью!")
    else:
        print("матрицы не совпадают.")

# запуск тесты

if __name__ == "__main__":
    print("лабораторная работа: жорданова нормальная форма")

    # тест 1: диагонализуемая матрица
    a1 = [
        [2, 0, 0],
        [0, 3, 0],
        [0, 0, 5]
    ]
    run_lab(a1, "диагонализуемая матрица (разные корни)")

    # тест 2: нильпотентная матрица (все собств. значения 0)
    a2 = [
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0]
    ]
    run_lab(a2, "нильпотентная матрица (λ=0)")

    # тест 3: одна жорданова клетка максимального размера (4x4)
    a3 = [
        [2, 1, 0, 0],
        [0, 2, 1, 0],
        [0, 0, 2, 1],
        [0, 0, 0, 2]
    ]
    run_lab(a3, "одна клетка максимального размера 4x4 (λ=2)")

    # тест 4: пример из методички (стр. 9, пример 1)
    a4 = [
        [0, 1, 0],
        [-4, 4, 0],
        [-2, 1, 2]
    ]
    run_lab(a4, "пример из методички (λ=2, клетки 2x2 и 1x1)")