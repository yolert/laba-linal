from sympy import Matrix, sqrt, simplify, pprint, eye, zeros, I, symbols, solve
import random

# символьный алгоритм жнф

def compute_jordan_form_sympy(a):
    # вычисляет жнф и матрицу перехода для символьной матрицы a
    # возвращает j и p такие, что a = p * j * p^(-1)
    n = a.rows

    # находим характеристический многочлен и его переменную
    char_poly = a.charpoly()
    expr = char_poly.as_expr()
    var = char_poly.gen  # автоматически получаем переменную (обычно lambda)

    # находим корни и их кратности через точную факторизацию
    roots_dict = {}
    try:
        # roots() находит явные радикалы и их кратности
        roots_dict = char_poly.roots()
    except Exception:
        pass

    # если roots не справился, то solve как запасной вариант
    if not roots_dict:
        roots_list = solve(expr, var)
        for r in roots_list:
            roots_dict[r] = roots_dict.get(r, 0) + 1

    p_cols = []
    j_blocks = []

    for lam, alg_mult in roots_dict.items():
        lam = simplify(lam)
        b = a - lam * eye(n)

        # находим ядра степеней b и индекс стабилизации q
        kernels = []
        ranks = []
        k = 0
        current_power = eye(n)

        while True:
            r = current_power.rank()
            ranks.append(r)
            ker = current_power.nullspace()
            kernels.append(ker)

            # проверяем стабилизацию ранга
            if k > 0 and ranks[k] == ranks[k - 1]:
                q = k - 1
                break
            k += 1
            current_power = current_power * b
            if k > n:
                q = k - 1
                break

        if 'q' not in locals():
            q = len(kernels) - 1

        chains = {i: [] for i in range(1, q + 1)}

        # проверка линейной независимости через точный ранг sympy
        def is_independent_sym(vec, basis_list):
            if not basis_list:
                return True
            mat = Matrix.hstack(*basis_list, vec)
            return mat.rank() > Matrix.hstack(*basis_list).rank()

        # строим жорданову лестницу сверху вниз (от q к 1)
        for k in range(q, 0, -1):
            ker_k = kernels[k]
            ker_prev = kernels[k - 1] if k > 1 else []

            # текущий базис начинается с базиса предыдущего ядра
            current_span = list(ker_prev)

            # добавляем образы генераторов с более высоких уровней j > k
            for j in range(k + 1, q + 1):
                for v in chains[j]:
                    img = (b ** (j - k)) * v
                    if is_independent_sym(img, current_span):
                        current_span.append(img)

            # дополняем базис новыми векторами из ядра n_k
            new_generators = []
            for v in ker_k:
                if is_independent_sym(v, current_span):
                    current_span.append(v)
                    new_generators.append(v)
            chains[k] = new_generators

        # формируем цепочки и блоки j
        for k in range(1, q + 1):
            for v in chains[k]:
                chain = []
                cur = v
                for _ in range(k):
                    chain.append(cur)
                    cur = b * cur
                # разворачиваем: сначала собственный вектор, затем присоединенные
                chain.reverse()
                p_cols.extend(chain)

                # создаем жорданову клетку размера k
                j_block = zeros(k, k)
                for i in range(k):
                    j_block[i, i] = lam
                    if i < k - 1:
                        j_block[i, i + 1] = 1
                j_blocks.append(j_block)

    if not p_cols:
        return zeros(n, n), zeros(n, n)

    p = Matrix.hstack(*p_cols)

    # собираем блочно-диагональную матрицу j
    total_size = sum(b.rows for b in j_blocks)
    j = zeros(total_size, total_size)
    idx = 0
    for block in j_blocks:
        s = block.rows
        j[idx:idx + s, idx:idx + s] = block
        idx += s

    return j, p

# генератор тестовых матриц

def jordan_block_sym(lam, size):
    # создает жорданову клетку размера size с lambda на диагонали
    j = zeros(size, size)
    for i in range(size):
        j[i, i] = lam
        if i < size - 1:
            j[i, i + 1] = 1
    return j


def block_diag_sym(blocks):
    # собирает блочно-диагональную матрицу из списка блоков
    total_size = sum(b.rows for b in blocks)
    j = zeros(total_size, total_size)
    idx = 0
    for b in blocks:
        s = b.rows
        j[idx:idx + s, idx:idx + s] = b
        idx += s
    return j


def random_unimodular(n):
    # генерирует целочисленную матрицу с определителем ±1
    # гарантирует, что обратная матрица тоже будет целочисленной
    m = eye(n)
    for _ in range(n * 5):
        i, j = random.sample(range(n), 2)
        k = random.randint(-3, 3)
        if k != 0:
            m[i, :] = m[i, :] + k * m[j, :]
    return m


def run_test(name, lam, sizes):
    # генерирует тест, запускает алгоритм и проверяет результат
    print(f"\n{'=' * 60}")
    print(f"тест: {name} | λ = {lam} | клетки = {sizes}")
    print('=' * 60)

    # генерируем истинные j и p
    blocks = [jordan_block_sym(lam, s) for s in sizes]
    j_true = block_diag_sym(blocks)
    n = j_true.rows
    p_true = random_unimodular(n)

    # вычисляем a = p * j * p^(-1)
    a = simplify(p_true * j_true * p_true.inv())

    print("\nисходная матрица a:")
    pprint(a)

    # запускаем
    try:
        j_calc, p_calc = compute_jordan_form_sympy(a)

        print("\nвычисленная жнф j:")
        pprint(j_calc)

        # проверка: a * p == p * j (без вычисления обратной матрицы)
        diff = simplify(a * p_calc - p_calc * j_calc)
        is_zero = all(simplify(val) == 0 for val in diff)

        if is_zero:
            print("\na * p = p * j выполнено точно!")
        else:
            print("\nтождество не выполняется.")

    except Exception as e:
        print(f"\nошибка вычисления: {e}")


# запуск тестов

if __name__ == "__main__":
    print("продвинутый уровень а: символьное вычисление жнф")

    # тест 1: √2 — классический иррациональный корень
    run_test("√2 — клетка 3×3", sqrt(2), [3])

    # тест 2: √2 — несколько клеток разной длины
    run_test("√2 — клетки [2, 1]", sqrt(2), [2, 1])

    # тест 3: золотое сечение φ = (1+√5)/2
    phi = (1 + sqrt(5)) / 2
    run_test("золотое сечение φ — клетка 2×2", phi, [2])

    # тест 4: √3 — две одинаковые клетки
    run_test("√3 — клетки [2, 2]", sqrt(3), [2, 2])

    # тест 5: √2 + √3 (составное алгебраическое число)
    run_test("√2 + √3 — клетка 2×2", sqrt(2) + sqrt(3), [2])

    # тест 6: мнимая единица i
    run_test("мнимая единица i — клетки [2, 1]", I, [2, 1])

    # руками
    print(f"\n{'=' * 60}")
    print("ручной тест: моя матрица")
    print('=' * 60)

    a_manual = Matrix([
        [2, 1, 0],
        [0, 2, 0],
        [0, 0, sqrt(3)]
    ])

    print("\nисходная матрица a:")
    pprint(a_manual)

    try:
        j_calc, p_calc = compute_jordan_form_sympy(a_manual)

        print("\nвычисленная жнф j:")
        pprint(j_calc)

        # проверка: a * p == p * j
        diff = simplify(a_manual * p_calc - p_calc * j_calc)
        if all(simplify(val) == 0 for val in diff):
            print("\na * p = p * j выполнено точно!")
        else:
            print("\nошибка: тождество не выполняется.")
    except Exception as e:
        print(f"\nошибка вычисления: {e}")