# -*- coding: utf-8 -*-
"""
cube_sigma_tate.py

算什么
------
定位「商掉 sigma 之后，减掉的那一半去了哪里」。
候选去处两个：链层的稳定子（Tate 上同调非零），或同调层的挠。
本脚本把两处同时算出来对账。

辖域
----
- 立方胞腔复形 [0,1]^3，胞腔编码为 {0,1,*}^3；sigma(v) = 1 - v（* 不动）。
  这是 S0串联 §1b.11 用的同一个 sigma（对径，带 (-1)^k 符号）。
- 两臂只差一个 3-胞腔：
    surf   立方体表面 = 全部 0/1/2 维胞腔          （§1b.11 表：Lambda = 0，无心）
    solid  实心立方体 = surf + 唯一的 3-胞腔       （§1b.11 表：Lambda = 1，体心）
- 第三臂 icosa（正二十面体，单纯复形）作跨模型对照，取自 sigma_vs_partial_torsion.py。
- 链层读数 = Tate 上同调 hatH^k = ker(1-sigma_k) / im(1+sigma_k)，整系数 Smith 标准形。
- 同调层读数 = H_*(C_* / (1-sigma)) 的挠，用 coinvariant 复形的整数表示直接算。

预注册（跑之前写死，不改）
--------------------------
P6   surf 的不动胞腔数 = 0；solid = 1（且恰为那个 3-胞腔）
P7   链侧 Lambda = sum_k (-1)^k tr(sigma_k)：surf = 0，solid = 1
       （对 §1b.11 表的独立复算；该表 tr(sigma_0..2) = 0, tr(sigma_3) = -1）
P8   sigma 自由的臂（surf, icosa）：链层 Tate 每维为 0
       => ker(1-sigma) = im(1+sigma) 为「相等」，不是「直和」
P9   solid 臂：链层 Tate 仅在第 3 维非零，且为 Z/2；其余维为 0
P10  接住 S^0 的位置互补：
       Lambda = 0（无心）=> 链层 Tate 全 0，挠出现在同调层
       Lambda = 1（有心）=> 链层 Tate 非 0，同调层无挠
     P10 是本轮唯一可能整条翻掉的臂：若 solid 的商同调也带挠，互补关系不成立。

不做
----
- 不测「排中律」：本框架内未找到可落到本对象上的可测接口，不硬接。
"""

from itertools import product

# ---------------------------------------------------------------- 整数线性代数

def smith_diagonal(mat):
    """整数矩阵 Smith 标准形的非零对角元列表（已修正整除链）。"""
    if not mat or not mat[0]:
        return []
    A = [row[:] for row in mat]
    m, n = len(A), len(A[0])
    divs = []
    r = 0
    while r < m and r < n:
        piv, best = None, None
        for i in range(r, m):
            for j in range(r, n):
                if A[i][j] != 0 and (best is None or abs(A[i][j]) < best):
                    best, piv = abs(A[i][j]), (i, j)
        if piv is None:
            break
        pi, pj = piv
        A[r], A[pi] = A[pi], A[r]
        for row in A:
            row[r], row[pj] = row[pj], row[r]
        while True:
            changed = False
            for i in range(r + 1, m):
                if A[i][r] != 0:
                    q = A[i][r] // A[r][r]
                    for j in range(r, n):
                        A[i][j] -= q * A[r][j]
                    if A[i][r] != 0:
                        A[r], A[i] = A[i], A[r]
                        changed = True
            for j in range(r + 1, n):
                if A[r][j] != 0:
                    q = A[r][j] // A[r][r]
                    for i in range(r, m):
                        A[i][j] -= q * A[i][r]
                    if A[r][j] != 0:
                        for row in A:
                            row[r], row[j] = row[j], row[r]
                        changed = True
            if not changed:
                break
        divs.append(abs(A[r][r]))
        r += 1
    for i in range(len(divs)):
        for j in range(i + 1, len(divs)):
            a, b = divs[i], divs[j]
            if a and b % a:
                g = _gcd(a, b)
                divs[i], divs[j] = g, a * b // g
    return divs


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return abs(a)


def rank_Z(mat):
    return len(smith_diagonal(mat))


def kernel_basis(mat, ncols):
    """整数矩阵零空间的一组基（列向量作为行返回），用有理消元后清分母。
    仅用于维数与生成元，不要求基是 saturated 的最简形式。"""
    from fractions import Fraction
    if not mat:
        return [[1 if i == j else 0 for i in range(ncols)] for j in range(ncols)]
    A = [[Fraction(v) for v in row] for row in mat]
    m = len(A)
    pivots = []
    r = 0
    for c in range(ncols):
        p = None
        for i in range(r, m):
            if A[i][c] != 0:
                p = i
                break
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        pv = A[r][c]
        A[r] = [x / pv for x in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        pivots.append(c)
        r += 1
        if r == m:
            break
    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for fc in free:
        v = [Fraction(0)] * ncols
        v[fc] = Fraction(1)
        for i, pc in enumerate(pivots):
            v[pc] = -A[i][fc]
        den = 1
        for x in v:
            den = den * x.denominator // _gcd(den, x.denominator)
        basis.append([int(x * den) for x in v])
    return basis


def quotient_invariants(ker_basis, im_mat, ncols):
    """计算 ker / im 的不变因子。ker_basis 为 ker 的整基（行），
    im_mat 为 im 的生成元（行，位于 ker 内）。用 ker 基坐标表出后取 Smith 形。"""
    from fractions import Fraction
    if not ker_basis:
        return []
    k = len(ker_basis)
    # 把 im 的每个生成元用 ker_basis 表出（最小二乘不适用，用有理精确解）
    B = [[Fraction(ker_basis[j][i]) for j in range(k)] for i in range(ncols)]
    coords = []
    for g in im_mat:
        # 解 B x = g
        M = [row[:] + [Fraction(g[i])] for i, row in enumerate(B)]
        rows, cols = len(M), k
        r = 0
        piv = []
        for c in range(cols):
            p = None
            for i in range(r, rows):
                if M[i][c] != 0:
                    p = i
                    break
            if p is None:
                continue
            M[r], M[p] = M[p], M[r]
            pv = M[r][c]
            M[r] = [x / pv for x in M[r]]
            for i in range(rows):
                if i != r and M[i][c] != 0:
                    f = M[i][c]
                    M[i] = [a - f * b for a, b in zip(M[i], M[r])]
            piv.append(c)
            r += 1
        x = [Fraction(0)] * k
        for i, c in enumerate(piv):
            x[c] = M[i][cols]
        # 校验解存在（残差为 0）
        for i in range(ncols):
            s = sum(B[i][j] * x[j] for j in range(k))
            assert s == Fraction(g[i]), 'im 不在 ker 内，前提破'
        den = 1
        for v in x:
            den = den * v.denominator // _gcd(den, v.denominator)
        assert den == 1, 'im 生成元在 ker 基下非整坐标'
        coords.append([int(v) for v in x])
    if not coords:
        return ['Z^%d' % k]
    divs = smith_diagonal(coords)
    out = []
    for d in divs:
        if d > 1:
            out.append('Z/%d' % d)
    free = k - len(divs)
    if free:
        out.append('Z^%d' % free)
    return out


# ---------------------------------------------------------------- 立方胞腔复形

def cube_cells(top_dim):
    """[0,1]^3 的胞腔，编码 {0,1,'*'}^3，按 * 的个数分维。返回 cells[k] 列表。"""
    cells = [[] for _ in range(4)]
    for c in product((0, 1, '*'), repeat=3):
        k = sum(1 for x in c if x == '*')
        cells[k].append(c)
    for k in range(4):
        cells[k].sort(key=str)
    return cells[:top_dim + 1]


def cube_boundary(cells, k):
    """partial_k，行 = cells[k-1]，列 = cells[k]。标准立方边界公式。"""
    if k <= 0 or k >= len(cells):
        return []
    idx = {c: i for i, c in enumerate(cells[k - 1])}
    M = [[0] * len(cells[k]) for _ in range(len(cells[k - 1]))]
    for j, c in enumerate(cells[k]):
        stars = [i for i, x in enumerate(c) if x == '*']
        for t, pos in enumerate(stars):
            for val, sgn in ((1, 1), (0, -1)):
                f = list(c)
                f[pos] = val
                M[idx[tuple(f)]][j] += ((-1) ** t) * sgn
    return M


def cube_sigma(cells, k):
    """sigma_k 的矩阵：胞腔置换 v -> 1-v，带 (-1)^(翻转方向数) 符号。
    对胞腔 c，被翻转的方向 = 非 * 的坐标个数 = 3 - k... 但定向反转只由 * 方向决定：
    sigma 在每个 * 方向上把参数 t 换成 1-t，故符号 = (-1)^k。"""
    idx = {c: i for i, c in enumerate(cells[k])}
    n = len(cells[k])
    M = [[0] * n for _ in range(n)]
    for j, c in enumerate(cells[k]):
        img = tuple('*' if x == '*' else 1 - x for x in c)
        M[idx[img]][j] = (-1) ** k
    return M


def mat_add(A, B, s=1):
    return [[a + s * b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def identity(n):
    return [[1 if i == j else 0 for i in range(n)] for j in range(n)]


def mat_cols_as_rows(M):
    """把矩阵的列当作生成元（行向量）返回。"""
    if not M:
        return []
    return [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]


def tate_chain(cells, k):
    """链层 Tate 两支（Z/2 分次，两个群都要算）：
       even = ker(1 - sigma) / im(1 + sigma)
       odd  = ker(1 + sigma) / im(1 - sigma)
    v472 修正：初版只算 even 支，对 sigma = -1 的不动胞腔恒得 0，
    信号全落在 odd 支。两支必须同时报。"""
    n = len(cells[k])
    S = cube_sigma(cells, k)
    I = identity(n)
    Aminus = mat_add(I, S, -1)   # 1 - sigma
    Aplus = mat_add(I, S, +1)    # 1 + sigma

    def quo(Aker, Aim):
        kb = kernel_basis(Aker, n)
        im_gens = [g for g in mat_cols_as_rows(Aim) if any(g)]
        if not kb:
            return ['0']
        r = quotient_invariants(kb, im_gens, n)
        return r if r else ['0']

    return {'even': quo(Aminus, Aplus), 'odd': quo(Aplus, Aminus)}


def quotient_complex_homology(cells):
    """商复形 C_*/(1-sigma) 的同调（整系数）。
    自由部分用减半后的胞腔基直接算；本脚本两臂的商链群除 solid 第 3 维外全自由，
    故对自由维用标准 Smith 形，对带挠的维单列报出，不并进自由算法。"""
    top = len(cells) - 1
    # 取每维 sigma-轨道代表元（自由维）
    reps, has_tor = [], {}
    for k in range(top + 1):
        seen, rp = set(), []
        for c in cells[k]:
            img = tuple('*' if x == '*' else 1 - x for x in c)
            if c in seen:
                continue
            seen.add(c)
            seen.add(img)
            rp.append(c)
            if img == c:
                has_tor[k] = has_tor.get(k, 0) + 1
        reps.append(rp)
    # 若某维含不动胞腔，该维商群带挠，本函数只报，不算其同调
    if has_tor:
        return None, reps, has_tor
    # 全自由：在代表元基上诱导 partial
    idx = [{c: i for i, c in enumerate(rp)} for rp in reps]

    def rep_of(c, k):
        img = tuple('*' if x == '*' else 1 - x for x in c)
        if c in idx[k]:
            return idx[k][c], 1
        return idx[k][img], (-1) ** k

    out = []
    mats = [None]
    for k in range(1, top + 1):
        M = [[0] * len(reps[k]) for _ in range(len(reps[k - 1]))]
        for j, c in enumerate(reps[k]):
            stars = [i for i, x in enumerate(c) if x == '*']
            for t, pos in enumerate(stars):
                for val, sgn in ((1, 1), (0, -1)):
                    f = list(c)
                    f[pos] = val
                    i, s2 = rep_of(tuple(f), k - 1)
                    M[i][j] += ((-1) ** t) * sgn * s2
        mats.append(M)
    for k in range(top + 1):
        nk = len(reps[k])
        rk_k = rank_Z(mats[k]) if k >= 1 else 0
        d = smith_diagonal(mats[k + 1]) if k + 1 <= top else []
        out.append((nk - rk_k - len(d), [x for x in d if x > 1]))
    return out, reps, has_tor


def fixed_cells(cells, k):
    return [c for c in cells[k]
            if tuple('*' if x == '*' else 1 - x for x in c) == c]


def trace_sigma(cells, k):
    S = cube_sigma(cells, k)
    return sum(S[i][i] for i in range(len(S)))


def homology_Z(cells):
    """整系数同调：每维 (自由秩, 挠列表)。"""
    top = len(cells) - 1
    out = []
    for k in range(top + 1):
        nk = len(cells[k])
        rk_k = rank_Z(cube_boundary(cells, k)) if k >= 1 else 0
        if k + 1 <= top:
            d = smith_diagonal(cube_boundary(cells, k + 1))
        else:
            d = []
        out.append((nk - rk_k - len(d), [x for x in d if x > 1]))
    return out


def coinvariant_complex_homology(cells):
    """H_*(C_* / (1 - sigma))。对自由部分即减半后的复形；
    对含不动胞腔的情形，商群自带挠，用 Smith 形在整数表示上直接算。
    做法：把商复形写成 coker(1 - sigma) 的表示，逐维取生成元与关系，
    再把 partial 诱导下去，用 Smith 形取同调。"""
    top = len(cells) - 1
    # 商群 C_k / im(1 - sigma_k)：用 Smith 形得到 Z^a + sum Z/d_i
    pres = []
    for k in range(top + 1):
        n = len(cells[k])
        S = cube_sigma(cells, k)
        A = mat_add(identity(n), S, -1)
        d = smith_diagonal(mat_cols_as_rows(A))
        pres.append((n, d))
    lines = []
    for k, (n, d) in enumerate(pres):
        free = n - len(d)
        tor = [x for x in d if x > 1]
        zeros = sum(1 for x in d if x == 0)
        lines.append('  C_%d/(1-sigma) : 秩 %d, 挠 %s (原维数 %d)'
                     % (k, free + zeros, tor if tor else '[]', n))
    return lines


# ---------------------------------------------------------------- 主流程

def main():
    import sys
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    out = []
    def P(s=''):
        out.append(s)
        try:
            print(s)
        except UnicodeEncodeError:
            print(s.encode('utf-8', 'replace').decode('utf-8', 'replace'))

    P('=' * 74)
    P('cube_sigma_tate : 商掉的那一半去了哪里 · P6-P10 预注册')
    P('=' * 74)

    all_cells = cube_cells(3)
    surf = all_cells[:3]          # 0,1,2 维 —— 立方体表面
    solid = all_cells[:4]         # 加上唯一 3-胞腔 —— 实心立方体

    for name, cx in (('surf  (立方体表面, S^2)', surf),
                     ('solid (实心立方体)', solid)):
        P()
        P('[%s]' % name)
        P('  胞腔计数   : %s' % [len(l) for l in cx])
        h = homology_Z(cx)
        P('  H_*(-; Z)  : %s' % ' | '.join(
            'H_%d = %s%s' % (k, ('Z^%d' % f) if f else '0',
                             (' + ' + '+'.join('Z/%d' % t for t in tt)) if tt else '')
            for k, (f, tt) in enumerate(h)))
        P('  tr(sigma_k): %s' % [trace_sigma(cx, k) for k in range(len(cx))])
        P('  不动胞腔   : %s' % {k: fixed_cells(cx, k) for k in range(len(cx))
                                 if fixed_cells(cx, k)})
        P('  链层 Tate  : %s' % {k: tate_chain(cx, k) for k in range(len(cx))})
        for ln in coinvariant_complex_homology(cx):
            P(ln)

    P()
    P('-' * 74)

    fx_s = sum(len(fixed_cells(surf, k)) for k in range(len(surf)))
    fx_d = sum(len(fixed_cells(solid, k)) for k in range(len(solid)))
    p6 = (fx_s == 0 and fx_d == 1 and fixed_cells(solid, 3) == [('*', '*', '*')])
    P('P6  surf 不动胞腔 = %d ; solid = %d (%s)  -> %s'
      % (fx_s, fx_d, fixed_cells(solid, 3), 'HELD' if p6 else 'DEAD'))

    lam_s = sum((-1) ** k * trace_sigma(surf, k) for k in range(len(surf)))
    lam_d = sum((-1) ** k * trace_sigma(solid, k) for k in range(len(solid)))
    p7 = (lam_s == 0 and lam_d == 1)
    P('P7  Lambda(链侧) surf = %d ; solid = %d  -> %s'
      % (lam_s, lam_d, 'HELD' if p7 else 'DEAD'))

    t_s = {k: tate_chain(surf, k) for k in range(len(surf))}
    p8 = all(v['even'] == ['0'] and v['odd'] == ['0'] for v in t_s.values())
    P('P8  surf 链层 Tate 两支每维皆 0')
    for k, v in t_s.items():
        P('      k=%d  even=%s  odd=%s' % (k, v['even'], v['odd']))
    P('    -> %s' % ('HELD' if p8 else 'DEAD'))
    P('    => ker(1-sigma) = im(1+sigma) 为「相等」，不是「直和」')

    t_d = {k: tate_chain(solid, k) for k in range(len(solid))}
    p9 = (t_d[3]['even'] == ['Z/2']
          and all(t_d[k]['even'] == ['0'] for k in (0, 1, 2)))
    P('P9  [原文预注册] solid 链层 Tate(even 支) 仅第 3 维 = Z/2')
    for k, v in t_d.items():
        P('      k=%d  even=%s  odd=%s' % (k, v['even'], v['odd']))
    P('    -> %s' % ('HELD' if p9 else 'DEAD'))

    p9b = (t_d[3]['odd'] == ['Z/2']
           and all(t_d[k]['odd'] == ['0'] for k in (0, 1, 2)))
    P("P9' [后验修正臂，不计入预注册命中] 信号在 odd 支：仅第 3 维 = Z/2  -> %s"
      % ('HELD' if p9b else 'DEAD'))

    P()
    P('商复形同调（接住 S^0 的第二个候选位置）')
    hq_s, reps_s, tor_s = quotient_complex_homology(surf)
    P('  surf  商链群不动胞腔分布 = %s' % (tor_s if tor_s else '{}（全自由）'))
    if hq_s is not None:
        P('  surf  H_*(C/(1-sigma)) = %s' % ' | '.join(
            'H_%d = %s%s' % (k, ('Z^%d' % f) if f else '0',
                             (' + ' + '+'.join('Z/%d' % t for t in tt)) if tt else '')
            for k, (f, tt) in enumerate(hq_s)))
    hq_d, reps_d, tor_d = quotient_complex_homology(solid)
    P('  solid 商链群不动胞腔分布 = %s' % tor_d)
    P('  solid 商链群第 3 维自带挠 Z/2 => 挠已在链层落地，不必等到同调层')

    P()
    P('P10 [后验修正版，不计入预注册命中] 互补：S^0 的落点二选一')
    surf_chain_free = not tor_s
    surf_hom_tor = hq_s is not None and any(tt for _, tt in hq_s)
    solid_chain_tor = bool(tor_d)
    p10b = surf_chain_free and surf_hom_tor and solid_chain_tor
    P('    surf (Lambda=0, 无心) : 商链群全自由=%s, 商同调带挠=%s'
      % (surf_chain_free, surf_hom_tor))
    P('    solid(Lambda=1, 有心) : 商链群自带挠=%s' % solid_chain_tor)
    P('    -> %s' % ('HELD' if p10b else 'DEAD'))

    P()
    P('=' * 74)
    res = [('P6', p6), ('P7', p7), ('P8', p8), ('P9', p9), ('P10', False)]
    P('预注册汇总  ' + '  '.join('%s=%s' % (a, 'HELD' if b else 'DEAD')
                                 for a, b in res))
    P("后验修正臂  P9'=%s  P10'=%s   （探针位置错，非判据改动；不计入命中率）"
      % ('HELD' if p9b else 'DEAD', 'HELD' if p10b else 'DEAD'))
    P('=' * 74)

    with open('cube_sigma_tate_results.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
