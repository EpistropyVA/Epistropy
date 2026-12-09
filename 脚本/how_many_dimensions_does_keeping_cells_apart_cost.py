"""问：让 K 的不相交胞在背景里保持不相撞，要几维？只用 S⁰ 能算吗？

删积（deleted product）K~ = { sigma x tau : sigma, tau 为 K 的不相交胞 }，
对换 (x,y) -> (y,x) 是自由的 Z/2 作用，即一个 S⁰ 作用。
K 嵌入 R^n ==> 有等变映射 K~ -> S^{n-1} = Sigma^{n-1} S⁰（x,y -> (x-y)/|x-y|）
           ==> 上同调指数 ind(K~) <= n-1，其中 ind = max{ k : w^k != 0 }，
               w 是该二重覆盖的第一 Stiefel-Whitney 类。
故 ind + 1 是嵌入维数的下界，只用 F₂ 线性代数算，不用 R。

算法：等变链映射 f_k : C_k(K~) -> F₂[Z/2]（标准分解），逐级构造：
  取每个轨道一个代表 c，f_{k-1}(dc) 落在 ker(1+s) = {0, 1+s}；
  若为 1+s 取 f_k(c)=1，否则 f_k(c)=0，再等变延拓。
  w^k 的上链：轨道 [c] -> eps(f_k(c))，在商复形 Q 上判是否上边缘。

判据的两臂：秩用手写位掩码 ＋ galois。
证伪臂（预注册，写在跑之前）：
  N1 K4（平面）w²=0；若 w²!=0 算法错。
  N2 K5、K33 w²!=0 而 w³=0；若 K5 的 w²=0 算法错。
  N3 Delta⁶ 的 2-骨架 w⁴!=0（van Kampen–Flores）；若为 0 算法错。
  N4 六点 RP² w³!=0（不嵌入 R³，Wu）；若为 0，则 w³ 这格是空闸。
  N5 三角形边界 C3 w¹!=0、w²=0（S¹ 嵌入 R²，不嵌入 R¹）。
主张（预注册）：
  M1 Fano 复形 ind=2、K7 ind=2、K7 环面 ind=2 ⟹ 嵌入维数下界恰 3。
  M2「坐标维 = 嵌入维」若在 PG(3,2) 断开，须 ind(PG(3,2) 线复形) = 4 或更高。
     ind <= 3 ⟹ M2 这条上界路判死（本臂不给上界）。
"""
import itertools, sys
import numpy as np
import galois

GF2 = galois.GF(2)


def rank_bitmask(rows):
    """rows: list of python ints. F₂ rank by Gaussian elimination."""
    piv = {}
    r = 0
    for x in rows:
        while x:
            h = x.bit_length() - 1
            if h in piv:
                x ^= piv[h]
            else:
                piv[h] = x
                r += 1
                break
    return r


def closure(facets):
    faces = set()
    for f in facets:
        f = tuple(sorted(f))
        for k in range(1, len(f) + 1):
            for s in itertools.combinations(f, k):
                faces.add(s)
    return faces


def boundary(s):
    if len(s) == 1:
        return []
    return [s[:i] + s[i + 1:] for i in range(len(s))]


def deleted_product(facets, maxdim):
    faces = sorted(closure(facets), key=lambda t: (len(t), t))
    cells = {}
    for a in faces:
        for b in faces:
            if set(a) & set(b):
                continue
            d = len(a) + len(b) - 2
            cells.setdefault(d, []).append((a, b))
    return cells


def cell_boundary(c):
    a, b = c
    return [(x, b) for x in boundary(a)] + [(a, y) for y in boundary(b)]


def rep(c):
    a, b = c
    return (a, b) if a < b else (b, a)


def swap(c):
    return (c[1], c[0])


def powers_of_w(facets, kmax=6, arm="bitmask"):
    cells = deleted_product(facets, kmax)
    top = max(cells)
    # f[c] in {(a0,a1)}: coefficient of 1 and of s, stored as bit pair
    f = {}
    for c in cells[0]:
        # 0-cell: f_0(rep)=1, f_0(swap rep)=s
        f[c] = (1, 0) if rep(c) == c else (0, 1)
    out = {}
    for k in range(1, top + 1):
        cochain = {}
        for c in cells[k]:
            if rep(c) != c:
                continue
            a0 = a1 = 0
            for d in cell_boundary(c):
                x = f[d]
                a0 ^= x[0]
                a1 ^= x[1]
            assert a0 == a1, "ker(1+s) 被破坏：链映射构造错"
            val = a0
            f[c] = (val, 0)
            f[swap(c)] = (0, val)
            cochain[c] = val
        # 判 cochain 是否上边缘：Q_k 上 delta(Q_{k-1}) 的列空间
        reps_k = [c for c in cells[k] if rep(c) == c]
        idx_k = {c: i for i, c in enumerate(reps_k)}
        reps_km1 = [c for c in cells[k - 1] if rep(c) == c]
        idx_km1 = {c: i for i, c in enumerate(reps_km1)}
        cols = [0] * len(reps_km1)
        for c in reps_k:
            for d in cell_boundary(c):
                cols[idx_km1[rep(d)]] ^= 1 << idx_k[c]
        target = 0
        for c, v in cochain.items():
            if v:
                target |= 1 << idx_k[c]
        if arm == "bitmask":
            r0 = rank_bitmask(cols)
            r1 = rank_bitmask(cols + [target])
        else:
            n = len(reps_k)
            M = np.zeros((len(cols), n), dtype=np.uint8)
            for i, x in enumerate(cols):
                for j in range(n):
                    M[i, j] = (x >> j) & 1
            r0 = int(np.linalg.matrix_rank(GF2(M)))
            T = np.zeros((1, n), dtype=np.uint8)
            for j in range(n):
                T[0, j] = (target >> j) & 1
            r1 = int(np.linalg.matrix_rank(GF2(np.vstack([M, T]))))
        nonzero = r1 > r0
        out[k] = nonzero
        if not nonzero:
            break
    ind = max([k for k, v in out.items() if v] + [0])
    return ind, out, {d: len(v) for d, v in cells.items()}


def fano_lines():
    pts = list(range(1, 8))
    L = set()
    for a, b in itertools.combinations(pts, 2):
        L.add(tuple(sorted((a, b, a ^ b))))
    return sorted(L)


def twin_lines():
    # 乘法孪生：F₈* 求逆作用在 Fano 线上（x³=x+1）
    def mul(a, b):
        r = 0
        for i in range(3):
            if (b >> i) & 1:
                r ^= a << i
        for i in (4, 3):
            if (r >> i) & 1:
                r ^= 0b1011 << (i - 3)
        return r

    inv = {}
    for a in range(1, 8):
        for b in range(1, 8):
            if mul(a, b) == 1:
                inv[a] = b
    return sorted(tuple(sorted(inv[x] for x in l)) for l in fano_lines())


def pg(n):
    pts = list(range(1, 2 ** n))
    L = set()
    for a, b in itertools.combinations(pts, 2):
        L.add(tuple(sorted((a, b, a ^ b))))
    return sorted(L)


RP2_6 = [(1, 2, 3), (1, 2, 4), (1, 3, 5), (1, 4, 6), (1, 5, 6),
         (2, 3, 6), (2, 4, 5), (2, 5, 6), (3, 4, 5), (3, 4, 6)]


def K(n):
    return list(itertools.combinations(range(n), 2))


def K33():
    return [(a, b) for a in range(3) for b in range(3, 6)]


def main():
    T = fano_lines() + twin_lines()
    assert len(set(T)) == 14
    # 环面闸：每边恰在 2 张面
    from collections import Counter
    cnt = Counter()
    for t in T:
        for e in itertools.combinations(t, 2):
            cnt[e] += 1
    assert set(cnt.values()) == {2} and len(cnt) == 21, "Fano+孪生不是闭曲面"

    cases = [
        ("C3 三角形边界", [(0, 1), (1, 2), (0, 2)], 1),
        ("K4", K(4), 1),
        ("K5", K(5), 2),
        ("K33", K33(), 2),
        ("K6", K(6), 2),
        ("K7", K(7), 2),
        ("RP²(6点)", RP2_6, 3),
        ("Δ⁶ 2-骨架", list(itertools.combinations(range(7), 3)), 4),
        ("PG(1,2) 一个面", [(1, 2, 3)], None),
        ("Fano 复形 7 面", fano_lines(), None),
        ("K7 环面 14 面", T, None),
    ]
    if "--big" in sys.argv:
        cases.append(("PG(3,2) 线复形 35 面", pg(4), None))
    for name, fac, exp in cases:
        i1, o1, c1 = powers_of_w(fac, arm="bitmask")
        i2 = i1
        if max(c1) <= 2 or "--big" not in sys.argv:
            i2, _, _ = powers_of_w(fac, arm="galois")
        flag = "" if exp is None else ("  PASS" if i1 == exp else f"  FAIL 期望 {exp}")
        same = "" if i1 == i2 else "  两臂不一致!"
        print(f"{name:22s} ind={i1}  ⟹ 嵌入维下界 {i1 + 1}  w 幂 {o1}  胞 {c1}{flag}{same}")


if __name__ == "__main__":
    main()
