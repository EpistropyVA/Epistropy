# -*- coding: utf-8 -*-
"""单 Fano 上 E₁ 为什么退化？p 奇时页深多深？（#66 · #69 同一台机器）

机器：g 作用于 𝔽_p 链复形，g 的阶是 p 的幂，N＝g−1，F^s＝im N^s，
Z_r^{s,n}＝{x∈F^s∩C_n: ∂x∈F^{s+r}}，
E_r^{s,n}＝Z_r^{s,n}／(Z_{r−1}^{s+1,n}＋∂Z_{r−1}^{s−r+1,n+1})，直接按定义算维数（numpy 精确 mod p）。
页总维数序列 [E₀,E₁,…]；max r ＝ 最后一个让总维数下降的 r。

两条独立路径：
  路径 A：上式的页总维数（Z_r 公式）。
  路径 B：严格性：∀s,n ∂(F^s C_{n+1}) ＝ F^s C_n ∩ im∂。与路径 A 不共用 Z_r 代码。
  定理（滤过复形，文献值）：E₁ 退化 ⟺ ∂ 对滤过严格。两路径逐格比对。
  ⚠ 本滤过下 ∂F^s＝N^s im∂，故「严格 ⟺ im∂ 纯」是定义展开，不是第三条读数，不单列。

#66 预言：K₇＋7 线（𝔽₂），63 个 2-幂阶元全部 max r＝0；
  分解 C ＝ [C₂≅im∂₂] ⊕ [s(I)≅I] ⊕ H₁' ⊕ ⟨J⟩，C₁ 一层维数 7＋6＋8＝21。
  机制的两个奇数：线有 3 边（r∂₂＝id）· 点数 7（J∉I，I 有等变补）。
  对照：环 C_m（m 偶）J∈I ⟹ 无补 ⟹ 严格失败 ⟹ max r＝1。
  FAIL 格：某 2-幂阶元 max r>0，或路径 A B 不一致。
#69 预言：𝔽₃ 上 环 C_m m＝3,9,27 配旋转 max r＝1；3-立方配体对角轮换 max r≤2。
  FAIL 格：环 max r>1。
  对照载体 AG(2,3)：K₉＋12 线，每边恰一线（Steiner），但线的边数 3≡0 mod 3，r∂₂≠id ⟹ Fano 机制断在 p＝3。只读数。
校准（立方 𝔽₂，文档值）：n＝3 rot90 页 [27,9,3,3,1,1]；n＝2 镜面 [9,3,1,1…]；环 m＝8 max r＝1。
证伪臂：单 Fano 配一个 3 阶元（不幂零）⟹ 机器必须拒绝。
"""
import os
import itertools
from itertools import combinations, product

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


# ---------- 线性代数 mod p ----------
def rref(M, p):
    """列空间的既约基：返回 (基矩阵，列为基向量)。"""
    M = np.array(M, dtype=np.int64) % p
    if M.size == 0:
        return np.zeros((M.shape[0] if M.ndim == 2 else 0, 0), dtype=np.int64)
    A = M.T.copy()  # 行＝原列
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        A[r] = A[r] * pow(int(A[r, c]), p - 2, p) % p
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] = (A[i] - A[i, c] * A[r]) % p
        r += 1
        if r == rows:
            break
    return A[:r].T.copy()


def rank(M, p):
    return rref(M, p).shape[1]


def nullspace(M, p):
    """M x ＝ 0 的基（列）。"""
    M = np.array(M, dtype=np.int64) % p
    m, n = M.shape
    A = M.copy()
    pivs = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        A[r] = A[r] * pow(int(A[r, c]), p - 2, p) % p
        for i in range(m):
            if i != r and A[i, c]:
                A[i] = (A[i] - A[i, c] * A[r]) % p
        pivs.append(c)
        r += 1
        if r == m:
            break
    free = [c for c in range(n) if c not in pivs]
    res = np.zeros((n, len(free)), dtype=np.int64)
    for k, f in enumerate(free):
        res[f, k] = 1
        for i, c in enumerate(pivs):
            res[c, k] = (-A[i, f]) % p
    return res


def intersect(U, V, p):
    if U.shape[1] == 0 or V.shape[1] == 0:
        return np.zeros((U.shape[0], 0), dtype=np.int64)
    K = nullspace(np.hstack([U, (-V) % p]), p)
    return rref((U @ K[:U.shape[1]]) % p, p)


class Filtered:
    def __init__(self, dims, d, G, p, name):
        """d[n]: C_n → C_{n−1}（n≥1）· G[n]: 作用矩阵。"""
        self.dims, self.d, self.G, self.p, self.name = dims, d, G, p, name
        self.top = len(dims) - 1
        for n in range(1, self.top + 1):
            lhs = (d[n] @ G[n]) % p
            rhs = (G[n - 1] @ d[n]) % p
            if not np.array_equal(lhs, rhs):
                raise ValueError("g 不是链映射")
            if n >= 2 and np.any((d[n - 1] @ d[n]) % p):
                raise ValueError("∂²≠0")
        self.N = [(G[n] - np.eye(dims[n], dtype=np.int64)) % p for n in range(self.top + 1)]
        self.F = []
        self.L = 0
        for n in range(self.top + 1):
            layers = [np.eye(dims[n], dtype=np.int64)]
            cur = layers[0]
            for s in range(1, sum(dims) + 2):
                cur = (self.N[n] @ cur) % p
                b = rref(cur, p)
                layers.append(b)
                cur = b
                if b.shape[1] == 0:
                    break
            else:
                raise ValueError("N 不幂零")
            self.F.append(layers)
            self.L = max(self.L, len(layers))

    def fil(self, n, s):
        if s <= 0:
            return np.eye(self.dims[n], dtype=np.int64)
        L = self.F[n]
        return L[s] if s < len(L) else np.zeros((self.dims[n], 0), dtype=np.int64)

    def Z(self, r, s, n):
        p = self.p
        B = self.fil(n, s)
        if n == 0 or B.shape[1] == 0:
            return B
        dB = (self.d[n] @ B) % p
        U = self.fil(n - 1, s + r)
        K = nullspace(np.hstack([dB, (-U) % p]), p)
        return rref((B @ K[:B.shape[1]]) % p, p)

    def E_dim(self, r, s, n):
        p = self.p
        Zr = self.Z(r, s, n)
        if r == 0:
            denom = self.fil(n, s + 1)
        else:
            parts = [self.Z(r - 1, s + 1, n)]
            if n < self.top:
                w = (self.d[n + 1] @ self.Z(r - 1, s - r + 1, n + 1)) % p
                parts.append(w)
            denom = rref(np.hstack(parts), p)
        return Zr.shape[1] - denom.shape[1]

    def pages(self):
        totals = []
        for r in range(0, self.L + 3):
            totals.append(sum(self.E_dim(r, s, n) for n in range(self.top + 1) for s in range(0, self.L + 1)))
        return totals

    def betti_sum(self):
        p = self.p
        rk = [0] + [rank(self.d[n], p) for n in range(1, self.top + 1)] + [0]
        return sum(self.dims[n] - rk[n] - rk[n + 1] for n in range(self.top + 1))

    def strict(self):
        """路径 B：∂(F^s C_{n+1}) ＝ F^s C_n ∩ im∂，比维数。"""
        p = self.p
        for n in range(self.top):
            im = rref(self.d[n + 1], p)
            for s in range(0, self.L + 1):
                lhs = rref((self.d[n + 1] @ self.fil(n + 1, s)) % p, p)
                rhs = intersect(self.fil(n, s), im, p)
                if lhs.shape[1] != rhs.shape[1]:
                    return False
        return True


def max_r(pages):
    res = 0
    for r in range(len(pages) - 1):
        if pages[r + 1] < pages[r]:
            res = r
    return res


# ---------- 载体 ----------
def simplicial(simps, perm, p, name):
    """simps: 按维数的单形（排序元组）列表。perm: 顶点置换（dict）。"""
    dims = [len(x) for x in simps]
    idx = [{s: i for i, s in enumerate(x)} for x in simps]
    d = [None]
    for n in range(1, len(simps)):
        M = np.zeros((dims[n - 1], dims[n]), dtype=np.int64)
        for j, s in enumerate(simps[n]):
            for k in range(len(s)):
                M[idx[n - 1][s[:k] + s[k + 1:]], j] = (-1) ** k % p
        d.append(M)
    G = []
    for n in range(len(simps)):
        M = np.zeros((dims[n], dims[n]), dtype=np.int64)
        for j, s in enumerate(simps[n]):
            img = tuple(perm[v] for v in s)
            t = tuple(sorted(img))
            sg = 1
            for a in range(len(img)):
                for b in range(a + 1, len(img)):
                    if img[a] > img[b]:
                        sg = -sg
            M[idx[n][t], j] = sg % p
        G.append(M)
    return Filtered(dims, d, G, p, name)


def ring(m, p):
    V = list(range(m))
    dims = [m, m]
    D = np.zeros((m, m), dtype=np.int64)
    for j in range(m):
        D[(j + 1) % m, j] = 1
        D[j, j] = (D[j, j] - 1) % p
    G0 = np.zeros((m, m), dtype=np.int64)
    for j in range(m):
        G0[(j + 1) % m, j] = 1
    return Filtered(dims, [None, D], [G0, G0.copy()], p, f"环 C{m}")


def cube(n, perm, flips, p, name):
    """立方胞腔：坐标 ∈ {0,1,'*'}。g：先翻 flips 中的坐标，再按 perm 搬坐标。"""
    cells = {k: [] for k in range(n + 1)}
    for c in product((0, 1, 2), repeat=n):  # 2 ＝ 自由
        cells[sum(x == 2 for x in c)].append(c)
    idx = {k: {c: i for i, c in enumerate(cells[k])} for k in cells}
    dims = [len(cells[k]) for k in range(n + 1)]
    d = [None]
    for k in range(1, n + 1):
        M = np.zeros((dims[k - 1], dims[k]), dtype=np.int64)
        for j, c in enumerate(cells[k]):
            free = [i for i in range(n) if c[i] == 2]
            for t, i in enumerate(free):
                for val, sg in ((1, 1), (0, -1)):
                    f = list(c)
                    f[i] = val
                    M[idx[k - 1][tuple(f)], j] = (M[idx[k - 1][tuple(f)], j] + sg * (-1) ** t) % p
        d.append(M)
    G = []
    for k in range(n + 1):
        M = np.zeros((dims[k], dims[k]), dtype=np.int64)
        for j, c in enumerate(cells[k]):
            new = [0] * n
            for i in range(n):
                x = c[i]
                if x != 2 and i in flips:
                    x = 1 - x
                new[perm[i]] = x
            free_old = [i for i in range(n) if c[i] == 2]
            seq = [perm[i] for i in free_old]
            sg = 1
            for a in range(len(seq)):
                for b in range(a + 1, len(seq)):
                    if seq[a] > seq[b]:
                        sg = -sg
            for i in free_old:
                if i in flips:
                    sg = -sg
            M[idx[k][tuple(new)], j] = sg % p
        G.append(M)
    return Filtered(dims, d, G, p, name)


def fano_simps():
    pts = list(range(1, 8))
    lines = sorted({tuple(sorted((a, b, a ^ b))) for a in pts for b in pts if a != b})
    assert len(lines) == 7
    return [[(p,) for p in pts], list(combinations(pts, 2)), lines]


def gl32():
    res = []
    for a in range(1, 8):
        for b in range(1, 8):
            if b == a:
                continue
            for c in range(1, 8):
                if c in (a, b, a ^ b):
                    continue
                m = {}
                for x in range(1, 8):
                    y = 0
                    if x & 1:
                        y ^= a
                    if x & 2:
                        y ^= b
                    if x & 4:
                        y ^= c
                    m[x] = y
                res.append(m)
    return res


def order(m):
    cur = dict(m)
    k = 1
    while any(cur[x] != x for x in cur):
        cur = {x: m[cur[x]] for x in cur}
        k += 1
    return k


def report(C, exp=None):
    pg = C.pages()
    b = C.betti_sum()
    tr = pg[:]
    while len(tr) > 2 and tr[-1] == tr[-2]:
        tr.pop()
    st = C.strict()
    deg = pg[1] == b
    say(f"  {C.name}: 页 {tr} · β和 {b} · 收敛 {pg[-1] == b} · max r {max_r(pg)} · 严格 {st} · A/B 一致 {st == deg}")
    assert pg[-1] == b, "收敛闸"
    assert st == deg, "路径 A B 不一致"
    if exp is not None:
        assert tr == exp, (tr, exp)
    return pg


def main():
    say("校准（𝔽₂ 立方 · 环）：")
    report(cube(3, [1, 0, 2], {0}, 2, "3-立方 rot90"), [27, 9, 3, 3, 1])
    report(cube(2, [1, 0], {0}, 2, "2-立方 rot90（正方形）"))
    report(cube(2, [0, 1], {0}, 2, "2-立方 mirror"))
    report(ring(8, 2))

    say("\n证伪臂：单 Fano 配 3 阶元 ⟹ 机器必须拒绝")
    G = gl32()
    assert len(G) == 168
    ord3 = next(m for m in G if order(m) == 3)
    try:
        simplicial(fano_simps(), ord3, 2, "F3")
        say("  ✗ 未拒绝")
        raise SystemExit(1)
    except ValueError as e:
        say(f"  拒绝：{e}")

    say("\n#66 单 Fano · 63 个 2-幂阶元（全量）：")
    simps = fano_simps()
    res = {}
    allstrict = True
    for m in G:
        o = order(m)
        if o in (2, 4):
            C = simplicial(simps, m, 2, f"ord{o}")
            pg = C.pages()
            st = C.strict()
            allstrict &= st
            key = (o, tuple(pg[:3]), max_r(pg), st)
            res[key] = res.get(key, 0) + 1
    for k, v in sorted(res.items()):
        say(f"  阶 {k[0]}: 页前三 {list(k[1])} · max r {k[2]} · 严格 {k[3]} · {v} 个")
    assert sum(res.values()) == 63 and all(k[2] == 0 for k in res)

    # 四块分解的等变直和（维数与 168 元不变性）
    pts = list(range(1, 8))
    edges = list(combinations(pts, 2))
    lines = simps[2]
    ei = {e: i for i, e in enumerate(edges)}
    line_of = {}
    for L in lines:
        for e in combinations(L, 2):
            assert e not in line_of
            line_of[e] = L
    li = {L: i for i, L in enumerate(lines)}
    D2 = np.zeros((21, 7), dtype=np.int64)
    for j, L in enumerate(lines):
        for e in combinations(L, 2):
            D2[ei[e], j] = 1
    D1 = np.zeros((7, 21), dtype=np.int64)
    for j, (a, b) in enumerate(edges):
        D1[a - 1, j] = 1
        D1[b - 1, j] = 1
    R = np.zeros((7, 21), dtype=np.int64)
    for e, i in ei.items():
        R[li[line_of[e]], i] = 1
    Sm = np.zeros((21, 7), dtype=np.int64)
    for j, p_ in enumerate(pts):
        for q in pts:
            if q != p_:
                Sm[ei[tuple(sorted((p_, q)))], j] = 1
    ok_r = np.array_equal((R @ D2) % 2, np.eye(7, dtype=np.int64))
    I_even = nullspace(np.ones((1, 7), dtype=np.int64), 2)
    ok_s = np.array_equal((D1 @ Sm @ I_even) % 2, I_even % 2)
    say(f"  r∂₂＝id：{ok_r} · ∂₁s＝id 于偶权 I（dim {I_even.shape[1]}）：{ok_s}")
    J = np.ones((7, 1), dtype=np.int64)
    say(f"  J∉I（点数 7 奇）：{int(J.sum()) % 2 == 1}")
    H1p = nullspace(np.vstack([D1, R]), 2)
    blocks = [(D2 % 2), (Sm @ I_even) % 2, H1p]
    tot = rank(np.hstack(blocks), 2)
    say(f"  C₁ 分解：im∂₂ {rank(blocks[0], 2)} ＋ s(I) {rank(blocks[1], 2)} ＋ H₁'＝ker∂₁∩ker r {rank(blocks[2], 2)} ＝ {tot}（预期 7+6+8=21）")
    assert tot == 21 and rank(blocks[2], 2) == 8
    assert ok_r and ok_s

    say("\n对照：环 m 偶 J∈I ⟹ 无等变补：")
    for m in (2, 4, 8, 16):
        report(ring(m, 2))

    say("\n#69 𝔽₃ 环：")
    for m in (3, 9, 27):
        pg = report(ring(m, 3))
        assert max_r(pg) <= 1, "FAIL：环 max r>1"
    say("\n#69 𝔽₃ 立方配体对角轮换（阶 3）：")
    report(cube(3, [1, 2, 0], set(), 3, "3-立方 轮换"))

    say("\n对照载体 𝔽₃ · AG(2,3)（K₉＋12 线，平移）：")
    P = list(product(range(3), repeat=2))
    pid = {q: i for i, q in enumerate(P)}
    lns = set()
    for a in P:
        for b in P:
            if a != b:
                c = tuple((-a[i] - b[i]) % 3 for i in range(2))
                lns.add(tuple(sorted((pid[a], pid[b], pid[c]))))
    lns = sorted(lns)
    assert len(lns) == 12
    sim = [[(i,) for i in range(9)], list(combinations(range(9), 2)), lns]
    for nm, tv in (("平移 (1,0)", (1, 0)),):
        perm = {pid[q]: pid[((q[0] + tv[0]) % 3, (q[1] + tv[1]) % 3)] for q in P}
        report(simplicial(sim, perm, 3, f"AG(2,3) {nm}"))
    say("  同载体 𝔽₃ 线边数 3≡0，r∂₂＝0 ⟹ Fano 的第一个奇数失效")

    with open(os.path.join(HERE, "does_equivariant_splitting_explain_page_depth_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
