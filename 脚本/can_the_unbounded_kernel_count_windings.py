"""
can_the_unbounded_kernel_count_windings.py

算什么：`W³ ⟦锚:跨类七即八面体骨架⟧` 的交界 I（八面体 1-骨架，无面）在 ℤ 上能否存整数绕数，以及两侧是否全量确认。
        I 无 2-胞 ⟹ H₁(I; ℤ) 自由，计数不被任何边界截断；若 H₁(C±; ℤ) 有挠 ℤ/p，则该侧只确认 p 的倍数圈。
        面按顶点排序定向，∂[a,b,c] ＝ [b,c] − [a,c] ＋ [a,b]，∂[a,b] ＝ b − a；整数同调由 Smith 标准形读。
辖域：K（88 面）、C₊、C₋（ε 劈分）、I；ℤ；全量。
预注册（运行前写）：
  Z1（存活）H₁(I; ℤ) ＝ ℤ⁷。
  Z2 H₁(C₊; ℤ) ＝ H₁(C₋; ℤ) ＝ 0（无挠）。FAIL 格：出现挠（某侧只确认 p 的倍数圈）。
  Z3 H₁(K; ℤ) ＝ 0。FAIL 格：有挠。
  Z4（同源复核，Z2 过则由 MV 正合推出）Z₂(K; ℤ) ／ (Z₂(C₊; ℤ) ⊕ Z₂(C₋; ℤ)) ≅ ℤ⁷。FAIL 格：秩 ≠ 7 或有挠。
"""
import itertools
import runpy
from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "can_the_unbounded_kernel_count_windings_results.txt"


def snf_diag(M):
    if M.rows == 0 or M.cols == 0:
        return []
    S = smith_normal_form(M, domain=ZZ)
    return [abs(S[i, i]) for i in range(min(S.shape)) if S[i, i] != 0]


def bd2(F, E):
    ei = {e: i for i, e in enumerate(E)}
    M = Matrix.zeros(len(E), len(F))
    for j, (a, b, c) in enumerate(F):
        M[ei[(b, c)], j] += 1
        M[ei[(a, c)], j] -= 1
        M[ei[(a, b)], j] += 1
    return M


def bd1(E, V):
    vi = {v: i for i, v in enumerate(V)}
    M = Matrix.zeros(len(V), len(E))
    for j, (a, b) in enumerate(E):
        M[vi[b], j] += 1
        M[vi[a], j] -= 1
    return M


def h1(F, E, V):
    d1, d2 = bd1(E, V), bd2(F, E) if F else Matrix.zeros(len(E), 0)
    r1 = len(snf_diag(d1))
    dd = snf_diag(d2)
    free = len(E) - r1 - len(dd)
    tors = [d for d in dd if d > 1]
    return free, tors


def cx(faces):
    F = sorted({tuple(sorted(f)) for f in faces})
    E = sorted({e for f in F for e in itertools.combinations(f, 2)})
    V = sorted({p for f in F for p in f})
    return F, E, V


def main():
    log = []
    g = runpy.run_path(BASE + "does_each_cross_pair_glue_along_one_relation.py")
    h = runpy.run_path(BASE + "is_the_class_intersection_a_sphere_with_eight_holes.py")
    import io, contextlib
    s = io.open(h["SRC"], encoding="utf-8").read()
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(s[:s.index("for k in range(2, 9):")], h["SRC"], "exec"), ns)
    FACES_OF, lab = ns["FACES_OF"], ns["ns"]["lab"]
    AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    Z0 = next(x for x in range(8) if lab[x] == (0, 0, 0))
    sg = {}
    for b in range(8):
        d = ns["ns"]["loc_B"](b, Z0)[1:]
        for t in AX:
            if d == t:
                sg[b] = 1
            if tuple(-x for x in d) == t:
                sg[b] = -1
    K = cx(set().union(*(FACES_OF[b] for b in range(8))))
    Cp = cx(set().union(*(FACES_OF[b] for b in range(8) if sg[b] > 0)))
    Cm = cx(set().union(*(FACES_OF[b] for b in range(8) if sg[b] < 0)))
    IE = sorted(set(Cp[1]) & set(Cm[1]))
    IV = sorted(set(Cp[2]) & set(Cm[2]))
    hI = h1([], IE, IV)
    z1 = hI == (7, [])
    log.append(f"Z1 H₁(I; ℤ) ＝ ℤ^{hI[0]} ⊕ 挠 {hI[1]} —— {'PASS' if z1 else 'FAIL'}")
    hp, hm, hk = h1(*Cp), h1(*Cm), h1(*K)
    z2 = hp == (0, []) and hm == (0, [])
    log.append(f"Z2 H₁(C₊; ℤ) 自由 {hp[0]} 挠 {hp[1]} · H₁(C₋; ℤ) 自由 {hm[0]} 挠 {hm[1]} —— {'PASS' if z2 else 'FAIL'}")
    z3 = hk == (0, [])
    log.append(f"Z3 H₁(K; ℤ) 自由 {hk[0]} 挠 {hk[1]} —— {'PASS' if z3 else 'FAIL'}")
    # Z4：Z₂(K) 中 Z₂(C₊) ⊕ Z₂(C₋) 的商（C₊、C₋ 无公共面 ⟹ 面坐标直和）
    FK, EK, _ = K
    fi = {f: i for i, f in enumerate(FK)}
    D = bd2(FK, EK)
    ZK = D.nullspace()
    import sympy
    def int_basis(vs):
        if not vs:
            return Matrix.zeros(len(FK), 0)
        M = Matrix.hstack(*vs)
        M = M * sympy.ilcm(*[x.q for x in M if x != 0] + [1])
        return M
    # 整数核基：Smith 法取 D 的整核（经 nullspace 有理基后求饱和格）
    def kernel_lattice(Dm):
        n = Dm.cols
        A = Dm.T
        # 用 Hermite：对 [Dᵀ | I] 行约化求整核
        from sympy.matrices.normalforms import hermite_normal_form
        aug = Matrix.hstack(Dm.T, Matrix.eye(n))
        # 简单整数高斯消元求行空间中左 m 列为零的行
        rows = [list(aug.row(i)) for i in range(n)]
        m = Dm.rows
        piv_row = 0
        for c in range(m):
            while True:
                nz = [r for r in range(piv_row, n) if rows[r][c] != 0]
                if not nz:
                    break
                r0 = min(nz, key=lambda r: abs(rows[r][c]))
                rows[piv_row], rows[r0] = rows[r0], rows[piv_row]
                done = True
                for r in range(piv_row + 1, n):
                    if rows[r][c]:
                        q = rows[r][c] // rows[piv_row][c]
                        rows[r] = [x - q * y for x, y in zip(rows[r], rows[piv_row])]
                        if rows[r][c]:
                            done = False
                if done:
                    piv_row += 1
                    break
        ker = [r[m:] for r in rows if all(x == 0 for x in r[:m])]
        return ker
    def sub_cycles(faces):
        idx = [fi[f] for f in faces]
        Dm = bd2(list(faces), EK)
        ker = kernel_lattice(Dm)
        out = []
        for v in ker:
            w = [0] * len(FK)
            for j, x in zip(idx, v):
                w[j] = x
            out.append(w)
        return out
    ZKl = kernel_lattice(D)
    Bp, Bm = sub_cycles(Cp[0]), sub_cycles(Cm[0])
    # 商 ZK / (Bp ⊕ Bm)：把 Bp∪Bm 在 ZK 基下的坐标求 Smith
    ZKm = Matrix(ZKl).T  # 列 ＝ ZK 基
    B = Matrix(Bp + Bm).T
    # 解 ZKm · X ＝ B（整数）：ZK 基饱和，坐标为整数
    X = ZKm.pinv() * B if False else None
    sol = ZKm.gauss_jordan_solve(B)[0]
    assert all(x.is_integer for x in sol), "坐标非整数 ⟹ 核基未饱和"
    dd = snf_diag(Matrix(sol))
    rank_q = len(ZKl) - len(dd)
    tors = [d for d in dd if d > 1]
    z4 = len(ZKl) == 29 and rank_q == 7 and not tors
    log.append(f"Z4 rank Z₂(K;ℤ) {len(ZKl)} · 商秩 {rank_q} · 商挠 {tors} —— {'PASS' if z4 else 'FAIL'}")
    log.append(f"总判 : {'PASS' if z1 and z2 and z3 and z4 else 'FAIL'}")
    print("\n".join(log))
    open(OUT, "w", encoding="utf-8").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
