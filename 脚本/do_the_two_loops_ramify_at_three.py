"""
do_the_two_loops_ramify_at_three.py

算什么：`are_the_two_loops_an_f4_line.py` 判 p ＝ 0、号 3:1 的 8 个 4-份并 H₁(ℤ) ≅ ℤ[ω]（经「迹 −1 ＋ 秩 2 ＋
        无挠 ⟹ 唯此格」的分类定理）。本脚本不经分类定理，直接在 𝔽_p（p ＝ 2, 3, 5, 7）上由带定向链复形
        重算 H₁ 与稳定 C₃ 的作用，作为该判定的第二条臂。

        x²＋x＋1 在 𝔽_p 上的三种命运（ℚ(ω) 中素数分解，文献值；此处不作读数，只作预言来源）：
          p ≡ 2 (mod 3) 惰性 —— 不可约，H₁ 为一个 𝔽_{p²}，C₃ 无本征值；
          p ＝ 3 分歧 —— x²＋x＋1 ＝ (x−1)²，令 g ＝ 1＋∂：∂² ＝ 0 而 ∂ ≠ 0，不动线 1 维，N ＝ 1＋g＋g² ＝ ∂² ＝ 0；
          p ≡ 1 (mod 3) 分裂 —— 两个不同本征值（𝔽₇ 中为 2、4）。

辖域：面集同上游；O_h 中保 K 面集者（24 元）里稳定该并的 3 阶元，每个并取全部 3 阶元；
      8 个并 × 4 个素数，全量；𝔽_p 精确（galois）。

预注册（运行前写）：
  R0 存活闸：恒等元的不动维 ＝ dim H₁；g³ 在 H₁ 上为恒等；g 保 B₁。任一不过 ⟹ 读数器错。
  R1 p ＝ 3：dim H₁ ＝ 2 · g ≠ 1 · (g−1)² ＝ 0 · 不动维 1 · N ＝ 0。
     FAIL 格：dim H₁ ≠ 2（ℤ 臂漏读 3-挠）· (g−1)² ≠ 0 或不动维 ∉ {1}（则 H₁(ℤ) 不是 ℤ[ω]）。
  R2 p ＝ 7：dim 2 · 两个不同本征值且集合 ＝ {2, 4} · 不动维 0。FAIL 格：任一不符。
  R3 p ＝ 2, 5：dim 2 · 在 𝔽_p 中无本征值 · 不动维 0。FAIL 格：出现本征值。
"""
import io
import itertools
import contextlib
import runpy
from collections import Counter

import numpy as np
import galois

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "do_the_two_loops_ramify_at_three_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def main():
    f4 = runpy.run_path(BASE + "are_the_two_loops_an_f4_line.py")
    act, signed_perms, order, compose = f4["act"], f4["signed_perms"], f4["order"], f4["compose"]
    img_simplex = f4["img_simplex"]
    g0 = runpy.run_path(BASE + "is_the_class_intersection_a_sphere_with_eight_holes.py")
    src = io.open(g0["SRC"], encoding="utf-8").read()
    h = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src[:src.index("for k in range(2, 9):")], g0["SRC"], "exec"), h)
    FACES_OF, lab = h["FACES_OF"], h["ns"]["lab"]
    AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    Z0 = next(x for x in range(8) if lab[x] == (0, 0, 0))
    sg = {}
    for b in range(8):
        d = h["ns"]["loc_B"](b, Z0)[1:]
        for i, t in enumerate(AX):
            if d == t:
                sg[b] = (i, 1)
            if tuple(-x for x in d) == t:
                sg[b] = (i, -1)
    FK = {tuple(sorted(f)) for b in range(8) for f in FACES_OF[b]}
    autK = [g for g in signed_perms() if {tuple(sorted(act(g, p) for p in f)) for f in FK} == FK]
    e_id = ((0, 1, 2), (1, 1, 1))

    def ctype(S):
        ax = Counter(sg[b][0] for b in S)
        return (sum(1 for v in ax.values() if v == 2),
                tuple(sorted(Counter(sg[b][1] for b in S).values(), reverse=True)))

    sets = [S for S in itertools.combinations(range(8), 4) if ctype(S) == (0, (3, 1))]
    assert len(sets) == 8

    def h1_action(FS, g, p):
        """返回 (dim H₁, g 在 H₁ 上的矩阵 A，按 H₁ 代表基，GF(p))。"""
        GF = galois.GF(p)
        F = sorted(FS)
        E = sorted({e for f in F for e in itertools.combinations(f, 2)})
        V = sorted({v for f in F for v in f})
        ei = {e: i for i, e in enumerate(E)}
        vi = {v: i for i, v in enumerate(V)}
        D1 = np.zeros((len(V), len(E)), dtype=int)
        for j, (u, v) in enumerate(E):
            D1[vi[u], j] -= 1
            D1[vi[v], j] += 1
        D2 = np.zeros((len(E), len(F)), dtype=int)
        for j, (a, b, c) in enumerate(F):
            D2[ei[(b, c)], j] += 1
            D2[ei[(a, c)], j] -= 1
            D2[ei[(a, b)], j] += 1
        assert not (D1 @ D2).any()
        P = np.zeros((len(E), len(E)), dtype=int)
        for j, e in enumerate(E):
            e2, s = img_simplex(g, e)
            P[ei[e2], j] = s
        D1g, D2g, Pg = GF(D1 % p), GF(D2 % p), GF(P % p)
        Z = D1g.null_space().T                         # 列 ＝ Z₁ 基
        Bcols = D2g.column_space().T if np.any(D2g) else GF.Zeros((len(E), 0))
        rB = np.linalg.matrix_rank(Bcols) if Bcols.shape[1] else 0
        # 代表：Z 的列中模 B 独立者
        reps = []
        cur = Bcols
        for k in range(Z.shape[1]):
            cand = np.hstack([cur, Z[:, k:k + 1]]) if cur.shape[1] else Z[:, k:k + 1]
            if np.linalg.matrix_rank(cand) > (np.linalg.matrix_rank(cur) if cur.shape[1] else 0):
                reps.append(Z[:, k:k + 1])
                cur = cand
        n = len(reps)
        if n == 0:
            return 0, GF.Zeros((0, 0)), True
        R = np.hstack(reps)
        basis = np.hstack([Bcols, R]) if Bcols.shape[1] else R    # 满列秩
        keepsB = (np.linalg.matrix_rank(np.hstack([Bcols, Pg @ Bcols])) == rB) if Bcols.shape[1] else True
        # 解 basis · c ＝ P · r，取 r 部分系数
        A = GF.Zeros((n, n))
        M = basis
        for k in range(n):
            rhs = Pg @ R[:, k:k + 1]
            aug = np.hstack([M, rhs])
            rr = aug.row_reduce()
            # 读出解：主元列
            sol = GF.Zeros(M.shape[1])
            piv_row = 0
            for col in range(M.shape[1]):
                if piv_row < rr.shape[0] and rr[piv_row, col] == 1 and not np.any(rr[piv_row, :col]):
                    sol[col] = rr[piv_row, -1]
                    piv_row += 1
            # 验解
            assert np.array_equal(M @ sol.reshape(-1, 1), rhs), "g(代表) 不在 B₁＋代表 张成内"
            A[:, k] = sol[M.shape[1] - n:]
        return n, A, keepsB

    def fixed_dim(A):
        n = A.shape[0]
        I = type(A).Identity(n)
        return n - np.linalg.matrix_rank(A - I)

    def eigvals(A, p):
        GF = type(A)
        return sorted(int(l) for l in range(p) if np.linalg.matrix_rank(A - GF(l) * GF.Identity(A.shape[0])) < A.shape[0])

    live = True
    res = {p: [] for p in (2, 3, 5, 7)}
    for S in sets:
        FS = {tuple(sorted(f)) for b in S for f in FACES_OF[b]}
        stab = [g for g in autK if {tuple(sorted(act(g, q) for q in f)) for f in FS} == FS]
        g3 = [g for g in stab if order(g) == 3]
        assert g3, "稳定子无 3 阶元"
        for p in (2, 3, 5, 7):
            n0, Aid, kb0 = h1_action(FS, e_id, p)
            live &= kb0 and fixed_dim(Aid) == n0
            for g in g3:
                n, A, kb = h1_action(FS, g, p)
                GF = type(A)
                I = GF.Identity(n)
                live &= kb and np.array_equal(A @ A @ A, I)
                D = A - I
                Nm = I + A + A @ A
                res[p].append((n, not np.array_equal(A, I), not np.any(D @ D), fixed_dim(A),
                               not np.any(Nm), tuple(eigvals(A, p))))
    log(f"R0 存活闸（恒等元不动维 ＝ dim · g³ ＝ 1 · 保 B₁）—— {'PASS' if live else 'FAIL（读数器错）'}")
    for p in (2, 3, 5, 7):
        c = Counter(res[p])
        for k, m in c.items():
            log(f"  𝔽{p}: ×{m:2d} · dim H₁ {k[0]} · g≠1 {k[1]} · (g−1)²＝0 {k[2]} · 不动维 {k[3]}"
                f" · N＝0 {k[4]} · 𝔽{p} 中本征值 {list(k[5]) or '无'}")
    r1 = all(r == (2, True, True, 1, True, (1,)) for r in res[3])
    r2 = all(r[0] == 2 and r[3] == 0 and set(r[5]) == {2, 4} for r in res[7])
    r3 = all(r[0] == 2 and r[3] == 0 and not r[5] for p in (2, 5) for r in res[p])
    log(f"R1 𝔽₃ 分歧：单个 Jordan 块（∂ ≠ 0，∂² ＝ 0），不动线 1 维，N ＝ ∂² ＝ 0 —— {'PASS' if r1 else 'FAIL'}")
    log(f"R2 𝔽₇ 分裂：本征值 {{2, 4}}，不动 0 —— {'PASS' if r2 else 'FAIL'}")
    log(f"R3 𝔽₂·𝔽₅ 惰性：无本征值，不动 0 —— {'PASS' if r3 else 'FAIL'}")
    log(f"总判 : {'PASS' if live and r1 and r2 and r3 else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
