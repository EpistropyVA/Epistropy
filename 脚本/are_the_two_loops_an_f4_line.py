"""
are_the_two_loops_an_f4_line.py

算什么：`which_four_copy_unions_have_no_loops.py` 读数——4-份并的 b₁ 在核线号之积为 −（号 3:1）时恒 2，
        两对对径拷贝（号 2:2、p ＝ 2）时 1。本脚本问这个 2 与系数域的关系，两层：
        (i) 系数：H₁(C_S; ℤ) 的自由秩与挠（2 是否为 𝔽₂ 假象）。
        (ii) 𝔽₄：K 的线性自同构（O_h 中保 K 面集者）里稳定 C_S 的元素，其 3 阶元在 H₁(C_S; 𝔽₂) ≅ 𝔽₂² 上
             平凡，抑或特征多项式 x²＋x＋1（无非零不动向量 ⟺ 该 𝔽₂[C₃]-模 ≅ 𝔽₄）；ℚ 上同元的迹
             （＝ 2 平凡 · ＝ −1 为 ℤ[ω] 型）。

辖域：面集同上游；顶点坐标 {±1}³ ∪ {±eᵢ}；自同构只取带号置换矩阵（O_h，48 元）中保 K 面集者——
      非线性的组合自同构不在本扫描内；号 3:1 的 32 个 4-份并 ＋ 对照 p ＝ 2 的 6 个，全量。

预注册（运行前写）：
  F1 号 3:1 的 32 个并：H₁(ℤ) ≅ ℤ²，无挠（b₁(ℚ) ＝ 2）。
     对手模型与 FAIL 格：(b) 纯挠 (ℤ/2)²（ℚ 秩 0）· (c) ℤ ⊕ ℤ/2（ℚ 秩 1）——出现任一即 FAIL，
     「2」为系数假象（全或部分）。
  F2 存活闸先于内容闸：恒等元在 H₁(𝔽₂) 上判为平凡、g³ 作用为恒等、g 保 B₁——任一不过 ⟹ 读数器错，F3 不可信。
  F3 号 3:1 且 p ＝ 0 的 8 个并：稳定子含 3 阶元；其在 H₁(𝔽₂) 上的特征多项式为 x²＋x＋1（𝔽₄ 型），
     ℚ 迹 ＝ −1。
     对手模型与 FAIL 格：3 阶元在 H₁ 上平凡（ℚ 迹 ＝ 2）⟹ FAIL，两个圈各自被固定，不成 𝔽₄。
     ⚠ 稳定子不含 3 阶元 ⟹ 本格无对象，报「未判」，不报 PASS。
探索（非预注册，照报）：p ＝ 1 的 24 个号 3:1 并、p ＝ 2 的 6 个对照，同读稳定子阶、3 阶元有无与作用型。
"""
import io
import itertools
import contextlib
import runpy
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "are_the_two_loops_an_f4_line_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def rank(vs):
    piv = {}
    for v in vs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    return len(piv)


def signed_perms():
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            yield perm, sg


def act(g, p):
    perm, sg = g
    return tuple(sg[i] * p[perm[i]] for i in range(3))


def compose(g, h):
    """(g∘h)(p) ＝ g(h(p))，以作用于三个基向量取回。"""
    basis = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    img = [act(g, act(h, e)) for e in basis]
    # 由像重建 (perm, sg)：第 i 坐标 ＝ sg[i]·p[perm[i]]
    perm, sg = [None] * 3, [None] * 3
    for j, e in enumerate(img):
        for i in range(3):
            if e[i] != 0:
                perm[i], sg[i] = j, e[i]
    return tuple(perm), tuple(sg)


def order(g):
    e = ((0, 1, 2), (1, 1, 1))
    x, n = g, 1
    while x != e:
        x, n = compose(g, x), n + 1
    return n


class Cplx:
    """2-复形（面闭包），带定向（顶点按元组字典序）。"""

    def __init__(self, faces):
        self.F = sorted({tuple(sorted(f)) for f in faces})
        self.E = sorted({e for f in self.F for e in itertools.combinations(f, 2)})
        self.V = sorted({v for f in self.F for v in f})
        self.fi = {f: i for i, f in enumerate(self.F)}
        self.ei = {e: i for i, e in enumerate(self.E)}
        self.vi = {v: i for i, v in enumerate(self.V)}

    def d2_f2(self, f):
        return sum(1 << self.ei[e] for e in itertools.combinations(f, 2))

    def d1_f2(self, e):
        return (1 << self.vi[e[0]]) | (1 << self.vi[e[1]])


def img_simplex(g, s):
    """g 作用于有序单形 s，返回（排序后的像, 定向号）。"""
    im = [act(g, p) for p in s]
    srt = sorted(im)
    perm = [srt.index(x) for x in im]
    inv = sum(1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j])
    return tuple(srt), (-1) ** inv


def h1_f2_action(C, g):
    """返回 (dim H₁, g 在 H₁(𝔽₂) 上的 2×2…矩阵按列位掩码, 保 B₁?)。"""
    d1 = [C.d1_f2(e) for e in C.E]
    B1 = [C.d2_f2(f) for f in C.F]
    # Z₁ 基
    Z1, piv = [], {}
    for i, v0 in enumerate(d1):
        v, tag = v0, 1 << i
        while v:
            h = v.bit_length() - 1
            if h in piv:
                pv, pt = piv[h]
                v ^= pv
                tag ^= pt
            else:
                piv[h] = (v, tag)
                break
        if not v:
            Z1.append(tag)
    # H₁ 代表：Z₁ 中模 B₁ 独立者
    pb = {}
    for v in B1:
        while v:
            h = v.bit_length() - 1
            if h in pb:
                v ^= pb[h]
            else:
                pb[h] = v
                break
    reps = []
    pr = dict(pb)
    for z in Z1:
        v = z
        while v:
            h = v.bit_length() - 1
            if h in pr:
                v ^= pr[h]
            else:
                pr[h] = v
                reps.append(z)
                break
    n = len(reps)

    def gmap(ch):
        out = 0
        for i in range(len(C.E)):
            if (ch >> i) & 1:
                e2, _ = img_simplex(g, C.E[i])
                out ^= 1 << C.ei[e2]
        return out

    # g 保 B₁：每个面的边界之像仍在 B₁
    rB = rank(B1)
    keepsB = all(rank(B1 + [gmap(b)]) == rB for b in B1)

    # 坐标：把 g(rep) 表成 reps 的组合（模 B₁）
    def coords(ch):
        piv2 = {}
        for v in B1:
            while v:
                h = v.bit_length() - 1
                if h in piv2:
                    v ^= piv2[h][0]
                else:
                    piv2[h] = (v, 0)
                    break
        for k, r in enumerate(reps):
            v, tag = r, 1 << k
            while v:
                h = v.bit_length() - 1
                if h in piv2:
                    pv, pt = piv2[h]
                    v ^= pv
                    tag ^= pt
                else:
                    piv2[h] = (v, tag)
                    break
        v, tag = ch, 0
        while v:
            h = v.bit_length() - 1
            assert h in piv2, "g(代表) 不在 Z₁ 张成内"
            pv, pt = piv2[h]
            v ^= pv
            tag ^= pt
        return tag

    M = [coords(gmap(r)) for r in reps]
    return n, M, keepsB


def mat_trivial(M):
    return all(M[k] == 1 << k for k in range(len(M)))


def charpoly_2x2(M):
    """𝔽₂ 上 2×2：列 k 的位 j ＝ a_jk。返回 (tr, det)。"""
    a = [[(M[k] >> j) & 1 for k in range(2)] for j in range(2)]
    return (a[0][0] + a[1][1]) % 2, (a[0][0] * a[1][1] + a[0][1] * a[1][0]) % 2


def h1_Q_trace_and_Z(C, g):
    from sympy import Matrix, ZZ, zeros
    from sympy.matrices.normalforms import smith_normal_form
    nE, nF, nV = len(C.E), len(C.F), len(C.V)
    D1 = zeros(nV, nE)
    for j, (u, v) in enumerate(C.E):
        D1[C.vi[u], j] -= 1
        D1[C.vi[v], j] += 1
    # ∂[a,b,c] ＝ [b,c] − [a,c] ＋ [a,b]
    D2 = zeros(nE, nF)
    for j, (a, b, c) in enumerate(C.F):
        D2[C.ei[(b, c)], j] += 1
        D2[C.ei[(a, c)], j] -= 1
        D2[C.ei[(a, b)], j] += 1
    assert (D1 * D2).is_zero_matrix
    r1, r2 = D1.rank(), D2.rank()
    bQ = nE - r1 - r2
    S = smith_normal_form(D2, domain=ZZ)
    tors = [abs(S[i, i]) for i in range(min(S.shape)) if abs(S[i, i]) > 1]
    tr = None
    if g is not None:
        P = zeros(nE, nE)
        for j, e in enumerate(C.E):
            e2, s = img_simplex(g, e)
            P[C.ei[e2], j] = s
        Z = Matrix.hstack(*D1.nullspace())
        Bc = D2.columnspace()

        def trace_on(X):
            if X is None or X.shape[1] == 0:
                return 0
            return ((X.T * X).inv() * X.T * P * X).trace()
        Bm = Matrix.hstack(*Bc) if Bc else None
        tr = trace_on(Z) - trace_on(Bm)
    return bQ, tors, tr


def main():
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
    autK = [g for g in signed_perms()
            if {tuple(sorted(act(g, p) for p in f)) for f in FK} == FK]
    log(f"K 的线性自同构（O_h 中保面集）：{len(autK)} 元 · 阶分布 {dict(Counter(order(g) for g in autK))}")

    def ctype(S):
        ax = Counter(sg[b][0] for b in S)
        p = sum(1 for v in ax.values() if v == 2)
        return p, tuple(sorted(Counter(sg[b][1] for b in S).values(), reverse=True))

    targets = [S for S in itertools.combinations(range(8), 4)
               if ctype(S)[1] == (3, 1) or ctype(S) == (2, (2, 2))]
    e_id = ((0, 1, 2), (1, 1, 1))
    f1 = True
    live = True
    f3_rows, rows = [], []
    for S in targets:
        FS = {tuple(sorted(f)) for b in S for f in FACES_OF[b]}
        C = Cplx(FS)
        stab = [g for g in autK if {tuple(sorted(act(g, p) for p in f)) for f in FS} == FS]
        g3 = [g for g in stab if order(g) == 3]
        n, Mid, kb = h1_f2_action(C, e_id)
        live &= mat_trivial(Mid) and kb
        kinds, trs = [], []
        for g in g3:
            n, M, kb = h1_f2_action(C, g)
            M3 = M
            # g³ 在 H₁ 上为恒等：直接以 g∘g∘g 的作用核
            n3, Mg3, kb3 = h1_f2_action(C, compose(g, compose(g, g)))
            live &= kb and kb3 and mat_trivial(Mg3)
            if mat_trivial(M):
                kinds.append("平凡")
            elif n == 2 and charpoly_2x2(M) == (1, 1):
                kinds.append("x²+x+1")
            else:
                kinds.append(f"其他(n={n})")
        g_for_tr = g3[0] if g3 else None
        bQ, tors, tr = h1_Q_trace_and_Z(C, g_for_tr)
        if ctype(S)[1] == (3, 1):
            f1 &= bQ == 2 and not tors
        row = (ctype(S), n, bQ, tuple(tors), len(stab), len(g3), tuple(sorted(set(kinds))), tr)
        rows.append(row)
        if ctype(S) == (0, (3, 1)):
            f3_rows.append(row)
    log(f"F2 存活闸（恒等元判平凡 · g³ 作用为恒等 · g 保 B₁）—— {'PASS' if live else 'FAIL（读数器错）'}")
    for k, c in sorted(Counter(rows).items(), key=lambda kv: kv[0][0]):
        log(f"  ×{c:2d} 型 {k[0]} · b₁(𝔽₂) {k[1]} · b₁(ℚ) {k[2]} · 挠 {list(k[3]) or '无'}"
            f" · |Stab| {k[4]} · 3 阶元 {k[5]} · 作用 {list(k[6]) or '—'} · ℚ 迹 {k[7]}")
    log(f"F1 号 3:1 的 32 个并 H₁(ℤ) ≅ ℤ² 无挠 —— {'PASS' if f1 else 'FAIL'}")
    if not f3_rows or any(r[5] == 0 for r in f3_rows):
        f3 = None
        log("F3 未判：p ＝ 0 号 3:1 的并有稳定子不含 3 阶元")
    else:
        f3 = all(set(r[6]) == {"x²+x+1"} and r[7] == -1 for r in f3_rows)
        log(f"F3 p ＝ 0 号 3:1 的 8 个并：3 阶元在 H₁(𝔽₂) 上皆 x²+x+1、ℚ 迹皆 −1 —— {'PASS' if f3 else 'FAIL'}")
    ok = live and f1 and f3
    log(f"总判 : {'PASS' if ok else ('未判' if f3 is None and live and f1 else 'FAIL')}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
