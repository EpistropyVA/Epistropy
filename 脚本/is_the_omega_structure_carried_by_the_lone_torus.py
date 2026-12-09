"""
is_the_omega_structure_carried_by_the_lone_torus.py

算什么：`are_the_two_loops_an_f4_line.py` 读数——号 3:1 的 4-份并 U，ν ＝ 0 的 8 个由稳定 U 的线性 C₃
        得 H₁ ≅ ℤ[ω]；ν ＝ 1 的 24 个 O_h 内稳定子平凡，「ℤ[ω] 读法不及」。上游另有 H₁(T) ≅ H₁(U) 经包含
        （T ＝ 落单拷贝，7 顶点环面）。本脚本问：ℤ[ω] 结构是 T 自带的、还是 U 的对称给的。
        (A) 每份拷贝 T 的组合自同构群（顶点置换保面集）及其在 H₁(T; ℚ) 上的像。
        (B) ν ＝ 0：稳定 U 的线性 3 阶元限制到 T，经 T ≅ 标准 7 顶点环面（面 {i,i+1,i+3}、{i,i+2,i+3}）
            读成 ℤ/7 上的置换，是否为 x ↦ ax＋b 且 a ∈ {2, 4}（即 Frobenius 的平移共轭）。
        (C) 32 个号 3:1 并 U 的组合自同构群（非线性，全量）及其中在 H₁(U; ℚ) 上非平凡的 3 阶元。

辖域：面集同上游（`is_the_class_intersection_a_sphere_with_eight_holes.py` 的 FACES_OF）；组合自同构 ＝
      关联图（顶点—面二部图）自同构，经 networkx 全量枚举；H₁ 作用在 ℚ 上精确（sympy 有理）。

预注册（运行前写）：
  L  存活闸：恒等元在 H₁ 上为 I；标准 7 顶点环面上 x ↦ 2x 的 ℚ 迹 ＝ −1（上游 Frobenius 特征多项式
     x²＋x＋1 的已知格）；x ↦ x＋1 在 H₁ 上为 I。任一不过 ⟹ 读数器错，下面不可信。
  A  8 份拷贝 |Aut(T)| ＝ 42，在 H₁(T) 上的像阶 6，核阶 7（＝ 平移）。
     FAIL 格：像阶 ≠ 6（如 3：−1 平凡；如 2：Frobenius 平凡）——则 ℤ[ω] 不由 T 典范给出。
  B  ν ＝ 0 的 8 个并、每个 2 个 3 阶元（共 16）：限制到 T 为 T 的自同构，且在标准标号下 a ∈ {2, 4}。
     FAIL 格：限制不保 T 的面集，或 a ∉ {2, 4}。
  C  ν ＝ 1 的 24 个并：组合 Aut(U) 中无在 H₁(U) 上非平凡的 3 阶元（与线性扫描同判）。
     FAIL 格：存在 ⟹ ν ＝ 1 的 ℤ[ω] 由非线性对称实现。
探索（非预注册，照报）：ν ＝ 0 的组合 Aut(U) 阶 vs 线性稳定子 3；Aut(U) 是否都保 T。
"""
import io
import itertools
import contextlib
import runpy
from collections import Counter

import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher
from sympy import Matrix, zeros, eye

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "is_the_omega_structure_carried_by_the_lone_torus_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


class H1Q:
    """2-复形的 H₁(ℚ)：取两个代表闭链，L 为模 B 的坐标读出（只在 Z₁ 上有意义）。"""

    def __init__(self, faces):
        self.F = sorted({tuple(sorted(f)) for f in faces})
        self.E = sorted({e for f in self.F for e in itertools.combinations(f, 2)})
        self.V = sorted({v for f in self.F for v in f})
        self.ei = {e: i for i, e in enumerate(self.E)}
        vi = {v: i for i, v in enumerate(self.V)}
        nE = len(self.E)
        D1 = zeros(len(self.V), nE)
        for j, (u, v) in enumerate(self.E):
            D1[vi[u], j] -= 1
            D1[vi[v], j] += 1
        D2 = zeros(nE, len(self.F))
        for j, (a, b, c) in enumerate(self.F):
            D2[self.ei[(b, c)], j] += 1
            D2[self.ei[(a, c)], j] -= 1
            D2[self.ei[(a, b)], j] += 1
        assert (D1 * D2).is_zero_matrix
        Bb = D2.columnspace()
        reps, cur = [], Matrix.hstack(*Bb) if Bb else zeros(nE, 0)
        for z in D1.nullspace():
            t = Matrix.hstack(cur, z)
            if t.rank() > cur.rank():
                reps.append(z)
                cur = t
        self.n = len(reps)
        self.R = Matrix.hstack(*reps) if reps else zeros(nE, 0)
        Q = Matrix.hstack(self.R, *Bb) if Bb else self.R
        self.L = ((Q.T * Q).inv() * Q.T)[: self.n, :]

    def act(self, sigma):
        """sigma: 顶点 → 顶点（dict）。返回 n×n 有理矩阵。"""
        nE = len(self.E)
        P = zeros(nE, nE)
        for j, e in enumerate(self.E):
            im = [sigma[x] for x in e]
            srt = tuple(sorted(im))
            P[self.ei[srt], j] = 1 if im == list(srt) else -1
        return self.L * P * self.R


def autos(faces):
    """关联图自同构 ⟹ 顶点置换（dict）列表。"""
    G = nx.Graph()
    for f in faces:
        fn = ("f",) + tuple(sorted(f))
        G.add_node(fn, t="f")
        for v in f:
            G.add_node(("v", v), t="v")
            G.add_edge(fn, ("v", v))
    gm = GraphMatcher(G, G, node_match=lambda a, b: a["t"] == b["t"])
    out = []
    for m in gm.isomorphisms_iter():
        out.append({k[1]: m[k][1] for k in m if k[0] == "v"})
    return out


def mat_order(M, cap=12):
    X, I = M, eye(M.shape[0])
    for k in range(1, cap + 1):
        if X == I:
            return k
        X = X * M
    return None


STD = [tuple(sorted(((i) % 7, (i + 1) % 7, (i + 3) % 7))) for i in range(7)] + \
      [tuple(sorted(((i) % 7, (i + 2) % 7, (i + 3) % 7))) for i in range(7)]


def affine_form(perm):
    """perm: ℤ/7 → ℤ/7。若为 x ↦ ax＋b 返回 (a, b)，否则 None。"""
    b = perm[0]
    a = (perm[1] - b) % 7
    return (a, b) if all(perm[x] == (a * x + b) % 7 for x in range(7)) else None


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
    assert len(sg) == 8

    # ── L 存活闸 ──
    Hs = H1Q(STD)
    idm = {x: x for x in range(7)}
    fro = {x: (2 * x) % 7 for x in range(7)}
    tra = {x: (x + 1) % 7 for x in range(7)}
    L_ok = (Hs.n == 2 and Hs.act(idm) == eye(2) and Hs.act(fro).trace() == -1
            and Hs.act(tra) == eye(2))
    log(f"L 存活闸（标准环面 b₁＝2 · id→I · ×2 迹 −1 · ＋1→I）—— {'PASS' if L_ok else 'FAIL（读数器错）'}")

    # ── A：每份拷贝 T ──
    A_ok = True
    iso_to_std = {}
    for b in range(8):
        FT = [tuple(sorted(f)) for f in FACES_OF[b]]
        HT = H1Q(FT)
        au = autos(FT)
        imgs = Counter()
        kern = 0
        for s in au:
            M = HT.act(s)
            imgs[tuple(M)] += 1
            kern += M == eye(2)
        # T ≅ STD
        def inc(fs):
            G = nx.Graph()
            for f in fs:
                for v in f:
                    G.add_node(("v", v), t="v")
                    G.add_node(("f",) + tuple(f), t="f")
                    G.add_edge(("f",) + tuple(f), ("v", v))
            return G
        gm = GraphMatcher(inc(FT), inc(STD), node_match=lambda x, y: x["t"] == y["t"])
        m = next(gm.isomorphisms_iter(), None)
        iso_to_std[b] = None if m is None else {k[1]: m[k][1] for k in m if k[0] == "v"}
        ok = len(au) == 42 and len(imgs) == 6 and kern == 7 and iso_to_std[b] is not None
        A_ok &= ok
        log(f"  拷贝 {b}（轴 {sg[b][0]} 号 {'+' if sg[b][1] > 0 else '−'}）：|Aut(T)| {len(au)} · "
            f"H₁ 像阶 {len(imgs)} · 核阶 {kern} · ≅ 标准环面 {iso_to_std[b] is not None}")
    log(f"A 8 份拷贝 |Aut|＝42、H₁ 像阶 6、核阶 7 —— {'PASS' if A_ok else 'FAIL'}")

    # ── B / C：32 个号 3:1 并 ──
    def nu_and_lone(S):
        ax = Counter(sg[x][0] for x in S)
        nu = sum(1 for v in ax.values() if v == 2)
        signs = Counter(sg[x][1] for x in S)
        if sorted(signs.values()) != [1, 3]:
            return None
        minority = min(signs, key=signs.get)
        lone = next(x for x in S if sg[x][1] == minority)
        return nu, lone

    def linact(g, p):
        perm, s = g
        return tuple(s[i] * p[perm[i]] for i in range(3))

    lin = [(perm, s) for perm in itertools.permutations(range(3))
           for s in itertools.product((1, -1), repeat=3)]

    B_ok, B_cnt, C_ok = True, 0, True
    expl = Counter()
    for S in itertools.combinations(range(8), 4):
        r = nu_and_lone(S)
        if r is None:
            continue
        nu, lone = r
        FS = {tuple(sorted(f)) for x in S for f in FACES_OF[x]}
        FT = {tuple(sorted(f)) for f in FACES_OF[lone]}
        HU = H1Q(FS)
        assert HU.n == 2
        if nu == 0:
            stab = [g for g in lin if {tuple(sorted(linact(g, p) for p in f)) for f in FS} == FS]
            for g in stab:
                s = {v: linact(g, v) for v in HU.V}
                if mat_order(HU.act(s)) != 3:
                    continue
                B_cnt += 1
                keepT = {tuple(sorted(s[v] for v in f)) for f in FT} == FT
                phi = iso_to_std[lone]
                inv = {v: k for k, v in phi.items()}
                perm = {x: phi[s[inv[x]]] for x in range(7)} if keepT else None
                af = affine_form(perm) if perm else None
                B_ok &= keepT and af is not None and af[0] in (2, 4)
                expl[("B 乘子", af[0] if af else None)] += 1
        au = autos(FS)
        three = 0
        keepsT = 0
        for s in au:
            M = HU.act(s)
            if mat_order(M) == 3:
                three += 1
            keepsT += {tuple(sorted(s[v] for v in f)) for f in FT} == FT
        expl[(f"ν＝{nu}", "|Aut(U)|", len(au), "H₁ 上 3 阶元", three, "保 T", keepsT)] += 1
        if nu == 1:
            C_ok &= three == 0
    B_ok &= B_cnt == 16
    log(f"B ν＝0 线性 3 阶元限制到 T 为 x↦ax＋b、a∈{{2,4}}（{B_cnt}/16）—— {'PASS' if B_ok else 'FAIL'}")
    log(f"C ν＝1 组合 Aut(U) 无 H₁ 上 3 阶元 —— {'PASS' if C_ok else 'FAIL'}")
    log("探索：")
    for k, c in sorted(expl.items(), key=str):
        log(f"  ×{c:2d} {k}")
    log(f"总判 : {'PASS' if (L_ok and A_ok and B_ok and C_ok) else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
