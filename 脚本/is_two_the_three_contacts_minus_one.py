"""
is_two_the_three_contacts_minus_one.py

算什么：号 3:1 的 4-份并 U 的 b₁ ＝ 2（`which_four_copy_unions_have_no_loops.py`）从哪来。
        把 U 劈成 U₃（三份同号拷贝之并）∪ T（落单那份），读 MV：
          H₁(U₃)⊕H₁(T) → H₁(U) → H̃₀(U₃∩T) → H̃₀(U₃)⊕H̃₀(T)。
        `W³ ⟦锚:跨类七即八面体骨架⟧`：异号非对径的两份拷贝恰交于一条棱，对径对无交。
        p ＝ 0 时 T 与三份同号拷贝皆异号非对径 ⟹ 预言 U₃∩T ＝ 3 条两两不交的棱，
        若 H₁(U₃) ＝ H₁(T) ＝ 0 且 U₃、T 连通，则 H₁(U) ≅ H̃₀(3 点) ≅ ℤ²，即「2 ＝ 3 个接触 − 1」，
        C₃ 轮换三条棱 ⟹ H̃₀ 为 ℤ[C₃] 的增广理想 ≅ ℤ[ω]（文献值）。
辖域：面集同上游；𝔽₂ 读秩与连通分支；号 3:1 的 32 个并全量。

预注册（运行前写）：
  T1 p ＝ 0 的 8 个：U₃∩T 恰 3 个连通分支、每支为单条棱（V2 E1 F0）· b₁(U₃) ＝ b₁(T) ＝ 0 · U₃、T 连通
     ⟹ MV 给 b₁(U) ＝ 3 − 1 ＝ 2，与实测 b₁(U) 相符。
     FAIL 格：分支数 ≠ 3 · 某支不是单棱 · b₁(U₃) 或 b₁(T) ≠ 0（则 2 不是「接触数 − 1」）。
  T2 p ＝ 1 的 24 个：T 与同轴那份对径无交 ⟹ U₃∩T 恰 2 条棱，接触项只给 1；
     b₁(U) ＝ 2 须另有 1 来自 H₁(U₃)（即 b₁(U₃) ＝ 1）。
     FAIL 格：接触分支数 ≠ 2，或 b₁(U₃) ＋ (分支数 − 1) ≠ 2。
  T0 存活：对每个并核 MV 维数恒等式 b₁(U) ＝ b₁(U₃) ＋ b₁(T) − r ＋ (分支数 − 1) 中 r ＝ 0
     （H₁(U₃∩T) ＝ 0 时 r ＝ 0）；分支数由独立的并查集算，不由秩推出。
"""
import io
import itertools
import contextlib
import runpy
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "is_two_the_three_contacts_minus_one_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def components(V, E):
    par = {v: v for v in V}

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in E:
        par[f(a)] = f(b)
    groups = {}
    for v in V:
        groups.setdefault(f(v), []).append(v)
    return list(groups.values())


def main():
    g0 = runpy.run_path(BASE + "is_the_class_intersection_a_sphere_with_eight_holes.py")
    src = io.open(g0["SRC"], encoding="utf-8").read()
    h = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src[:src.index("for k in range(2, 9):")], g0["SRC"], "exec"), h)
    FACES_OF, lab = h["FACES_OF"], h["ns"]["lab"]
    Cx = g0["Cx"]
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

    def U(S):
        return Cx(set().union(*(FACES_OF[b] for b in S)))

    rows = {0: [], 1: []}
    live = True
    for S in itertools.combinations(range(8), 4):
        signs = Counter(sg[b][1] for b in S)
        if sorted(signs.values()) != [1, 3]:
            continue
        p = sum(1 for v in Counter(sg[b][0] for b in S).values() if v == 2)
        odd_sign = min(signs, key=signs.get)
        T = [b for b in S if sg[b][1] == odd_sign]
        U3 = [b for b in S if sg[b][1] != odd_sign]
        CU, CU3, CT = U(S), U(U3), U(T)
        FI = set(CU3.F) & set(CT.F)
        EI = set(CU3.E) & set(CT.E)
        VI = set(CU3.V) & set(CT.V)
        comps = components(VI, EI)
        comp_shape = sorted((len(c), sum(1 for e in EI if e[0] in c)) for c in comps)
        bU, bU3, bT = CU.betti(), CU3.betti(), CT.betti()
        # 交的 H₁（无面时 ＝ E − V ＋ 分支数）
        h1I = len(EI) - len(VI) + len(comps) if not FI else None
        live &= h1I == 0
        pred = bU3[1] + bT[1] + (len(comps) - 1)
        rows[p].append((len(comps), tuple(comp_shape), len(FI), bU3[0], bU3[1], bT[0], bT[1], bU[1], pred))
    log(f"T0 存活：交无面且 H₁(U₃∩T) ＝ 0（每支为树）—— {'PASS' if live else 'FAIL'}")
    for p in (0, 1):
        for k, n in Counter(rows[p]).items():
            log(f"  p {p} ×{n:2d} · 接触分支 {k[0]}（每支 (点,棱) {list(k[1])}）· 交面 {k[2]}"
                f" · U₃ (b₀,b₁) ({k[3]},{k[4]}) · T (b₀,b₁) ({k[5]},{k[6]}) · b₁(U) {k[7]} · MV 预言 {k[8]}")
    t1 = all(r[0] == 3 and all(s == (2, 1) for s in r[1]) and r[2] == 0 and r[3] == 1 and r[4] == 0
             and r[5] == 1 and r[6] == 0 and r[7] == 2 for r in rows[0])
    t2 = all(r[0] == 2 and r[4] + (r[0] - 1) == 2 and r[7] == 2 for r in rows[1])
    log(f"T1 p ＝ 0：2 ＝ 3 个单棱接触 − 1，两侧无圈 —— {'PASS' if t1 else 'FAIL'}")
    log(f"T2 p ＝ 1：2 条接触 ＋ U₃ 自带 1 圈 —— {'PASS' if t2 else 'FAIL'}")
    log(f"总判 : {'PASS' if live and t1 and t2 else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
