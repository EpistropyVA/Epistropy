"""
does_one_new_point_per_side_read_the_cross_seven.py

算什么：板上「等号／第三方 S⁰ · 下一周期复形」——以本周期为 link 的新点读出什么。
        `W³ ⟦锚:新点锥两集合⟧` 已测：B 档（一个新点锥过 T₊、T₋）proj₂ ＝ 2、new₁ ＝ 1；C 档（锥过整个 K）proj₂ ＝ 29。
        本脚本加 ε 档：每侧一个新点，L_ε ＝ K ∪ O₊∗C₊ ∪ O₋∗C₋（C± 为 ε 劈分两类，`W³ ⟦锚:跨类七即八面体骨架⟧`）。
        两锥各可缩、交为 I（八面体 1-骨架）⟹ L_ε ≃ ΣI ＝ {O₊,O₋} ∗ I，H₂ ≅ H₁(I) ＝ 7（MV，文献值）。
辖域：K（88 面，14 顶点）；𝔽₂ 全程，ℤ 只核 H₁、H₂ 挠；全量。
预注册（运行前写）：
  N1 L_ε 的 𝔽₂ Betti ＝ (1, 0, 7, 0)，ℤ 上 H₁、H₂ 无挠。FAIL 格：不符。
  N2 Z₂(K) → H₂(L_ε) 的核恰为 B ＝ Z₂(C₊) ＋ Z₂(C₋)（22 维），像 7 维。FAIL 格：核 ≠ B。
  N3 8 条 3＋1 号胞闭链之像张成该 7 维。FAIL 格：秩 ≠ 7。
  N4 B 档两条被锥面球（∂T₊ ＝ S₊、∂T₋ ＝ S₋）各属一侧：S₊ ∈ Z₂(C₊)、S₋ ∈ Z₂(C₋)。FAIL 格：任一不在。
  N5 对照：单个新点锥过整个 K，约化 𝔽₂ Betti 全 0。FAIL ⟹ 读数器错。
"""
import io
import itertools
import contextlib
import runpy

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "does_one_new_point_per_side_read_the_cross_seven_results.txt"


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


class SC:
    """单纯复形（由最大单形闭包），𝔽₂。"""

    def __init__(self, simplices):
        S = set()
        for s in simplices:
            s = tuple(sorted(s, key=str))
            for k in range(1, len(s) + 1):
                S |= set(itertools.combinations(s, k))
        self.cells = {d: sorted((c for c in S if len(c) == d + 1), key=lambda c: tuple(map(str, c))) for d in range(4)}
        self.idx = {d: {c: i for i, c in enumerate(self.cells[d])} for d in range(4)}

    def bd(self, c):
        d = len(c) - 1
        return sum(1 << self.idx[d - 1][f] for f in itertools.combinations(c, d))

    def chain(self, d, cells):
        return sum(1 << self.idx[d][tuple(sorted(c, key=str))] for c in cells)

    def boundaries(self, d):
        return [self.bd(c) for c in self.cells.get(d + 1, [])]

    def betti(self):
        r = {d: rank(self.boundaries(d - 1)) if d >= 1 else 0 for d in range(5)}
        r[4] = 0
        return tuple(len(self.cells[d]) - r[d] - (r[d + 1] if d + 1 <= 3 else 0) for d in range(4))


def zsnf_tors(sc):
    from sympy import Matrix, ZZ
    from sympy.matrices.normalforms import smith_normal_form
    out = {}
    for d in (1, 2):
        rows = sc.cells[d]
        cols = sc.cells[d + 1]
        if not cols:
            out[d] = []
            continue
        M = Matrix.zeros(len(rows), len(cols))
        for j, c in enumerate(cols):
            for i, f in enumerate(itertools.combinations(c, len(c) - 1)):
                M[sc.idx[d][f], j] += (-1) ** (len(c) - 1 - i)
        S = smith_normal_form(M, domain=ZZ)
        out[d] = [abs(S[i, i]) for i in range(min(S.shape)) if abs(S[i, i]) > 1]
    return out


def main():
    log = []
    g = runpy.run_path(BASE + "is_the_class_intersection_a_sphere_with_eight_holes.py")
    s = io.open(g["SRC"], encoding="utf-8").read()
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(s[:s.index("for k in range(2, 9):")], g["SRC"], "exec"), ns)
    FACES_OF, lab = ns["FACES_OF"], ns["ns"]["lab"]
    AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    Z0 = next(x for x in range(8) if lab[x] == (0, 0, 0))
    sg = {}
    for b in range(8):
        d = ns["ns"]["loc_B"](b, Z0)[1:]
        for i, t in enumerate(AX):
            if d == t:
                sg[b] = (i, 1)
            if tuple(-x for x in d) == t:
                sg[b] = (i, -1)
    plus = [b for b in range(8) if sg[b][1] > 0]
    minus = [b for b in range(8) if sg[b][1] < 0]
    FK = set(tuple(sorted(f)) for b in range(8) for f in FACES_OF[b])
    Fp = set(tuple(sorted(f)) for b in plus for f in FACES_OF[b])
    Fm = set(tuple(sorted(f)) for b in minus for f in FACES_OF[b])
    K = SC(FK)
    OP, OM = ("O+",), ("O-",)
    cone = lambda apex, faces: [tuple(sorted(f, key=str)) + apex for f in faces]
    key = lambda c: tuple(sorted(c, key=str))
    # 统一顶点排序：用 str 排序避免元组与字符串混比
    def SCs(simps):
        return SC([tuple(sorted(x, key=str)) for x in simps])
    Kk = SCs(FK)
    Le = SCs(list(FK) + [tuple(f) + OP for f in Fp] + [tuple(f) + OM for f in Fm])
    Lc = SCs(list(FK) + [tuple(f) + OP for f in FK])
    bK, bE, bC = Kk.betti(), Le.betti(), Lc.betti()
    tors = zsnf_tors(Le)
    n1 = bE == (1, 0, 7, 0) and not tors[1] and not tors[2]
    log.append(f"K Betti {bK} · L_ε Betti {bE} · ℤ 挠 H₁ {tors[1]} H₂ {tors[2]} —— N1 {'PASS' if n1 else 'FAIL'}")
    red = (bC[0] - 1,) + bC[1:]
    n5 = red == (0, 0, 0, 0)
    log.append(f"N5 对照 C 档单锥约化 Betti {red} —— {'PASS' if n5 else 'FAIL（读数器错）'}")
    # Z₂(K) 在 L_ε 的 C₂ 中
    def cycles2(sc):
        B2 = [sc.bd(c) for c in sc.cells[2]]
        piv, out = {}, []
        for i, v in enumerate(B2):
            tag = 1 << i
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
                out.append([sc.cells[2][j] for j in range(len(sc.cells[2])) if (tag >> j) & 1])
        return out
    ZK = cycles2(Kk)
    Zp = cycles2(SCs(Fp))
    Zm = cycles2(SCs(Fm))
    toL = lambda cells: Le.chain(2, [key(c) for c in cells])
    BL = Le.boundaries(2)
    rB = rank(BL)
    img = rank(BL + [toL(z) for z in ZK]) - rB
    Bvec = [toL(z) for z in Zp + Zm]
    dimB = rank(Bvec)
    B_dies = rank(BL + Bvec) == rB
    n2 = len(ZK) == 29 and img == 7 and dimB == 22 and B_dies
    log.append(f"N2 Z₂(K) {len(ZK)} 维 → H₂(L_ε) 像 {img} 维 · B {dimB} 维全死 {B_dies} —— {'PASS' if n2 else 'FAIL'}")
    # 8 条 3＋1 号胞闭链（复用上游定义）
    from collections import Counter
    def atype(S):
        ax = Counter(sg[b][0] for b in S)
        return sum(1 for v in ax.values() if v == 2)
    cells31 = [S for S in itertools.combinations(range(8), 4)
               if atype(S) == 0 and sorted(Counter(sg[b][1] for b in S).values()) == [1, 3]]
    cyc31 = []
    for S in cells31:
        FS = set(tuple(sorted(f)) for b in S for f in FACES_OF[b])
        for z in cycles2(SCs(FS)):
            v = toL(z)
            if rank(BL + [v]) > rB:
                cyc31.append(v)
                break
    r31 = rank(BL + cyc31) - rB
    n3 = len(cyc31) == 8 and r31 == 7
    log.append(f"N3 8 条 3＋1 号胞闭链之像秩 {r31}（取到 {len(cyc31)} 条）—— {'PASS' if n3 else 'FAIL'}")
    # N4：S± ＝ 体对角位（坐标全非零）四点在各类内张成的四面体球面
    def tet_sphere(cls, Fcls):
        pts = sorted({p for b in cls for f in FACES_OF[b] for p in f if all(p[-3:])}, key=str)
        tri = [key(t) for t in itertools.combinations(pts, 3) if tuple(sorted(t)) in Fcls or key(t) in {key(f) for f in Fcls}]
        return pts, tri
    ok4 = True
    for name, cls, Fcls, Zc in (("S₊", plus, Fp, Zp), ("S₋", minus, Fm, Zm)):
        pts, tri = tet_sphere(cls, Fcls)
        sc = SCs(Fcls)
        v = sc.chain(2, tri)
        closed = all(bin(sum(1 << sc.idx[1][e] for t in tri for e in itertools.combinations(t, 2) if False)).count("1") == 0 for _ in [0])
        bdv = 0
        for t in tri:
            bdv ^= sc.bd(t)
        Zvec = [sc.chain(2, [key(c) for c in z]) for z in Zc]
        inZ = bdv == 0 and len(tri) == 4 and rank(Zvec + [v]) == rank(Zvec)
        ok4 &= inZ
        log.append(f"  {name}：顶点 {len(pts)} · 面 {len(tri)} · 闭 {bdv == 0} · ∈ Z₂(本类) {inZ}")
    log.append(f"N4 两条被锥面球各属一侧 —— {'PASS' if ok4 else 'FAIL'}")
    log.append(f"总判 : {'PASS' if n1 and n2 and n3 and ok4 and n5 else 'FAIL'}")
    print("\n".join(log))
    open(OUT, "w", encoding="utf-8").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
