"""
is_the_class_intersection_a_sphere_with_eight_holes.py

算什么：`W³ ⟦锚:闭链两种分法交叉⟧` 跨类 7 ＝ 8 − 1 的 Alexander 读法（v564 草图「H₂(S³ 去 8 胞)」）。
        K（88 面）不 PL 入 ℝ³（`W³ ⟦锚:新点锥两集合⟧` ⑧）⟹ S³ 中的 Alexander 对偶无对象；改用 K 内部的 Mayer–Vietoris：
        K ＝ C₊ ∪ C₋（两个同号类，各 4 份拷贝面集之并，取闭包），I ＝ C₊ ∩ C₋（子复形交）。
        正合列给 Z/B ≅ ker(H₁(I) → H₁(C₊) ⊕ H₁(C₋))（文献值）——此式由上游读数与正合性推出，只作复现闸。
        检验的是几何内容：I 是否为「球面挖 8 个洞」，8 个洞即 8 条 3＋1 号胞闭链的 MV 边界。
辖域：典范标号、正规基；面集取自 `does_the_handshake_live_in_no_single_copy.py`（同 `how_do_the_two_splittings_of_29_cross.py`）；𝔽₂；全量。
复现闸：dim H₂(K) ＝ 29 · dim H₂(C±) ＝ 11 · dim ker(H₁(I) → H₁(C₊)⊕H₁(C₋)) ＝ 7。
预注册（运行前写）：
  A1 I 连通，H₂(I) ＝ 0，dim H₁(I) ＝ 7。FAIL 格：H₁(I) > 7（核为真子空间）或不连通。
  A2 每条胞闭链 c 的 MV 边界 ∂(c|C₊ 独有面) 是一条简单闭曲线（8/8）。FAIL 格：任一不是单圈。
  A3 8 条曲线两两顶点不交。FAIL 格：任一对相交。
  A4 I 为带边曲面（每条棱至多 2 面、顶点 link 为弧或圈），边界 ＝ 8 条曲线之并，χ(I) ＝ −6。FAIL 格：任一不符。
"""
import io
import itertools
import contextlib
from collections import Counter, defaultdict

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/does_the_handshake_live_in_no_single_copy.py"
OUT = BASE + "/is_the_class_intersection_a_sphere_with_eight_holes_results.txt"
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


class Cx:
    """有限 2-复形（面闭包），𝔽₂ 链与同调。"""

    def __init__(self, faces):
        self.F = sorted({tuple(sorted(f)) for f in faces})
        self.E = sorted({tuple(sorted(e)) for f in self.F for e in itertools.combinations(f, 2)})
        self.V = sorted({p for f in self.F for p in f})
        self.ei = {e: i for i, e in enumerate(self.E)}
        self.vi = {v: i for i, v in enumerate(self.V)}

    def d2(self, f):
        return sum(1 << self.ei[tuple(sorted(e))] for e in itertools.combinations(f, 2))

    def d1(self, e):
        return (1 << self.vi[e[0]]) | (1 << self.vi[e[1]])

    def betti(self):
        r2 = rank([self.d2(f) for f in self.F])
        r1 = rank([self.d1(e) for e in self.E])
        return len(self.V) - r1, len(self.E) - r1 - r2, len(self.F) - r2, r1, r2


def inter(A, B):
    """子复形交：面、棱、点各取交（棱可不属于任何公共面）。"""
    F = set(A.F) & set(B.F)
    E = set(A.E) & set(B.E)
    V = set(A.V) & set(B.V)
    return F, E, V


def main():
    src = io.open(SRC, encoding="utf-8").read()
    g = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src[:src.index("for k in range(2, 9):")], SRC, "exec"), g)
    FACES_OF, lab = g["FACES_OF"], g["ns"]["lab"]
    AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    ZERO = next(x for x in range(8) if lab[x] == (0, 0, 0))
    AXES_OF = {}
    for b in range(8):
        d = g["ns"]["loc_B"](b, ZERO)[1:]
        for i, t in enumerate(AX):
            if d == t or tuple(-x for x in d) == t:
                AXES_OF[b] = (i, 1 if d == t else -1)
    plus = [b for b in range(8) if AXES_OF[b][1] > 0]
    minus = [b for b in range(8) if AXES_OF[b][1] < 0]
    K = Cx(set().union(*(FACES_OF[b] for b in range(8))))
    Cp = Cx(set().union(*(FACES_OF[b] for b in plus)))
    Cm = Cx(set().union(*(FACES_OF[b] for b in minus)))
    bK, bp, bm = K.betti(), Cp.betti(), Cm.betti()
    log(f"K：V{len(K.V)} E{len(K.E)} F{len(K.F)} · (b₀,b₁,b₂) {bK[:3]}")
    log(f"C₊：V{len(Cp.V)} E{len(Cp.E)} F{len(Cp.F)} · {bp[:3]} · C₋：V{len(Cm.V)} E{len(Cm.E)} F{len(Cm.F)} · {bm[:3]}")
    FI, EI, VI = inter(Cp, Cm)
    # I 作为复形：面 FI，棱 EI（含不在公共面上的棱），点 VI
    Ie = sorted(EI)
    Iv = sorted(VI)
    iei = {e: i for i, e in enumerate(Ie)}
    ivi = {v: i for i, v in enumerate(Iv)}
    d1I = [(1 << ivi[e[0]]) | (1 << ivi[e[1]]) for e in Ie]
    d2I = [sum(1 << iei[tuple(sorted(e))] for e in itertools.combinations(f, 2)) for f in sorted(FI)]
    r1, r2 = rank(d1I), rank(d2I)
    b0I, b1I, b2I = len(Iv) - r1, len(Ie) - r1 - r2, len(FI) - r2
    chiI = len(Iv) - len(Ie) + len(FI)
    log(f"I ＝ C₊ ∩ C₋：V{len(Iv)} E{len(Ie)} F{len(FI)} · χ {chiI} · (b₀,b₁,b₂) ({b0I},{b1I},{b2I})")
    rep = bK[2] == 29 and bp[2] == 11 and bm[2] == 11
    # ker(H₁(I) → H₁(C₊)⊕H₁(C₋))：I 的 1-闭链中，在 C₊ 与 C₋ 中皆为边界者，模 I 的边界
    Z1I = []
    # I 的 1-闭链基
    piv = {}
    basis_tag = []
    for i, v in enumerate(d1I):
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
            Z1I.append(tag)

    def to_amb(chain, C):
        out = 0
        for i in range(len(Ie)):
            if (chain >> i) & 1:
                out |= 1 << C.ei[Ie[i]]
        return out

    def bounds(chain, C):
        B = [C.d2(f) for f in C.F]
        return rank(B + [to_amb(chain, C)]) == rank(B)

    # 核维数 ＝ dim{z ∈ Z₁(I)：z 在两侧皆为边界} − dim B₁(I)
    Bp = [Cp.d2(f) for f in Cp.F]
    Bm = [Cm.d2(f) for f in Cm.F]
    # 线性：在 Z₁(I) 上解「像落在 B₁(C₊) 且落在 B₁(C₋)」——用商映射秩
    def quot_rank(vecs, Bsp):
        return rank(Bsp + vecs) - rank(Bsp)

    zp = [to_amb(z, Cp) for z in Z1I]
    zm = [to_amb(z, Cm) for z in Z1I]
    # 组合映射 Z₁(I) → C₁(C₊)/B ⊕ C₁(C₋)/B 的核维数 ＝ dim Z₁(I) − 秩
    shift = len(Cp.E)
    comb = [a | (b << shift) for a, b in zip(zp, zm)]
    Bcomb = Bp + [b << shift for b in Bm]
    kerZ = len(Z1I) - quot_rank(comb, Bcomb)
    kerdim = kerZ - r2
    rep &= kerdim == 7
    log(f"复现闸 b₂(K)＝29 · b₂(C±)＝11 · dim ker(H₁(I)→H₁(C₊)⊕H₁(C₋)) ＝ {kerdim} —— {'PASS' if rep else 'FAIL'}")
    a1 = b0I == 1 and b2I == 0 and b1I == 7
    log(f"A1 I 连通 · H₂(I)＝0 · H₁(I)＝7：({b0I},{b2I},{b1I}) —— {'PASS' if a1 else 'FAIL'}")
    # 8 条 3＋1 号胞闭链（复用上游定义：4 份拷贝、轴型 0、号分布 3:1）
    def atype(S):
        ax = Counter(AXES_OF[b][0] for b in S)
        return sum(1 for v in ax.values() if v == 2)

    cells31 = [S for S in itertools.combinations(range(8), 4)
               if atype(S) == 0 and sorted(Counter(AXES_OF[b][1] for b in S).values()) == [1, 3]]
    assert len(cells31) == 8
    FP = set(Cp.F) - set(Cm.F)
    loops = []
    for S in cells31:
        C = Cx(set().union(*(FACES_OF[b] for b in S)))
        # 该胞平面闭链：C 的 2-闭链中不含穿原点面者（上游 Q3：恰 1 维）——此处取 C 的全部 2-闭链，逐个求 MV 边界
        B2 = [C.d2(f) for f in C.F]
        cyc = []
        piv2 = {}
        for i, v in enumerate(B2):
            tag = 1 << i
            while v:
                h = v.bit_length() - 1
                if h in piv2:
                    pv, pt = piv2[h]
                    v ^= pv
                    tag ^= pt
                else:
                    piv2[h] = (v, tag)
                    break
            if not v:
                cyc.append(tag)
        # 取不在 B 内的那一条（模 Z₂(C₊)＋Z₂(C₋) 非零）
        def faces_of(tag):
            return [C.F[i] for i in range(len(C.F)) if (tag >> i) & 1]

        def kvec(fs):
            return sum(1 << K.F.index(f) for f in fs)

        Bsp = []
        for CC in (Cp, Cm):
            B2c = [CC.d2(f) for f in CC.F]
            pc = {}
            for i, v in enumerate(B2c):
                tag = 1 << i
                while v:
                    h = v.bit_length() - 1
                    if h in pc:
                        pv, pt = pc[h]
                        v ^= pv
                        tag ^= pt
                    else:
                        pc[h] = (v, tag)
                        break
                if not v:
                    Bsp.append(kvec([CC.F[i] for i in range(len(CC.F)) if (tag >> i) & 1]))
        chosen = None
        for t in cyc:
            kv = kvec(faces_of(t))
            if rank(Bsp + [kv]) > rank(Bsp):
                chosen = faces_of(t)
                break
        assert chosen is not None
        a = [f for f in chosen if f in FP]
        bd = Counter()
        for f in a:
            for e in itertools.combinations(f, 2):
                bd[tuple(sorted(e))] ^= 1
        edges = [e for e, c in bd.items() if c]
        assert all(e in EI for e in edges), "MV 边界不在 I 内"
        loops.append(edges)
    a2 = True
    for edges in loops:
        deg = Counter(p for e in edges for p in e)
        adj = defaultdict(set)
        for u, v in edges:
            adj[u].add(v)
            adj[v].add(u)
        start = edges[0][0]
        seen, st = {start}, [start]
        while st:
            u = st.pop()
            for w in adj[u] - seen:
                seen.add(w)
                st.append(w)
        simple = all(d == 2 for d in deg.values()) and len(seen) == len(deg)
        a2 &= simple
    log(f"A2 8 条 MV 边界各为简单闭曲线：长度 {[len(e) for e in loops]} —— {'PASS' if a2 else 'FAIL'}")
    vs = [set(p for e in edges for p in e) for edges in loops]
    meets = [(i, j, len(vs[i] & vs[j])) for i, j in itertools.combinations(range(8), 2) if vs[i] & vs[j]]
    a3 = not meets
    log(f"A3 两两顶点不交：相交对 {len(meets)}（{Counter(m[2] for m in meets)}）—— {'PASS' if a3 else 'FAIL'}")
    efc = Counter()
    for f in FI:
        for e in itertools.combinations(f, 2):
            efc[tuple(sorted(e))] += 1
    surf = all(efc[e] <= 2 for e in Ie) and all(efc[e] >= 1 for e in Ie)
    bdry = {e for e in Ie if efc[e] == 1}
    loopset = {e for edges in loops for e in edges}
    a4 = surf and bdry == loopset and chiI == -6
    log(f"A4 带边曲面 {surf}（每棱面数分布 {dict(Counter(efc[e] for e in Ie))}）· 边界 ＝ 8 曲线之并 {bdry == loopset} · χ {chiI} —— {'PASS' if a4 else 'FAIL'}")
    # 探索读数（A3/A4 FAIL 后补，非预注册）：I 是否为八面体 1-骨架，8 条 MV 边界是否即其 8 个三角面
    octa = {(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)}
    tris = {frozenset(t) for t in itertools.combinations(Iv, 3)
            if all(tuple(sorted(e)) in EI for e in itertools.combinations(t, 2))}
    lt = {frozenset(p for e in edges for p in e) for edges in loops}
    log(f"  探索：I 顶点 ＝ ±eᵢ {set(Iv) == octa} · 度数 {sorted(Counter(p for e in Ie for p in e).values())}"
        f" · I 中三角形 {len(tris)} · 8 条 MV 边界 ＝ 这 8 个三角形 {lt == tris}"
        f" · 不交对 {28 - len(meets)}（八面体对面 4 对）")
    # 探索读数（非预注册）：八面体 8 个三角面各属哪一类（每个三角形在一侧由八面体面本身填充）
    octf = [tuple(sorted(t)) for t in tris]
    inP = sum(1 for t in octf if t in set(Cp.F))
    inM = sum(1 for t in octf if t in set(Cm.F))
    both = sum(1 for t in octf if t in set(Cp.F) and t in set(Cm.F))
    log(f"  探索：八面体 8 面属 C₊ {inP} · 属 C₋ {inM} · 兼属 {both}")
    log(f"总判 : {'PASS' if rep and a1 and a2 and a3 and a4 else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
