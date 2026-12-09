"""
does_the_cone_mv_boundary_equal_the_class_mv_boundary.py

算什么：`W³ ⟦锚:跨类七即八面体骨架⟧` 的跨类 7 ＝ dim Z₂(K)/B 与 `⟦锚:新点锥两集合⟧` ⑦′ 的
        H₂(L_ε) ＝ 7 之间，正文只写了「≅ H₁(I)」与「恰为跨类 7」两句断言，**没写出映射**。
        本脚本写出它并测：两个 MV 连接映射是不是同一个链层公式。

        机制（本脚本要测的那句）：ε 劈分的交 I 无面（F ＝ 0）⟹ C₂(K) ＝ C₂(C₊) ⊕ C₂(C₋) 为直和
        ⟹ 任一 z ∈ Z₂(K) 的分解 z ＝ z₊ ＋ z₋ 唯一，连接映射有无选择的链层公式
            Φ(z) ＝ ∂z₊ ∈ Z₁(I)。
        同一公式又是锥盖 L_ε ＝ (O₊∗C₊) ∪ (O₋∗C₋) 的连接映射 ∂_L：两锥交仍为 I（无 2-胞）
        ⟹ C₂(L_ε) 对两锥也是直和，而 C₂(C±) ⊂ C₂(O±∗C±) ⟹ ∂_L∘j ＝ Φ 逐链成立（j 为 K ↪ L_ε）。
        ⟹ 三个 7（H₁(I) · Z₂(K)/B · H₂(L_ε)）不是三个数，是一个对象加两个典范同构。

辖域：典范标号、正规基；面集取自 `does_the_handshake_live_in_no_single_copy.py`（经
      `is_the_class_intersection_a_sphere_with_eight_holes.py` 转手，同上游两脚本）；
      𝔽₂ 全程，ℤ 只核 ε 档 H₂(L_ε) 的挠；4＋4 劈法全量 35 种。

复现闸（上游已有，只作读数器自检，非本次主张）：
      dim Z₂(K) ＝ 29 · dim Z₂(C±) ＝ 11 · dim H₁(I_ε) ＝ 7 · F(I_ε) ＝ 0 · b₂(L_ε) ＝ 7。

预注册（运行前写）：
  M1 Φ 良定：F(I_ε) ＝ 0（无公共面）且 dim[C₂(C₊)∩C₂(C₋)] ＝ 0；ker Φ ＝ B ＝ Z₂(C₊)⊕Z₂(C₋)（22 维）；
     im Φ ＝ Z₁(I) 全体（7 维，因 B₁(I) ＝ 0）。
     FAIL 格：存在公共面 · ker 维数 ≠ 22 或 ker ≠ B（含互不包含）· im 维数 ≠ 7。
  M2 ∂_L∘j ＝ Φ **逐链**成立：取 Z₂(K) 的 29 条基，两式给出的 1-链逐位相同（不是只秩相同）。
     且 j_* : Z₂(K) → H₂(L_ε) 满（像 7 ＝ b₂(L_ε)），核恰 B。
     FAIL 格：任一条基上两式的 1-链不同 · 像 < 7（锥胞另带了 H₂ 类）。
  M3 基对应：8 条 3＋1 号胞闭链在 Φ 下一一对到八面体的 8 个三角形 1-闭链（双射），
     且 8 个像之和 ＝ 0 为唯一关系（秩 7）。
     FAIL 格：不是双射 · 某个像不是三角闭链 · 秩 ≠ 7 或另有关系。
  M4 ∂_L 在整个 H₂(L_ε) 上是同构（不只在 j 的像上）：取含锥胞的 H₂(L_ε) 基 7 条，
     ∂_L 像秩 7、核 0。
     FAIL 格：秩 < 7 或核非零（则 ⑦′ 的「≅」只在 K 的像上成立，正文须加辖域）。
  M5 控制臂 · 全 35 种劈法：恒等式 dim Z₂(K)/B_s ＝ dim H₁(I_s) − rank[H₁(I_s) → H₁(C₊)⊕H₁(C₋)]
     与 dim H₂(L_s) ＝ dim H₁(I_s) 应对**每一种**劈法成立（后者因两锥恒可缩）。
     ⟹ 主张：Z/B_s ＝ H₂(L_s) **只在 ε 劈分成立**；其余 34 种 H₂(L_s) > Z/B_s。
     FAIL 格：任一劈法违反两条恒等式之一 · 另有非 ε 劈法取到等号（则「下一周期恰读到跨类数」
     不是 ε 劈分的特性，⑦′ 的读法须改）。
  M6 M1 的证伪臂（单删「无面」这道闸）：公共面的归属是一个选择。两种极端选择
     Φ↑（公共面全归 ＋ 侧）与 Φ↓（全归 − 侧）在 ε 劈分上必须逐链相同（F(I) ＝ 0，无可选）；
     在每个 F(I_s) > 0 的劈法上必须**存在** z ∈ Z₂(K) 使两式的 1-链不同（链层歧义真实发生），
     而两式诱导到 H₁(I_s) ＝ Z₁/B₁ 上的映射仍相同（MV 在同调层与选择无关）。
     FAIL 格：某个 F(I_s) > 0 的劈法上两式逐链恒同（则「无面」不是 Φ 良定的那道闸，
     M1 的机制叙述须改）· 或某劈法上两式在同调层也不同（则实现错，MV 的选择无关性没做到）。
"""
import io
import itertools
import contextlib
import runpy
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "does_the_cone_mv_boundary_equal_the_class_mv_boundary_results.txt"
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


def reduce_by(vs, basis):
    """返回 vs 中模 basis 张成后仍独立的那些（贪心），以及它们。"""
    piv = {}
    for v in basis:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    out = []
    for v0 in vs:
        v = v0
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                out.append(v0)
                break
    return out


def kernel_basis(vecs):
    """给定列向量列表 vecs（位掩码），返回其 𝔽₂ 零空间的基，元素为系数位掩码。"""
    piv = {}
    out = []
    for i, v0 in enumerate(vecs):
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
            out.append(tag)
    return out


class Cpx:
    """有限单纯复形（最大单形闭包，维 ≤ 3），𝔽₂。顶点按 str 排序以容纳混型顶点。"""

    def __init__(self, simplices):
        S = set()
        for s in simplices:
            s = tuple(sorted(s, key=str))
            for k in range(1, len(s) + 1):
                S |= set(itertools.combinations(s, k))
        self.c = {d: sorted((x for x in S if len(x) == d + 1), key=lambda t: tuple(map(str, t)))
                  for d in range(4)}
        self.i = {d: {x: j for j, x in enumerate(self.c[d])} for d in range(4)}

    def bd(self, s):
        d = len(s) - 1
        if d == 0:
            return 0
        return sum(1 << self.i[d - 1][f] for f in itertools.combinations(s, d))

    def bmat(self, d):
        return [self.bd(s) for s in self.c[d]]

    def chain(self, d, cells):
        return sum(1 << self.i[d][tuple(sorted(c, key=str))] for c in cells)

    def b2(self):
        z2 = len(self.c[2]) - rank(self.bmat(2))
        return z2 - rank(self.bmat(3))


def main():
    # ---- 上游面集与 ε 号（同 is_the_sign_split_the_only_face_free_interface.py 的取法）----
    g = runpy.run_path(BASE + "is_the_class_intersection_a_sphere_with_eight_holes.py")
    src = io.open(g["SRC"], encoding="utf-8").read()
    h = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src[:src.index("for k in range(2, 9):")], g["SRC"], "exec"), h)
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
    Cx, rk = g["Cx"], g["rank"]
    assert rk([1]) == 1

    FK = sorted({tuple(sorted(f)) for b in range(8) for f in FACES_OF[b]})
    fK = {f: i for i, f in enumerate(FK)}
    K = Cx(FK)
    plus = [b for b in range(8) if sg[b][1] > 0]
    minus = [b for b in range(8) if sg[b][1] < 0]

    def split_data(A):
        """给定 4 份拷贝 A（其余为 B），返回该劈法的全部读数。"""
        Bc = tuple(b for b in range(8) if b not in A)
        FA = sorted({tuple(sorted(f)) for b in A for f in FACES_OF[b]})
        FB = sorted({tuple(sorted(f)) for b in Bc for f in FACES_OF[b]})
        CA, CB = Cx(FA), Cx(FB)
        FI = sorted(set(FA) & set(FB))
        EI = sorted(set(CA.E) & set(CB.E))
        VI = sorted(set(CA.V) & set(CB.V))
        ei = {e: i for i, e in enumerate(EI)}
        vi = {v: i for i, v in enumerate(VI)}
        d1I = [(1 << vi[e[0]]) | (1 << vi[e[1]]) for e in EI]
        d2I = [sum(1 << ei[tuple(sorted(e))] for e in itertools.combinations(f, 2)) for f in FI]
        r1I, r2I = rank(d1I), rank(d2I)
        b1I = len(EI) - r1I - r2I
        # Z₁(I) 的基（系数在 EI 上）
        Z1I = []
        piv = {}
        for i, v0 in enumerate(d1I):
            v, tag = v0, 1 << i
            while v:
                hh = v.bit_length() - 1
                if hh in piv:
                    pv, pt = piv[hh]
                    v ^= pv
                    tag ^= pt
                else:
                    piv[hh] = (v, tag)
                    break
            if not v:
                Z1I.append(tag)

        def to_amb(ch, C):
            return sum(1 << C.ei[EI[i]] for i in range(len(EI)) if (ch >> i) & 1)

        BA = [CA.d2(f) for f in CA.F]
        BB = [CB.d2(f) for f in CB.F]
        shift = len(CA.E)
        comb = [to_amb(z, CA) | (to_amb(z, CB) << shift) for z in Z1I]
        Bcomb = BA + [x << shift for x in BB]
        rk_to_sides = rank(Bcomb + comb) - rank(Bcomb)      # rank[H₁(I)→H₁(A)⊕H₁(B)]，在 Z₁ 层
        kerdim = (len(Z1I) - rk_to_sides) - r2I             # 模 B₁(I)

        # Z₂ 与 B ＝ Z₂(A)＋Z₂(B)，都写到 C₂(K) 的坐标里
        def z2_in_K(C):
            kb = kernel_basis([C.d2(f) for f in C.F])
            out = []
            for tag in kb:
                out.append(sum(1 << fK[C.F[i]] for i in range(len(C.F)) if (tag >> i) & 1))
            return out

        ZK = z2_in_K(K)
        ZA, ZB = z2_in_K(CA), z2_in_K(CB)
        dimB = rank(ZA + ZB)
        dimZ = rank(ZK)
        zoverB = dimZ - dimB

        # L_s ＝ K ∪ O_A∗C_A ∪ O_B∗C_B
        L = Cpx(list(FK) + [tuple(f) + ("O+",) for f in FA] + [tuple(f) + ("O-",) for f in FB])
        b2L = L.b2()
        return dict(A=A, B=Bc, CA=CA, CB=CB, FA=FA, FB=FB, FI=FI, EI=EI, VI=VI, Z1I=Z1I,
                    b1I=b1I, r2I=r2I, kerdim=kerdim, dimB=dimB, dimZ=dimZ, zoverB=zoverB,
                    b2L=b2L, ZK=ZK, ZA=ZA, ZB=ZB, L=L, ei=ei)

    # ================= ε 劈分：M1–M4 =================
    E = split_data(tuple(sorted(plus)))
    CA, CB, FA, FB = E["CA"], E["CB"], E["FA"], E["FB"]
    EI, ei, Z1I = E["EI"], E["ei"], E["Z1I"]
    log(f"复现闸：dim Z₂(K) {E['dimZ']} · dim Z₂(C±) {len(E['ZA'])}/{len(E['ZB'])}"
        f" · I 的 V{len(E['VI'])} E{len(EI)} F{len(E['FI'])} · H₁(I) {E['b1I']}"
        f" · b₂(L_ε) {E['b2L']} · Z/B {E['zoverB']}")
    rep = (E["dimZ"] == 29 and len(E["ZA"]) == 11 and len(E["ZB"]) == 11
           and len(E["FI"]) == 0 and E["b1I"] == 7 and E["b2L"] == 7)
    log(f"  —— {'PASS' if rep else 'FAIL（读数器错，下面各格不可信）'}")

    # --- M1：Φ(z) ＝ ∂z₊ 良定 ---
    setFA = set(FA)
    face_side = {f: (0 if f in setFA else 1) for f in FK}   # 0 ＝ 加号侧，1 ＝ 减号侧
    inter_faces = [f for f in FK if f in setFA and f in set(FB)]

    def Phi(zvec):
        """z（C₂(K) 坐标）↦ ∂z₊ 的 EI 坐标；z₊ ＝ z 落在 C₊ 面上的部分。
        ⚠ 先在 K 的棱坐标上全量累加 XOR，**再**查支集是否落在 I 内——
        单张 C₊ 面的三条棱多半不在 I 上，抵消只发生在整条闭链求和之后。"""
        bd = 0
        for i in range(len(FK)):
            if (zvec >> i) & 1 and face_side[FK[i]] == 0:
                bd ^= K.d2(FK[i])
        out = 0
        for i in range(len(K.E)):
            if (bd >> i) & 1:
                e = K.E[i]
                assert e in ei, f"∂z₊ 出界：{e} 不在 I 的棱里"
                out |= 1 << ei[e]
        return out

    ZKb = E["ZK"]
    imgs = [Phi(z) for z in ZKb]
    dim_im = rank(imgs)
    ker_dim = E["dimZ"] - dim_im
    Bvecs = E["ZA"] + E["ZB"]
    # ker Φ ⊇ B 与 ker Φ ⊆ B（两向都查，不只比维数）
    B_in_ker = all(Phi(v) == 0 for v in Bvecs)
    # ker Φ 的基：imgs 的零空间，系数掩码回代到 ZKb
    kerv = [_xor([ZKb[i] for i in range(len(ZKb)) if (tag >> i) & 1])
            for tag in kernel_basis(imgs)]
    ker_in_B = rank(Bvecs + kerv) == rank(Bvecs)
    dimB = rank(Bvecs)
    m1 = (len(inter_faces) == 0 and dimB == 22 and ker_dim == 22
          and B_in_ker and ker_in_B and dim_im == 7 and dim_im == len(Z1I) - E["r2I"])
    log(f"M1 公共面 {len(inter_faces)} · dim B {dimB} · dim ker Φ {ker_dim}"
        f" · B ⊆ ker {B_in_ker} · ker ⊆ B {ker_in_B} · dim im Φ {dim_im}（Z₁(I) {len(Z1I)}，B₁(I) {E['r2I']}）"
        f" —— {'PASS' if m1 else 'FAIL'}")

    # --- M2：∂_L∘j ＝ Φ 逐链 ---
    L = E["L"]
    cellA = set(tuple(sorted(f, key=str)) for f in FA) | \
        set(tuple(sorted(tuple(e) + ("O+",), key=str)) for f in FA for e in itertools.combinations(f, 2))
    cellB = set(tuple(sorted(f, key=str)) for f in FB) | \
        set(tuple(sorted(tuple(e) + ("O-",), key=str)) for f in FB for e in itertools.combinations(f, 2))
    both = cellA & cellB
    partition_ok = not both and all((c in cellA) ^ (c in cellB) for c in L.c[2])

    def dL(w2):
        """w ∈ Z₂(L_ε)（L.c[2] 坐标）↦ ∂w₊，w₊ ＝ w 落在 O₊∗C₊ 的 2-胞上的部分；返回 EI 坐标。"""
        bd = 0
        for i, c in enumerate(L.c[2]):
            if (w2 >> i) & 1 and c in cellA:
                for e in itertools.combinations(c, 2):
                    bd ^= 1 << L.i[1][tuple(sorted(e, key=str))]
        # 落回 I 的棱坐标
        out = 0
        for i in range(len(L.c[1])):
            if (bd >> i) & 1:
                e = tuple(sorted(L.c[1][i]))
                assert e in ei, f"∂_L 出界：{L.c[1][i]}"
                out |= 1 << ei[e]
        return out

    def jmap(zvec):
        return L.chain(2, [FK[i] for i in range(len(FK)) if (zvec >> i) & 1])

    same = all(dL(jmap(z)) == Phi(z) for z in ZKb)
    BL2 = L.bmat(3)
    rBL = rank(BL2)
    img_j = rank(BL2 + [jmap(z) for z in ZKb]) - rBL
    kerj = [z for z in ZKb if rank(BL2 + [jmap(z)]) == rBL]
    j_ker_is_B = (rank([z for z in Bvecs]) == 22
                  and all(rank(BL2 + [jmap(v)]) == rBL for v in Bvecs)
                  and E["dimZ"] - img_j == 22)
    m2 = partition_ok and same and img_j == E["b2L"] == 7 and j_ker_is_B
    log(f"M2 2-胞按侧划分无重叠 {partition_ok} · ∂_L∘j ＝ Φ 逐链 {same}"
        f" · im j_* {img_j} ＝ b₂(L_ε) {E['b2L']} · ker j_* ＝ B {j_ker_is_B}"
        f" —— {'PASS' if m2 else 'FAIL'}")

    # --- M3：8 条 3＋1 号胞闭链 ↦ 八面体 8 三角 ---
    def atype(S):
        c = Counter(sg[b][0] for b in S)
        return sum(1 for v in c.values() if v == 2)

    cells31 = [S for S in itertools.combinations(range(8), 4)
               if atype(S) == 0 and sorted(Counter(sg[b][1] for b in S).values()) == [1, 3]]
    tris = sorted({tuple(sorted(t)) for t in itertools.combinations(E["VI"], 3)
                   if all(tuple(sorted(e)) in ei for e in itertools.combinations(t, 2))})
    tri_cyc = {t: sum(1 << ei[tuple(sorted(e))] for e in itertools.combinations(t, 2)) for t in tris}
    pairs, bad = {}, []
    for S in cells31:
        C = Cx(set().union(*(FACES_OF[b] for b in S)))
        chosen = None
        for tag in kernel_basis([C.d2(f) for f in C.F]):
            v = sum(1 << fK[C.F[i]] for i in range(len(C.F)) if (tag >> i) & 1)
            if rank(Bvecs + [v]) > dimB:
                chosen = v
                break
        p = Phi(chosen)
        hit = [t for t, c in tri_cyc.items() if c == p]
        if len(hit) == 1:
            pairs[S] = hit[0]
        else:
            bad.append((S, bin(p).count("1")))
    acc = 0
    for v in pairs.values():
        acc ^= tri_cyc[v]
    m3 = (len(cells31) == 8 and len(tris) == 8 and len(pairs) == 8
          and len(set(pairs.values())) == 8 and acc == 0
          and rank([tri_cyc[v] for v in pairs.values()]) == 7)
    log(f"M3 3＋1 号胞 {len(cells31)} · I 中三角 {len(tris)} · 双射 {len(set(pairs.values()))}/8"
        f" · 8 像之和 {'＝ 0' if acc == 0 else '≠ 0'} · 秩 {rank([tri_cyc[v] for v in pairs.values()])}"
        f" · 非三角像 {bad} —— {'PASS' if m3 else 'FAIL'}")

    # --- M4：∂_L 在整个 H₂(L_ε) 上是同构 ---
    ZL = []
    for tag in kernel_basis(L.bmat(2)):
        ZL.append(sum(1 << i for i in range(len(L.c[2])) if (tag >> i) & 1))
    H2reps = reduce_by(ZL, BL2)
    cone_used = sum(1 for w in H2reps
                    if any((w >> i) & 1 and len(L.c[2][i]) == 3 and
                           any(isinstance(p, str) for p in L.c[2][i]) for i in range(len(L.c[2]))))
    dLim = [dL(w) for w in H2reps]
    m4 = len(H2reps) == 7 and rank(dLim) == 7
    log(f"M4 H₂(L_ε) 基 {len(H2reps)} 条（含锥胞者 {cone_used}）· ∂_L 像秩 {rank(dLim)} · 核 {len(H2reps) - rank(dLim)}"
        f" —— {'PASS' if m4 else 'FAIL'}")

    # ℤ 挠（只 ε 档）
    try:
        from sympy import Matrix, ZZ
        from sympy.matrices.normalforms import smith_normal_form
        rows, cols = L.c[2], L.c[3]
        M = Matrix.zeros(len(rows), len(cols))
        for j, c in enumerate(cols):
            for q, f in enumerate(itertools.combinations(c, len(c) - 1)):
                M[L.i[2][f], j] += (-1) ** (len(c) - 1 - q)
        S = smith_normal_form(M, domain=ZZ)
        tors = [abs(S[i, i]) for i in range(min(S.shape)) if abs(S[i, i]) > 1]
        log(f"  ℤ：H₂(L_ε) 挠 {tors or '无'}")
    except Exception as exc:
        log(f"  ℤ 挠未算：{type(exc).__name__}")

    # ================= M5 控制臂：全 35 种劈法 =================
    rows = []
    for A in itertools.combinations(range(8), 4):
        if 0 not in A:
            continue
        d = split_data(A)
        kind = ("ε" if len({sg[b][1] for b in A}) == 1
                else ("轴对" if len({sg[b][0] for b in A}) == 2 else "混合"))
        id1 = d["zoverB"] == d["kerdim"]
        id2 = d["b2L"] == d["b1I"]
        rows.append((kind, d["b1I"], d["zoverB"], d["b2L"], len(d["FI"]),
                     d["b1I"] - d["kerdim"], id1, id2))
    both_id = all(r[6] and r[7] for r in rows)
    eq = [r for r in rows if r[2] == r[3]]
    m5 = both_id and len(eq) == 1 and eq[0][0] == "ε"
    c = Counter(rows)
    for k, n in sorted(c.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        log(f"  ×{n:2d} {k[0]:3s} H₁(I) {k[1]:2d} · Z/B {k[2]:2d} · b₂(L) {k[3]:2d} · F(I) {k[4]:2d}"
            f" · rank→两侧 {k[5]:2d} · Z/B＝ker {k[6]} · b₂(L)＝H₁(I) {k[7]}"
            + ("  ← Z/B ＝ b₂(L)" if k[2] == k[3] else ""))
    log(f"M5 两条恒等式全 35 种成立 {both_id} · 取到 Z/B ＝ b₂(L) 的劈法 {len(eq)} 种"
        f"（{dict(Counter(r[0] for r in eq))}）—— {'PASS' if m5 else 'FAIL'}")
    # 断口（M5 FAIL 后补，非预注册）：等号条件是 rank→两侧 ＝ 0，与 F(I) ＝ 0 不是同一个条件
    eq0 = all(r[5] == 0 for r in eq) and all(r[5] > 0 for r in rows if r[2] != r[3])
    log(f"  断口：Z/B ＝ b₂(L) ⟺ rank[H₁(I)→H₁(C₊)⊕H₁(C₋)] ＝ 0，全 35 种逐一相符 {eq0}"
        f" · 取等号的 {len(eq)} 种里 F(I) ＝ 0 的只有 ε 这 1 种"
        f" ⟹ ε 的唯一性在**链层公式无选择**（F(I) ＝ 0，M6），不在数值重合（16/35 都重合）")

    # ================= M6 证伪臂：单删「无面」这道闸 =================
    def phi_pair(d):
        """给定劈法读数 d，返回 (链层是否恒同, 同调层是否恒同, 公共面数)。
        Φ↑ 公共面全归 ＋ 侧，Φ↓ 全归 − 侧。"""
        up = set(d["FA"])
        dn = set(d["FA"]) - set(d["FB"])
        eid = d["ei"]

        def phi(zvec, side):
            """同 Phi：先在 K 的棱坐标累加，再投影到 I。"""
            bd = 0
            for i in range(len(FK)):
                if (zvec >> i) & 1 and FK[i] in side:
                    bd ^= K.d2(FK[i])
            out = 0
            for i in range(len(K.E)):
                if (bd >> i) & 1:
                    e = K.E[i]
                    assert e in eid, f"Φ 出界：{e}"
                    out |= 1 << eid[e]
            return out

        B1I = [sum(1 << eid[tuple(sorted(e))] for e in itertools.combinations(f, 2))
               for f in d["FI"]]
        rB1 = rank(B1I)
        chain_same, homo_same = True, True
        for z in d["ZK"]:
            a, b = phi(z, up), phi(z, dn)
            if a != b:
                chain_same = False
                if rank(B1I + [a ^ b]) != rB1:      # 差不落在 B₁(I) 里 ⟹ 同调层也不同
                    homo_same = False
        return chain_same, homo_same, len(d["FI"])

    m6rows = []
    for A in itertools.combinations(range(8), 4):
        if 0 not in A:
            continue
        d = split_data(A)
        cs, hs, nF = phi_pair(d)
        m6rows.append((nF == 0, cs, hs, nF))
    eps_row = [r for r in m6rows if r[0]]
    faced = [r for r in m6rows if not r[0]]
    m6 = (len(eps_row) == 1 and eps_row[0][1] and len(faced) == 34
          and all(not r[1] for r in faced) and all(r[2] for r in m6rows))
    log(f"M6 证伪臂：ε 劈分（F(I)＝0）Φ↑＝Φ↓ 逐链 {eps_row[0][1] if eps_row else 'n/a'}"
        f" · F(I)>0 的 {len(faced)} 种里链层分家 {sum(1 for r in faced if not r[1])} 种"
        f"（公共面数 {sorted(set(r[3] for r in faced))}）"
        f" · 全部劈法同调层恒同 {all(r[2] for r in m6rows)} —— {'PASS' if m6 else 'FAIL'}")

    ok = rep and m1 and m2 and m3 and m4 and m5 and m6
    log(f"总判 : {'PASS' if ok else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


def _xor(vs):
    a = 0
    for v in vs:
        a ^= v
    return a


if __name__ == "__main__":
    main()
