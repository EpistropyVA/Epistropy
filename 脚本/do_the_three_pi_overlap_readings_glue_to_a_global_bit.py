"""
do_the_three_pi_overlap_readings_glue_to_a_global_bit.py

算什么：V「只能确认自己的局部位置（与背景空间适配即为确定），而无法确定全局位置，需要额外的观察者」的可数化。
        上游 does_the_sector_label_cost_a_bit_on_the_overlap.py 在 π#0 上得：重叠 I₀ ＝ r(Z)^＋ ∩ r(Z)^−（ℤ/4，256 元），
        线性读数约定 H₀ ＝ {h ∈ Hom(I₀,𝔽₂) : h(x) ∈ {γ₊(x), γ₋(x)}} ＝ {γ₊|_I, 0}，2 选 1。本脚本：
          (1) 对三个 π 转动 g_k（k ＝ 0,1,2，abc ＝ I）各算 I_k、γ±^k、H_k。
          (2) 全局方案 ＝ (h₀,h₁,h₂) ∈ H₀×H₁×H₂。相容性两档（由「读数须为类泛函」推出）：
                (a) 逐对：h_k ＝ h_l 于 I_k ∩ I_l（全局读数是 ∪I_k 上的一个函数）；
                (b) 线性：存在 Hom(I₀＋I₁＋I₂, 𝔽₂) 中一个 h 使 h|_{I_k} ＝ h_k（全局读数是和上的类泛函）。
              N_a、N_b ＝ 相容方案数，独立位 log₂N。(b) ⟹ (a)；(a) 不推 (b)（三子空间的和有非逐对关系）。
          (3) 对称作用：O_h 的 48 个带号坐标置换 σ，凡保复形面集者作为链自同构作用于方案集：
              (σ·h)_{τ(k)}(σ x) ＝ h_k(x)，τ ＝ σ 对三个 π 的共轭置换。另加 Aut(ℤ/4) ＝ {±1}。
              候选极性特征：det₃ · T±（两四面体对换，＝ 坐标号积）· C±（两同号类对换，按面集算）·
              ε₄（ℤ⁴ 核线号，四体对角 t_i 上诱导号）· sgn π₄（四轴置换宇称）。逐个对照哪个 σ 翻转方案。
          (4) 观察者：加新点锥（`W³ ⟦锚:新点锥两集合⟧` 的 A/B/C/ε 档）后同式重算 N。
        2-挠约化：I ⊂ R[2]¹²，记 x ＝ 2y（y ∈ 𝔽₂¹²）；S[2]（S 由生成元矩阵 Gm 给）＝
          span_𝔽₂{(Gm k̃)/2 : k ∈ ker(Gm mod 2)} ＋ span_𝔽₂{Gm 列 mod 2}。I_k ＝ (r(Z)[2])^{g_k}，γ±(x) ＝ [y ∉ S±[2]]。
        此约化与上游集合枚举（K 上三个 π）逐元对账。
辖域：R ＝ ℤ/4（𝔽₂ 对照）；三个 π 转动；复形 K（88 面）与 A/B/C/ε 四档锥。标号/定向同上游。ℤ/8 未测。
预注册（运行前写）：
  K  手算例：π#0、K、ℤ/4：|I₀| ＝ 256、|H₀| ＝ 2、γ₋|_I ≡ 0；且本脚本的 2-挠约化与上游集合枚举在三个 π 上
     I_k、γ±^k 逐元一致。FAIL ⟹ 读数器错，以下作废。
  R1 三个 π 同形（C₃ 循环三轴）：|I_k| ＝ 256、|H_k| ＝ 2、γ₋^k|_I ≡ 0（k ＝ 1,2）。FAIL 格：任一 π 不符。
  R2 （配对论证）g_l（l ≠ k）把 g_k 的 4 张固定面两两对换 ⟹ I_k ∩ I_l 上 γ₊^k ≡ 0 ⟹ 逐对全相容 ⟹ N_a ＝ 8。
     FAIL 格：某对交上 γ₊^k ≢ 0，或 N_a < 8。
  R3 N_b ＝ N_a。FAIL 格：N_b < N_a（三元关系 x₀＋x₁＋x₂ ＝ 0 上读数和非零 ⟹ 线性档另付约束）。不预测方向。
  R4 −I 在方案集上作用平凡（−I 与 g_k 交换、保 S±^k，I_k 上逐元固定）。FAIL 格：−I 移动某方案。
  R5 C 档（锥过整个 K）：S±^k ＝ B±^k ⟹ γ ≡ 0 ⟹ N ＝ 1。FAIL 格：N ≠ 1。
  C  证伪臂（预期 FAIL）：把 γ₊^k 换成「g_k 的 3 张固定面 ＋ g_{k+1} 的 1 张固定面」上的奇偶（破坏配对），
     逐对相容数必 < 8。若仍 ＝ 8 ⟹ 相容检查器无鉴别力，R2 作废。
事后读数（非预注册，运行后加）：G-不动方案数 N_G 与轨道。
不设的闸（字面 True）：Aut(ℤ/4) 在 I 上逐元平凡（I ⊂ 2-挠，−x ＝ x）—— 只报，不当证据。
"""
import io
import builtins
import runpy
import contextlib
import itertools
import time

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/do_the_three_pi_overlap_readings_glue_to_a_global_bit_results.txt"
_LOG = []
M = 4


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


_real_open, _real_bopen = io.open, builtins.open


def _guard_open(path, mode="r", *a, **k):
    if "w" in mode and str(path).startswith(BASE):
        return io.StringIO()
    return _real_open(path, mode, *a, **k)


io.open = builtins.open = _guard_open
try:
    with contextlib.redirect_stdout(io.StringIO()):
        UP = runpy.run_path(BASE + "/does_the_sector_label_cost_a_bit_on_the_overlap.py", run_name="up")
        U = UP["load_upstream"]()
finally:
    io.open, builtins.open = _real_open, _real_bopen

kernel_mod = U["kernel_mod"]
FACES0, HS0, EDGES0, PI0 = U["FACES"], U["HS"], U["EDGES"], U["PI"]
SPL = U["up"]
C_PLUS = {tuple(sorted(f)) for b in SPL["plus"] for f in SPL["FACES_OF"][b]}
C_MINUS = {tuple(sorted(f)) for b in SPL["minus"] for f in SPL["FACES_OF"][b]}
VERTS = sorted({v for f in FACES0 for v in f})
P8 = [v for v in VERTS if all(v)]
TPLUS = {v for v in P8 if v[0] * v[1] * v[2] > 0}
AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


# ---------------- 𝔽₂ 位向量工具 ----------------
def rank_basis(vs):
    piv = {}
    for v in vs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    return piv


def reduce(v, piv):
    while v:
        h = v.bit_length() - 1
        if h in piv:
            v ^= piv[h]
        else:
            return v
    return 0


def span_elems(piv):
    out = [0]
    for b in piv.values():
        out += [x ^ b for x in out]
    return out


def tobits(vec):
    return sum(1 << i for i, c in enumerate(vec) if c % 2)


def ker_f2(cols, n):
    """cols：n 个列向量（位掩码，行空间 12 维）；返回 ker ⊂ 𝔽₂^n 的基（位掩码在 n 上）。"""
    piv = {}
    out = []
    for j, c in enumerate(cols):
        v, tag = c, 1 << j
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


def two_torsion(gens):
    """gens ⊂ (ℤ/4)^12（列表）；返回 ⟨gens⟩[2] 在 y-坐标（x ＝ 2y）下的 𝔽₂ 基 piv。"""
    n = len(gens)
    cols = [tobits(g) for g in gens]
    vs = list(cols)  # 2·⟨gens⟩
    for k in ker_f2(cols, n):
        s = [0] * 12
        for j in range(n):
            if k >> j & 1:
                s = [(a + b) % M for a, b in zip(s, gens[j])]
        assert all(c % 2 == 0 for c in s)
        vs.append(tobits([c // 2 for c in s]))
    return rank_basis(vs)


# ---------------- 复形与群作用 ----------------
def sort_sign(q):
    s = sorted(q)
    inv = sum(1 for x, y in itertools.combinations(range(len(q)), 2) if q[x] > q[y])
    return tuple(s), (-1 if inv % 2 else 1)


class Complex:
    def __init__(self, tier):
        self.tier = tier
        V = [v + (0,) for v in VERTS]
        faces = [tuple(v + (0,) for v in f) for f in FACES0]  # 前 88 个与上游同序
        self.cone_of = {}
        edges_K = [tuple(v + (0,) for v in e) for e in EDGES0]
        cone_bases = []
        if tier == "A":
            cone_bases = [((0, 0, 0, 1), [], [p + (0,) for p in P8])]
        elif tier == "B":
            Pset = set(P8)
            cone_bases = [((0, 0, 0, 1), [e for e in EDGES0 if e[0] in Pset and e[1] in Pset], [p + (0,) for p in P8])]
        elif tier == "C":
            cone_bases = [((0, 0, 0, 1), list(EDGES0), V)]
        elif tier == "eps":
            for O, CF in (((0, 0, 0, 1), C_PLUS), ((0, 0, 0, 2), C_MINUS)):
                es = sorted({tuple(sorted((f[i], f[j]))) for f in CF for i, j in ((0, 1), (0, 2), (1, 2))})
                vs = sorted({p for f in CF for p in f})
                cone_bases.append((O, es, [p + (0,) for p in vs]))
        cone_edges = []
        for O, es, vs in cone_bases:
            for e in es:
                faces.append(tuple(sorted((O,) + tuple(p + (0,) for p in e))))
            for v in vs:
                cone_edges.append(tuple(sorted((O, v))))
        self.faces = faces
        self.fi = {f: i for i, f in enumerate(faces)}
        assert len(self.fi) == len(faces)
        self.edges = sorted(set(edges_K) | set(cone_edges))
        ei = {e: i for i, e in enumerate(self.edges)}
        self.NF = len(faces)
        self.BD = [[0] * self.NF for _ in self.edges]
        for j, (a, b, c) in enumerate(faces):
            self.BD[ei[(b, c)]][j] += 1
            self.BD[ei[(a, c)]][j] -= 1
            self.BD[ei[(a, b)]][j] += 1
        self.HS = list(HS0)
        self.Os = [O for O, _, _ in cone_bases]

    def vmap(self, perm, signs, swapC):
        def f(p):
            if p[3] == 0:
                return tuple(signs[i] * p[perm[i]] for i in range(3)) + (0,)
            if self.tier == "eps" and swapC:
                return (0, 0, 0, 3 - p[3])
            return p
        return f

    def signed_perm(self, perm, signs, swapC):
        mv = self.vmap(perm, signs, swapC)
        img, sg = [], []
        for f in self.faces:
            s, sgn = sort_sign([mv(p) for p in f])
            if s not in self.fi:
                return None
            img.append(self.fi[s])
            sg.append(sgn)
        return img, sg


def swaps_C(perm, signs):
    mv = lambda p: tuple(signs[i] * p[perm[i]] for i in range(3))
    im = {tuple(sorted(mv(p) for p in f)) for f in C_PLUS}
    if im == C_PLUS:
        return False
    if im == C_MINUS:
        return True
    return None


def gmat(X, gp, eps):
    img, sg = gp
    G1 = [[0] * X.NF for _ in range(X.NF)]
    for j in range(X.NF):
        G1[img[j]][j] += eps * sg[j]
        G1[j][j] -= 1
    return G1


def readings(X, gp, m=M):
    """返回 (I 元素列表[y 位掩码], γ₊ dict, γ₋ dict, 附加信息)。"""
    restrict = lambda z: [z[j] % m for j in X.HS]
    Z = [restrict(z) for z in kernel_mod(X.BD, X.NF, m)]
    out = {}
    if m == M:
        RZ2 = two_torsion(Z)
        Spm = {}
        for eps in (1, -1):
            Ze = [restrict(z) for z in kernel_mod(X.BD + gmat(X, gp, eps), X.NF, m)]
            Spm[eps] = two_torsion(Ze)
        img, _ = gp
        hpos = {j: X.HS.index(img[j]) for j in X.HS}
        perm12 = [hpos[X.HS[i]] for i in range(12)]
        gy = lambda y: sum(1 << perm12[i] for i in range(12) if y >> i & 1)
        I = [y for y in span_elems(RZ2) if gy(y) == y]
        gp_ = {y: int(reduce(y, Spm[1]) != 0) for y in I}
        gm_ = {y: int(reduce(y, Spm[-1]) != 0) for y in I}
        return I, gp_, gm_
    # m ＝ 2：B₊ ＝ B₋，I ＝ B，γ₊ ＝ γ₋（对照）
    RZ = rank_basis([tobits(z) for z in Z])
    img, _ = gp
    perm12 = [X.HS.index(img[j]) for j in X.HS]
    gy = lambda y: sum(1 << perm12[i] for i in range(12) if y >> i & 1)
    Ze = [restrict(z) for z in kernel_mod(X.BD + gmat(X, gp, 1), X.NF, m)]
    Sp = rank_basis([tobits(z) for z in Ze])
    I = [y for y in span_elems(RZ) if gy(y) == y]
    g = {y: int(reduce(y, Sp) != 0) for y in I}
    return I, g, dict(g)


def H_of(I, gp_, gm_):
    """Hom(I,𝔽₂) 中满足 h(y) ∈ {γ₊,γ₋} 者；h 以 dict 表示。"""
    piv = rank_basis(I)
    basis = list(piv.values())
    d = len(basis)
    # 坐标：对每个 y 记录在 basis 下的组合
    coords = {}
    for c in range(1 << d):
        y = 0
        for i in range(d):
            if c >> i & 1:
                y ^= basis[i]
        coords[y] = c
    good = []
    for hv in range(1 << d):
        ok = True
        for y in I:
            v = bin(coords[y] & hv).count("1") & 1
            if v != gp_[y] and v != gm_[y]:
                ok = False
                break
        if ok:
            good.append({y: bin(coords[y] & hv).count("1") & 1 for y in I})
    return d, good


def name_h(h, gp_, gm_):
    tags = []
    if all(h[y] == gp_[y] for y in h):
        tags.append("γ₊")
    if all(h[y] == gm_[y] for y in h):
        tags.append("γ₋")
    if all(v == 0 for v in h.values()):
        tags.append("0")
    return "＝".join(tags) if tags else "其他"


def glue(Is, Hs):
    """返回 (逐对相容方案列表, 线性相容方案列表)。"""
    sets = [set(I) for I in Is]
    schemes = list(itertools.product(*[range(len(H)) for H in Hs]))
    pair_ok, lin_ok = [], []
    for s in schemes:
        hs = [Hs[k][s[k]] for k in range(3)]
        ok = all(hs[k][y] == hs[l][y] for k, l in ((0, 1), (0, 2), (1, 2)) for y in sets[k] & sets[l])
        if ok:
            pair_ok.append(s)
        # 线性：解 u ∈ 𝔽₂¹²，u·y ＝ h_k(y)，对各 I_k 的基
        eqs = []
        for k in range(3):
            for y in rank_basis(Is[k]).values():
                eqs.append((y, hs[k][y]))
        piv = {}
        consistent = True
        for y, b in eqs:
            v, t = y, b
            while v:
                h = v.bit_length() - 1
                if h in piv:
                    pv, pb = piv[h]
                    v ^= pv
                    t ^= pb
                else:
                    piv[h] = (v, t)
                    break
            if not v and t:
                consistent = False
                break
        if consistent:
            lin_ok.append(s)
    return schemes, pair_ok, lin_ok


def pi_conj_index(perm, signs):
    """σ g_k σ⁻¹ 是哪个 π（π 为对角号矩阵，共轭只按 perm 置换对角）。"""
    diag = [tuple(s) for s in itertools.product((1, -1), repeat=3) if s.count(-1) == 2]
    out = []
    for d in diag:
        # σ: p ↦ (signs[i] p[perm[i]])；σ d σ⁻¹ 的对角元：位置 i 取 d[perm[i]]
        nd = tuple(d[perm[i]] for i in range(3))
        out.append(diag.index(nd))
    return out


def chars(perm, signs):
    sgn3 = 1
    for x, y in itertools.combinations(range(3), 2):
        if perm[x] > perm[y]:
            sgn3 = -sgn3
    det3 = sgn3 * signs[0] * signs[1] * signs[2]
    mv = lambda p: tuple(signs[i] * p[perm[i]] for i in range(3))
    im = [mv(t) for t in AX]
    p4, e4 = [], set()
    for v in im:
        for j, t in enumerate(AX):
            if v == t:
                p4.append(j); e4.add(1)
            elif v == tuple(-c for c in t):
                p4.append(j); e4.add(-1)
    eps4 = e4.pop() if len(e4) == 1 else 0
    sgn4 = 1
    for x, y in itertools.combinations(range(4), 2):
        if p4[x] > p4[y]:
            sgn4 = -sgn4
    Tswap = -1 if mv((1, 1, 1)) not in TPLUS else 1
    sc = swaps_C(perm, signs)
    Cswap = None if sc is None else (-1 if sc else 1)
    return dict(det3=det3, T=Tswap, C=Cswap, eps4=eps4, sgnpi4=sgn4)


def analyse(tier, m=M, verbose=True):
    t0 = time.time()
    X = Complex(tier)
    PIx = [X.signed_perm((0, 1, 2), s, False) for s in itertools.product((1, -1), repeat=3) if s.count(-1) == 2]
    assert all(p is not None for p in PIx)
    R = []
    for k in range(3):
        I, gp_, gm_ = readings(X, PIx[k], m)
        d, H = H_of(I, gp_, gm_)
        R.append(dict(I=I, gp=gp_, gm=gm_, d=d, H=H))
    Is = [r["I"] for r in R]
    Hs = [r["H"] for r in R]
    schemes, pair_ok, lin_ok = glue(Is, Hs)
    info = dict(X=X, PIx=PIx, R=R, schemes=schemes, pair_ok=pair_ok, lin_ok=lin_ok, t=time.time() - t0)
    return info


def describe(tag, info):
    R = info["R"]
    log(f"\n[{tag}] 面数 {info['X'].NF} · 用时 {info['t']:.1f}s")
    for k, r in enumerate(R):
        names = [name_h(h, r["gp"], r["gm"]) for h in r["H"]]
        log(f"  π#{k}：|I| {len(r['I'])}（dim {r['d']}）· I 上 γ₊＝1 {sum(r['gp'].values())} · γ₋＝1 {sum(r['gm'].values())} · |H| {len(r['H'])} ＝ {names}")
    sets = [set(r["I"]) for r in R]
    for k, l in ((0, 1), (0, 2), (1, 2)):
        J = sets[k] & sets[l]
        log(f"  I{k}∩I{l}：|·| {len(J)} · γ₊^{k}＝1 {sum(R[k]['gp'][y] for y in J)} · γ₊^{l}＝1 {sum(R[l]['gp'][y] for y in J)} · γ₋ 非零 {sum(R[k]['gm'][y] + R[l]['gm'][y] for y in J)}")
    J3 = sets[0] & sets[1] & sets[2]
    Sum = rank_basis([y for I in (R[0]["I"], R[1]["I"], R[2]["I"]) for y in rank_basis(I).values()])
    dims = [r["d"] for r in R]
    log(f"  I0∩I1∩I2：{len(J3)} · dim(I0＋I1＋I2) {len(Sum)} · Σdim {sum(dims)}")
    na, nb = len(info["pair_ok"]), len(info["lin_ok"])
    lg = lambda n: (n.bit_length() - 1) if n and n & (n - 1) == 0 else f"log₂{n}"
    log(f"  方案 {len(info['schemes'])} · N_a（逐对）{na} ⟹ {lg(na)} 位 · N_b（线性）{nb} ⟹ {lg(nb)} 位")
    nm = lambda s: "(" + ",".join(name_h(R[k]["H"][s[k]], R[k]["gp"], R[k]["gm"]) for k in range(3)) + ")"
    if nb < len(info["schemes"]):
        log(f"  线性相容者：{[nm(s) for s in info['lin_ok']]}")
    if na < len(info["schemes"]):
        log(f"  逐对相容者：{[nm(s) for s in info['pair_ok']]}")
    return na, nb


def sym_action(info, Ok):
    """O_h 48 元 × Aut(ℤ/4)：在相容方案集 Ok 上的作用。返回行列表。"""
    X, R = info["X"], info["R"]
    rows = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            ch = chars(perm, signs)
            swapC = ch["C"] == -1
            sp = X.signed_perm(perm, signs, swapC)
            if sp is None:
                rows.append((perm, signs, ch, None))
                continue
            img, _ = sp
            hs_pos = {j: X.HS.index(img[j]) for j in X.HS}
            if any(img[j] not in X.HS for j in X.HS):
                rows.append((perm, signs, ch, "HS 不保"))
                continue
            p12 = [hs_pos[X.HS[i]] for i in range(12)]
            sy = lambda y: sum(1 << p12[i] for i in range(12) if y >> i & 1)
            tau = pi_conj_index(perm, signs)
            moved = 0
            mp = {}
            for s in Ok:
                new = [None] * 3
                for k in range(3):
                    h = R[k]["H"][s[k]]
                    tk = tau[k]
                    hn = {sy(y): v for y, v in h.items()}
                    if set(hn) != set(R[tk]["I"]):
                        new = None
                        break
                    idx = [i for i, H2 in enumerate(R[tk]["H"]) if H2 == hn]
                    if len(idx) != 1:
                        new = None
                        break
                    new[tk] = idx[0]
                if new is None:
                    mp[s] = None
                    moved = None
                    break
                mp[s] = tuple(new)
                if tuple(new) != s:
                    moved += 1
            rows.append((perm, signs, ch, (tau, moved, mp)))
    return rows


def main():
    t0 = time.time()
    # ---------- K 校准：上游集合枚举 vs 本脚本 2-挠约化 ----------
    infoK = analyse("K")
    calib = True
    up_rows = []
    for k in range(3):
        Bp, Sp = UP["sectors"](U, PI0[k], 1, M)
        Bm, Sm = UP["sectors"](U, PI0[k], -1, M)
        I = Bp & Bm
        Iy = {sum(1 << i for i, c in enumerate(x) if c == 2): x for x in I}
        r = infoK["R"][k]
        same_I = set(Iy) == set(r["I"])
        same_g = same_I and all(int(Iy[y] not in Sp) == r["gp"][y] and int(Iy[y] not in Sm) == r["gm"][y] for y in Iy)
        _, Hup, _ = UP["count_H"](I, {x: int(x not in Sp) for x in I}, {x: int(x not in Sm) for x in I}, M)
        up_rows.append((k, len(I), same_I, same_g, len(Hup)))
        calib &= same_I and same_g and len(Hup) == len(r["H"])
    r0 = infoK["R"][0]
    K0 = len(r0["I"]) == 256 and len(r0["H"]) == 2 and sum(r0["gm"].values()) == 0
    log(f"K 手算例 π#0：|I₀| {len(r0['I'])} · |H₀| {len(r0['H'])} · γ₋|_I 非零 {sum(r0['gm'].values())} —— {'PASS' if K0 else 'FAIL'}")
    for k, nI, sI, sg, nH in up_rows:
        log(f"  对账 π#{k}：上游 |I| {nI} · I 逐元一致 {sI} · γ± 逐元一致 {sg} · 上游 |H| {nH}")
    log(f"  对账 —— {'PASS' if calib else 'FAIL'}")
    na, nb = describe("K · ℤ/4", infoK)
    R = infoK["R"]
    R1 = all(len(R[k]["I"]) == 256 and len(R[k]["H"]) == 2 and sum(R[k]["gm"].values()) == 0 for k in range(3))
    sets = [set(r["I"]) for r in R]
    R2 = all(R[k]["gp"][y] == 0 for k in range(3) for l in range(3) if l != k for y in sets[k] & sets[l]) and na == 8

    # 配对结构：g_l 在 g_k 的 4 张固定面上的作用
    X = infoK["X"]
    for k in range(3):
        img_k, _ = infoK["PIx"][k]
        fx = [j for j in X.HS if img_k[j] == j]
        for l in range(3):
            if l == k:
                continue
            img_l, _ = infoK["PIx"][l]
            cyc = sorted({tuple(sorted((X.HS.index(j), X.HS.index(img_l[j])))) for j in fx})
            log(f"  g_{l} 在 g_{k} 的固定面 {[X.HS.index(j) for j in fx]} 上：{cyc}")

    # ---------- C 证伪臂 ----------
    fixed = []
    for k in range(3):
        img_k, _ = infoK["PIx"][k]
        fixed.append([X.HS.index(j) for j in X.HS if img_k[j] == j])
    fakeH = []
    for k in range(3):
        faces = fixed[k][:3] + [fixed[(k + 1) % 3][0]]
        mask = sum(1 << i for i in faces)
        I = R[k]["I"]
        h = {y: bin(y & mask).count("1") & 1 for y in I}
        fakeH.append([{y: 0 for y in I}, h])
    _, fpair, flin = glue([r["I"] for r in R], fakeH)
    Cnull = len(fpair) == 8
    log(f"\nC 证伪臂：H_k ← {{0, 破配对奇偶}}，逐对相容 {len(fpair)}/8 · 线性 {len(flin)}/8 —— {'PASS（无鉴别力！）' if Cnull else 'FAIL（预期）'}")

    # ---------- 𝔽₂ 对照 ----------
    infoK2 = analyse("K", m=2)
    describe("K · 𝔽₂ 对照", infoK2)

    # ---------- 对称作用 ----------
    Ok = infoK["lin_ok"]
    rows = sym_action(infoK, Ok)
    log(f"\n对称作用（K · ℤ/4，作用于线性相容方案 {len(Ok)} 个）：")
    log("  perm signs | det₃ T± C± ε₄ sgnπ₄ | 保复形 | τ(π 共轭) | 移动方案数")
    nonpres = 0
    R4 = None
    flip_profile = {}
    for perm, signs, ch, act in rows:
        cs = f"{ch['det3']:+d} {ch['T']:+d} {ch['C'] if ch['C'] is None else format(ch['C'], '+d')} {ch['eps4']:+d} {ch['sgnpi4']:+d}"
        if act is None or isinstance(act, str):
            nonpres += 1
            continue
        tau, moved, mp = act
        if perm == (0, 1, 2) and signs == (-1, -1, -1):
            R4 = moved == 0
        flip_profile[(perm, signs)] = (ch, tau, moved)
        log(f"  {perm} {signs} | {cs} | 是 | {tau} | {moved}")
    log(f"  不保复形面集的元：{nonpres}/48（不作用）")
    # 哪些特征与「移动方案」吻合
    for key in ("det3", "T", "C", "eps4", "sgnpi4"):
        agree = sum(1 for ch, tau, moved in flip_profile.values() if (ch[key] == -1) == (moved > 0))
        log(f"  特征 {key}：「＝ −1 ⟺ 移动方案」{agree}/{len(flip_profile)}")
    trivial_tau = [(ch, moved) for ch, tau, moved in flip_profile.values() if tau == [0, 1, 2]]
    log(f"  τ 平凡（只变号）的元 {len(trivial_tau)} 个，其中移动方案的 {sum(1 for _, m_ in trivial_tau if m_)} 个")
    log("  Aut(ℤ/4) ＝ −1：I 上逐元平凡（字面 True，I ⊂ 2-挠）⟹ 不移动任何方案")
    # 事后（非预注册）：G-不动方案（全局约定不许挑出个别 π）
    nm = lambda s: "(" + ",".join(name_h(R[k]["H"][s[k]], R[k]["gp"], R[k]["gm"]) for k in range(3)) + ")"
    acts = [r[3] for r in rows if r[3] is not None and not isinstance(r[3], str)]
    fixedG = [s for s in Ok if all(a[2][s] == s for a in acts)]
    orbits, seen = [], set()
    for s in Ok:
        if s in seen:
            continue
        orb = {a[2][s] for a in acts} | {s}
        seen |= orb
        orbits.append(sorted(orb))
    log(f"  事后（非预注册）：G-不动方案 N_G ＝ {len(fixedG)}：{[nm(s) for s in fixedG]} · 轨道长 {[len(o) for o in orbits]}")

    # ---------- 观察者：锥档 ----------
    tiers = {}
    for t in ("A", "B", "eps", "C"):
        info = analyse(t)
        tiers[t] = describe(f"锥 {t} 档 · ℤ/4", info)
        if t != "C":
            rows_t = sym_action(info, info["lin_ok"])
            mi = [r for r in rows_t if r[0] == (0, 1, 2) and r[1] == (-1, -1, -1)][0]
            act = mi[3]
            log(f"  −I（C±对换 {mi[2]['C']}）：{'不保复形' if act is None or isinstance(act, str) else f'移动方案 {act[1]}'}")
    R5 = tiers["C"] == (1, 1)

    log("\n—— 预注册判定 ——")
    verdicts = [
        ("K 手算例 ＋ 两实现对账", K0 and calib),
        ("R1 三个 π 同形（256 / 2 / γ₋≡0）", R1),
        ("R2 交上 γ₊ ≡ 0 且 N_a ＝ 8", R2),
        ("R3 N_b ＝ N_a", nb == na),
        ("R4 −I 作用平凡", bool(R4)),
        ("R5 C 档 N ＝ 1", R5),
        ("C 证伪臂 逐对仍 8（预期 FAIL）", Cnull),
    ]
    for name, v in verdicts:
        log(f"{name} : {'PASS' if v else 'FAIL'}")
    log(f"\n用时 {time.time() - t0:.1f}s")
    _real_open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
