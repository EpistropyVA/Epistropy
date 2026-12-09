"""
what_gives_the_cells_seven_four_zero.py

算什么：16-胞体的 16 个胞（每轴取一端的 4 份拷贝）上「累计内容」c(S) ＝ dim Z₂(∪_{b∈S} K_b) − |S|
        （K_b ＝ 拷贝 b 的 14 面环面复形；定义取自 `does_the_joint_content_sit_on_cells_of_the_16_cell.py`
        第 156、174 行：dim Z₂ − 4）按 |h| ＝ 4／2／0 为 7／4／0。本脚本问：哪个量给出 7／4／0。
        两条线：
        (一) 候选不变量表：G-轨道长 · 稳定子阶 · 同号三角形数 t₃ · 同号对数 s₂ · 投影体积 6V ·
             并集的 (χ, b₁) · 交复形的同调 · 神经（nerve）的 H₂ · Mayer–Vietoris 谱序列 E² 各格。
        (二) Mayer–Vietoris 谱序列（覆盖 {K_b}，𝔽₂）：E¹_{p,q} ＝ ⊕_{|I|＝p+1} H_q(K_I)，K_I ＝ 交复形。
             只用交复形与包含诱导映射（不碰并集）算 E²_{1,1}、E²_{2,0}、E²_{0,2}，再与并集的真实 dim Z₂ 对。
辖域：典范标号、正规基；面集取自 `does_the_handshake_live_in_no_single_copy.py`（88 面，组合边界，𝔽₂）；
      拷贝 → 轴端用 Z 约定（与 E 约定差中心反演，胞集合与 |h| 不变）；G ＝ O_h 中保 88 面的带符号置换；
      全部 255 个非空拷贝子集。
复现闸：16 胞上 c 按 |h| ＝ 4／2／0 为 7／4／0；全 8 份 dim Z₂ ＝ 29。
预注册（运行前写）：
  H1（结构）G 在 16 个胞上的轨道恰为 |h| 三层（长 2／8／6）。成立 ⟹ 任何 G-不变的胞函数都只依赖 |h|，
     「内容与投影体积都只依赖 |h|」是 G-不变性的推论，不需要共同的因；7 : 4 与 2 : 1 不成比例也无须解释。
     FAIL 格：某一 |h| 层裂成 ≥2 条 G-轨道（那时「只依赖 |h|」才是非平凡读数）。
  H2（检验，样本外）E² 在总次数 2 退化且 E²_{0,2} ＝ |S|（环面类全部单射），即对全部 255 个 S：
       c(S) ＝ dim E²_{1,1}(S) ＋ dim E²_{2,0}(S)。
     在三类胞上预言分解 (E²_{1,1}, E²_{2,0}) ＝ 同号 (7,0) · 3＋1 (3,1) · 2＋2 (0,0)。
     E²_{2,0} 在胞上 ＝ 神经的 H₂：3＋1 胞四份两两相交、三三相交而四重交为空 ⟹ 神经 ＝ ∂Δ³ ＝ S²。
     FAIL 格：(a) 任一 S 上等式不成立（最可能在大 S，d² : E²_{2,1} → E²_{0,2} 或 E²_{3,0} → E²_{1,1} 非零）；
              (b) 3＋1 胞 E²_{2,0} ≠ 1；(c) 同号胞 E²_{1,1} ≠ 7。
  H3（读数）E²_{1,1} 的来源：同号对的交复形（预期 5 点 10 边 2 面，b₁ ＝ 4）、同号三元组的交（K₄ 图，b₁ ＝ 3）。
证伪臂：把覆盖换成「位掩码对照」指派下的 16 个伪胞（同脚本 ASSIGN 第三项），H1 预期 FAIL 或层值不再单值；
        H2 的等式不依赖指派（它对全部 255 个子集成立与否和胞的划分无关）——故 H2 的证伪臂是 (a) 格本身。
"""
import io
import itertools
import contextlib
from collections import Counter

import numpy as np
import galois

GF = galois.GF2
BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/does_the_handshake_live_in_no_single_copy.py"
OUT = BASE + "/what_gives_the_cells_seven_four_zero_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


src = io.open(SRC, encoding="utf-8").read()
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:src.index("for k in range(2, 9):")], SRC, "exec"), g)
FACES_OF, cycles = g["FACES_OF"], g["cycles"]
lab, loc_B = g["ns"]["lab"], g["ns"]["loc_B"]
ALLF = set(g["ALL"])
ZERO = next(x for x in range(8) if lab[x] == (0, 0, 0))
AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def vertex_of(d):
    for i, t in enumerate(AX):
        if tuple(d) == t:
            return (i, +1)
        if tuple(-x for x in d) == t:
            return (i, -1)
    raise ValueError(d)


ASSIGN = {
    "Z": {b: vertex_of(loc_B(b, ZERO)[1:]) for b in range(8)},
    "位掩码对照": {b: vertex_of(tuple(1 - 2 * ((b >> i) & 1) for i in range(3))) for b in range(8)},
}
A = ASSIGN["Z"]


def cells_of(asg):
    return [S for S in itertools.combinations(range(8), 4) if len({asg[b][0] for b in S}) == 4]


def h_of(S, asg):
    return sum(asg[b][1] for b in S)


# ---------- 单纯复形工具（𝔽₂）----------
def simplices(faces):
    F = {frozenset(f) for f in faces}
    E = {frozenset(e) for f in F for e in itertools.combinations(sorted(f), 2)}
    V = {frozenset([p]) for f in F for p in f}
    return [sorted(V, key=sorted), sorted(E, key=sorted), sorted(F, key=sorted)]


SIMP = [simplices(FACES_OF[b]) for b in range(8)]


def inter(I):
    """交复形 K_I（各维单形集的交）。"""
    return [sorted(set.intersection(*(set(SIMP[b][q]) for b in I)), key=sorted) for q in range(3)]


def bd(Cq, Cqm1):
    idx = {s: i for i, s in enumerate(Cqm1)}
    D = np.zeros((len(Cqm1), len(Cq)), dtype=np.uint8)
    for j, s in enumerate(Cq):
        for t in itertools.combinations(sorted(s), len(s) - 1):
            D[idx[frozenset(t)], j] ^= 1
    return D


def rank(M):
    if M.size == 0 or 0 in M.shape:
        return 0
    return int(np.linalg.matrix_rank(GF(M % 2)))


def nullspace(M, ncols):
    if ncols == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    if M.shape[0] == 0:
        return np.eye(ncols, dtype=np.uint8)
    return np.array(GF(M % 2).null_space(), dtype=np.uint8)


class Hom:
    """K 的 H_q（𝔽₂）：代表元与「链 → H 坐标」的投影。"""

    def __init__(self, K):
        self.K = K
        self.reps, self.coord = [], []
        for q in range(3):
            Cq = K[q]
            n = len(Cq)
            Dq = bd(Cq, K[q - 1]) if q > 0 else np.zeros((0, n), dtype=np.uint8)
            Z = nullspace(Dq, n)  # 行 ＝ 闭链
            if q < 2 and len(K[q + 1]):
                Bm = bd(K[q + 1], Cq).T  # 行 ＝ 边缘
            else:
                Bm = np.zeros((0, n), dtype=np.uint8)
            rb = rank(Bm)
            # 从 Z 中挑出补 B 的代表元
            reps = []
            cur = Bm.copy() if Bm.size else np.zeros((0, n), dtype=np.uint8)
            r = rb
            for z in Z:
                trial = np.vstack([cur, z[None, :]]) if cur.size else z[None, :]
                rt = rank(trial)
                if rt > r:
                    cur, r = trial, rt
                    reps.append(z)
            reps = np.array(reps, dtype=np.uint8).reshape(len(reps), n)
            self.reps.append(reps)
            # 投影：解 [B 的基 ; reps] 的线性组合
            if rb:
                Bb = np.array(GF(Bm % 2).row_space(), dtype=np.uint8)
            else:
                Bb = np.zeros((0, n), dtype=np.uint8)
            self.coord.append((Bb, reps))

    def dim(self, q):
        return self.reps[q].shape[0]

    def project(self, q, chain):
        """chain 为 K[q] 上的 0/1 向量（须为闭链）；返回 H_q 坐标。"""
        Bb, reps = self.coord[q]
        k = reps.shape[0]
        if k == 0:
            return np.zeros(0, dtype=np.uint8)
        M = np.vstack([Bb, reps]) if Bb.size else reps
        # 解 M^T y ＝ chain
        sol = solve(M.T, chain)
        return sol[Bb.shape[0]:]


def solve(Mt, b):
    """𝔽₂ 上解 Mt y ＝ b（Mt 列满秩假定）。"""
    A_ = GF(np.concatenate([Mt % 2, b.reshape(-1, 1) % 2], axis=1))
    R = np.array(A_.row_reduce(), dtype=np.uint8)
    ncol = Mt.shape[1]
    y = np.zeros(ncol, dtype=np.uint8)
    for row in R:
        nz = np.nonzero(row[:ncol])[0]
        if len(nz) == 0:
            assert row[ncol] == 0, "不在张成内"
            continue
        y[nz[0]] = row[ncol]
    return y


HOM = {}


def hom(I):
    I = tuple(sorted(I))
    if I not in HOM:
        HOM[I] = Hom(inter(I))
    return HOM[I]


def incl_map(I, J, q):
    """J ⊂ I：H_q(K_I) → H_q(K_J) 的矩阵（行 ＝ H(K_J) 坐标，列 ＝ H(K_I) 基）。"""
    hI, hJ = hom(I), hom(J)
    nI, nJ = hI.dim(q), hJ.dim(q)
    M = np.zeros((nJ, nI), dtype=np.uint8)
    if nI == 0 or nJ == 0:
        return M
    idxJ = {s: i for i, s in enumerate(hJ.K[q])}
    for c, rep in enumerate(hI.reps[q]):
        v = np.zeros(len(hJ.K[q]), dtype=np.uint8)
        for j, bit in enumerate(rep):
            if bit:
                v[idxJ[hI.K[q][j]]] ^= 1
        M[:, c] = hJ.project(q, v)
    return M


def cech(S, p, q):
    """d¹ : E¹_{p,q} → E¹_{p−1,q}。返回 (矩阵, 源维, 靶维)。"""
    src_ = [I for I in itertools.combinations(S, p + 1)]
    tgt = [J for J in itertools.combinations(S, p)] if p >= 1 else []
    so = {}
    off = 0
    for I in src_:
        so[I] = off
        off += hom(I).dim(q)
    ns_ = off
    to = {}
    off = 0
    for J in tgt:
        to[J] = off
        off += hom(J).dim(q)
    nt = off
    M = np.zeros((nt, ns_), dtype=np.uint8)
    for I in src_:
        if p == 0 or hom(I).dim(q) == 0:
            continue
        for J in itertools.combinations(I, p):
            if hom(J).dim(q) == 0:
                continue
            blk = incl_map(I, J, q)
            M[to[J]:to[J] + blk.shape[0], so[I]:so[I] + blk.shape[1]] ^= blk
    return M, ns_, nt


def E2(S, p, q):
    M_out, n, _ = cech(S, p, q)
    ker = n - rank(M_out) if p >= 1 else n
    if p + 1 <= len(S) - 1:
        M_in, _, _ = cech(S, p + 1, q)
        im = rank(M_in)
    else:
        im = 0
    return ker - im


def dimZ(S):
    return cycles(set().union(*(FACES_OF[b] for b in S)))[1].shape[0]


def union_betti(S):
    K = simplices(set().union(*(FACES_OF[b] for b in S)))
    d1, d2 = bd(K[1], K[0]), bd(K[2], K[1])
    r1, r2 = rank(d1), rank(d2)
    return len(K[0]) - r1, len(K[1]) - r1 - r2, len(K[2]) - r2, len(K[0]) - len(K[1]) + len(K[2])


# ---------- G ----------
G = []
for perm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        f = lambda p, perm=perm, sg=sg: tuple(sg[i] * p[perm[i]] for i in range(3))
        img = {frozenset(f(p) for p in face) for face in ALLF}
        if img == ALLF:
            act = {}
            for b in range(8):
                fb = {frozenset(f(p) for p in face) for face in FACES_OF[b]}
                act[b] = next(c for c in range(8) if fb == FACES_OF[c])
            G.append(act)
log(f"|G| ＝ {len(G)}（预期 24）")


def orbits(objs, act_on):
    objs = set(objs)
    out = []
    while objs:
        o = objs.pop()
        orb = {act_on(gg, o) for gg in G}
        objs -= orb
        out.append(orb)
    return out


cell_act = lambda gg, S: tuple(sorted(gg[b] for b in S))

# ---------- 复现闸 ----------
cells = cells_of(A)
content = {S: dimZ(S) - 4 for S in cells}
by_h = {}
for S in cells:
    by_h.setdefault(abs(h_of(S, A)), set()).add(content[S])
gate = by_h == {4: {7}, 2: {4}, 0: {0}} and dimZ(range(8)) == 29
log(f"复现闸 c 按 |h| {dict(sorted(by_h.items()))} · 全 8 份 dim Z₂ ＝ {dimZ(range(8))} : {'PASS' if gate else 'FAIL'}")

# ---------- H1 ----------
log("\n== H1 G-轨道 vs |h| 层 ==")
for name, asg in ASSIGN.items():
    cs = cells_of(asg)
    orbs = orbits(cs, cell_act)
    rows = []
    for o in orbs:
        hs = {abs(h_of(S, asg)) for S in o}
        cs_ = {dimZ(S) - 4 for S in o}
        rows.append((len(o), sorted(hs), sorted(cs_)))
    layer_split = Counter(tuple(r[1]) for r in rows)
    ok = all(len(r[1]) == 1 for r in rows) and all(v == 1 for v in layer_split.values())
    log(f"  {name}: 轨道 (长, |h|, c) {sorted(rows, key=lambda r: -max(r[1]))} · 轨道 ＝ |h| 层 : {'PASS' if ok else 'FAIL'}")

# ---------- 候选表 ----------
log("\n== 候选不变量（Z 约定，每层取一个代表，层内全体核过单值）==")
reps = {}
for S in cells:
    reps.setdefault(abs(h_of(S, A)), []).append(S)


def same_pairs(S):
    return sum(1 for a, b in itertools.combinations(S, 2) if A[a][1] == A[b][1])


def same_tris(S):
    return sum(1 for T in itertools.combinations(S, 3) if len({A[b][1] for b in T}) == 1)


def projvol(S):
    s = [0] * 4
    for b in S:
        s[A[b][0]] = A[b][1]
    pts = [tuple(s[i] * x for x in AX[i]) for i in range(4)]
    u, v, w = (tuple(pts[j][k] - pts[0][k] for k in range(3)) for j in (1, 2, 3))
    return abs(u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0]))


def nerve_h2(S):
    """神经（以交非空为准）的 H₂ 维数（𝔽₂）。"""
    simp = {q: [I for I in itertools.combinations(S, q + 1) if any(len(x) for x in inter(I))] for q in range(4)}
    def dm(q):
        idx = {I: i for i, I in enumerate(simp[q - 1])}
        D = np.zeros((len(simp[q - 1]), len(simp[q])), dtype=np.uint8)
        for j, I in enumerate(simp[q]):
            for J in itertools.combinations(I, q):
                D[idx[J], j] ^= 1
        return D
    return len(simp[2]) - rank(dm(2)) - rank(dm(3))


def stab(S):
    return sum(1 for gg in G if cell_act(gg, S) == tuple(sorted(S)))


def inter_types(S):
    c = Counter()
    for k in (2, 3, 4):
        for I in itertools.combinations(S, k):
            hI = hom(I)
            K = hI.K
            c[(k, len(K[0]), len(K[1]), len(K[2]), hI.dim(0), hI.dim(1), hI.dim(2))] += 1
    return dict(sorted(c.items()))


CAND = [
    ("轨道长", lambda S: len({cell_act(gg, S) for gg in G})),
    ("稳定子阶", stab),
    ("同号对数 s₂", same_pairs),
    ("同号三角形数 t₃", same_tris),
    ("投影体积 6V（已排除，同族对照）", projvol),
    ("并集 b₁", lambda S: union_betti(S)[1]),
    ("并集 χ", lambda S: union_betti(S)[3]),
    ("χ − 5（＝ c − b₁）", lambda S: union_betti(S)[3] - 5),
    ("神经 H₂", nerve_h2),
    ("E²_{1,1}", lambda S: E2(S, 1, 1)),
    ("E²_{2,0}", lambda S: E2(S, 2, 0)),
    ("E²_{0,2}", lambda S: E2(S, 0, 2)),
    ("E²_{0,1}", lambda S: E2(S, 0, 1)),
    ("E²_{1,0}", lambda S: E2(S, 1, 0)),
    ("c ＝ dim Z₂ − 4（靶）", lambda S: content[S]),
]
for nm, fn in CAND:
    vals = {}
    for hh in (4, 2, 0):
        vs = {fn(S) for S in reps[hh]}
        vals[hh] = sorted(vs)
    log(f"  {nm}: |h|＝4 {vals[4]} · 2 {vals[2]} · 0 {vals[0]}")
for hh in (4, 2, 0):
    log(f"  交复形 (k, V, E, F, b₀, b₁, b₂)×个数 · |h|＝{hh}: {inter_types(reps[hh][0])}")

# ---------- H2 ----------
log("\n== H2 全部 255 个子集：c(S) ＝ E²_{1,1} ＋ E²_{2,0}，且 E²_{0,2} ＝ |S| ==")
fails = []
tab = Counter()
for k in range(1, 9):
    for S in itertools.combinations(range(8), k):
        c = dimZ(S) - k
        e02 = E2(S, 0, 2)
        e11 = E2(S, 1, 1) if k >= 2 else 0
        e20 = E2(S, 2, 0) if k >= 3 else 0
        ok = (c == e11 + e20) and e02 == k
        ax = Counter(A[b][0] for b in S)
        a = sum(1 for v in ax.values() if v == 2)
        p = sum(1 for b in S if A[b][1] > 0)
        tab[(k, a, tuple(sorted((p, k - p))), c, e11, e20, e02, ok)] += 1
        if not ok:
            fails.append((S, c, e11, e20, e02))
for key, n in sorted(tab.items()):
    if key[3] or key[4] or key[5] or not key[7]:
        log(f"  k={key[0]} a={key[1]} 符号{key[2]} · c={key[3]} · E²₁₁={key[4]} · E²₂₀={key[5]} · E²₀₂={key[6]} · {'等' if key[7] else '不等'} ×{n}")
log(f"  其余子集 c ＝ E²₁₁ ＝ E²₂₀ ＝ 0 且 E²₀₂ ＝ |S|：{sum(n for key, n in tab.items() if not (key[3] or key[4] or key[5]) and key[7])} 个")
log(f"  H2(a) 255 个子集等式成立 : {'PASS' if not fails else 'FAIL'} · 不等 {len(fails)} 个 {fails[:6]}")
dec = {}
for S in cells:
    dec.setdefault(abs(h_of(S, A)), set()).add((E2(S, 1, 1), E2(S, 2, 0)))
log(f"  胞上分解 |h| ↦ (E²₁₁, E²₂₀): {dict(sorted(dec.items()))}")
log(f"  H2(b) 3＋1 胞 E²₂₀ ＝ 1 : {'PASS' if dec.get(2) == {(3, 1)} or all(x[1] == 1 for x in dec.get(2, [])) else 'FAIL'}")
log(f"  H2(c) 同号胞 E²₁₁ ＝ 7 : {'PASS' if all(x[0] == 7 for x in dec.get(4, [])) else 'FAIL'}")

io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")

# ---------- 事后读数（非预注册，由上表拟合，同一批数据上核，不构成检验）----------
log("\n== 事后读数：c(S) ＝ f(n₊) ＋ f(n₋) ＋ dim H₂(神经(S))，f ＝ 同号子集自身的 c ==")
f = {}
for n in range(0, 5):
    plus_ = [b for b in range(8) if A[b][1] > 0][:n]
    f[n] = (dimZ(plus_) - n) if n else 0
log(f"  f(n)（取 C₊ 的前 n 份；C₋ 由 G 对称）: {f}")
ok_f = ok_n = 0
for k in range(1, 9):
    for S in itertools.combinations(range(8), k):
        npl = sum(1 for b in S if A[b][1] > 0)
        nh = nerve_h2(S) if k >= 3 else 0
        e11 = E2(S, 1, 1) if k >= 2 else 0
        e20 = E2(S, 2, 0) if k >= 3 else 0
        ok_f += (e11 == f[npl] + f[k - npl])
        ok_n += (e20 == nh)
log(f"  E²₁₁(S) ＝ f(n₊) ＋ f(n₋) : {ok_f}/255 · E²₂₀(S) ＝ dim H₂(神经(S)) : {ok_n}/255")
log(f"  全 8 份：E²₂₀ ＝ 神经 H₂ ＝ {nerve_h2(tuple(range(8)))}；神经 ＝ ∂β⁴ 去掉 8 个 3＋1 号胞（四重交为空）")
nz = lambda I: any(len(x) for x in inter(I))
ner3 = {I for I in itertools.combinations(range(8), 4) if nz(I)}
ner1_anti = [I for I in itertools.combinations(range(8), 2) if nz(I) and A[I[0]][0] == A[I[1]][0]]
ner2_all = all(nz(T) for T in itertools.combinations(range(8), 3) if len({A[b][0] for b in T}) == 3)
c31 = {S for S in cells if abs(h_of(S, A)) == 2}
log(f"  核：神经 3-单形 ＝ 16 胞 − 3＋1 号胞 {ner3 == set(cells) - c31}（{len(ner3)} 个）· 对径对无交 {not ner1_anti} · ∂β⁴ 三角形全在 {ner2_all}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
