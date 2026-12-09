# -*- coding: utf-8 -*-
"""多立方体区域上角偏差 δ 之和是否恒为零：求和律 F − E ＝ 6n_c − n_bdry ＝ 2·#SC 键 ＝ Σ_bc deg ⟹ tr P_flat ＝ Σ deg
⟹ 任意多立方体区域 Σ_bc δ ＝ 0；推论 δ(2) ＝ 0 精确；单墙层和 Σ_{d≥0} Tr[Π_xᵀ P(−(2d+1),0,0)] ＝ −1。

构造：开盒面图逐字复用 `角亏格与边界微扰/bcc_lemma_A_prime_exact.py` 的 bc_faces / build_open（不改）；
      一般多立方体区域用同一 bc_faces、同一邻接规则（共两顶点）另拼。体内核 P(ΔR) 与镜像置换 Π_x 复用
      `bcc_image_method_highprec.py` 的 build_T_matrices / build_mirror_perm / trace_with_perm（不改），
      只把 k 求和改为「先对 (k_y,k_z) 平均、再对 k_x 作 Fourier」以便取多个 x 位移。
      δ(bc) := Σ_{bc 的 20 面} P_flat[f,f] − deg(bc)，deg ＝ 区域内 SC 邻胞数；P_flat ＝ ker(A＋3I) 的正交投影（ℚ 精确，python-flint）。
预期（先写后跑）：
  P1 L ＝ 2：8 个 δ 全 ＝ 0（精确有理）
  P2 L ＝ 3：27 个 δ 之和 ＝ 0（精确）；角点 δ(3) ＝ 10385251/753512760（canon §1.2 校准）
  P3 一般多立方体（含非凸、带洞、只共棱/只共点的胞对）：nullity(A＋3I) ＝ 2·#键 ＝ Σ deg（⟺ Σδ ＝ 0）；
     一块非凸小区域逐 bc 精确 Σδ ＝ 0
  P4 Σ_{d=0}^{10} Tr[Π_xᵀ P(−(2d+1),0,0)] ＝ −1（N_k ＝ 64），d ＝ 0 项 ＝ S1 ＝ −0.997421930635
FAIL 格（预注册）：δ(2) ≠ 0 · L ＝ 3 的 27 个 δ 之和 ≠ 0 · 层和截到 d ＝ 10 偏离 −1 超过 1e-12。
证伪臂：① 开盒 L ＝ 2 删去一对邻接（A′ ＝ A − e_ij − e_ji）⟹ Σδ 必须 ≠ 0；② 层和改用偶位移 −2d ⟹ 必须偏离 −1 超过 1e-3。
"""
import os, sys, time, itertools, random
from collections import defaultdict
import numpy as np
import flint
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = HERE
sys.path.insert(0, SRC)
import bcc_lemma_A_prime_exact as LA  # noqa: E402
import bcc_image_method_highprec as IM  # noqa: E402
OUT = os.path.join(HERE, "does_the_corner_deviation_sum_to_zero_on_every_polycube_results.txt")
LOG = []
def say(s=""):
    print(s, flush=True); LOG.append(s)

def build_region(cells):
    faces, owner = [], []
    for c in cells:
        for f in LA.bc_faces(*c):
            faces.append(f); owner.append(c)
    assert len(set(faces)) == len(faces)
    n = len(faces)
    v2f = defaultdict(list)
    for i, f in enumerate(faces):
        for v in f: v2f[v].append(i)
    A = np.zeros((n, n), dtype=np.int64)
    for v, fl in v2f.items():
        for a, b in itertools.combinations(fl, 2):
            if len(faces[a] & faces[b]) == 2:
                A[a, b] = A[b, a] = 1
    return faces, owner, A

def sc_deg(cells):
    S = set(cells)
    d = {}
    for c in cells:
        d[c] = sum(1 for ax in range(3) for s in (-1, 1)
                   if tuple(c[i] + (s if i == ax else 0) for i in range(3)) in S)
    return d

def flat_diag(A):
    n = A.shape[0]
    B = flint.fmpz_mat((A + 3 * np.eye(n, dtype=np.int64)).tolist())
    X, nul = B.nullspace()
    V = flint.fmpq_mat(flint.fmpz_mat([[X[i, j] for j in range(nul)] for i in range(n)]))
    G = V.transpose() * V
    D = V * G.inv()
    diag = [sum((D[i, j] * V[i, j] for j in range(nul)), flint.fmpq(0)) for i in range(n)]
    return diag, nul

def deltas(cells, A=None, faces=None, owner=None):
    if A is None:
        faces, owner, A = build_region(cells)
    diag, nul = flat_diag(A)
    dg = sc_deg(cells)
    acc = defaultdict(lambda: flint.fmpq(0))
    for i, c in enumerate(owner):
        acc[c] += diag[i]
    return {c: acc[c] - dg[c] for c in cells}, nul

say("求和律 Σ_bc δ ＝ 0")
t0 = time.time()
cells2 = list(itertools.product(range(2), repeat=3))
d2, nul2 = deltas(cells2)
P1 = all(v == 0 for v in d2.values())
say(f"P1 L=2: nullity={nul2} (6L²(L−1)={24}) · 8 个 δ = {sorted(set(str(v) for v in d2.values()))} · 全 0 {P1} ({time.time()-t0:.1f}s)")

t0 = time.time()
cells3 = list(itertools.product(range(3), repeat=3))
d3, nul3 = deltas(cells3)
s3 = sum(d3.values(), flint.fmpq(0))
corner = d3[(0, 0, 0)]
P2 = (s3 == 0) and corner == flint.fmpq(10385251, 753512760)
classes = defaultdict(set)
for c, v in d3.items():
    classes[sum(1 for x in c if x in (0, 2))].add(str(v))
say(f"P2 L=3: nullity={nul3} · Σ27 δ = {s3} · 角点 δ = {corner} (canon 10385251/753512760: {corner == flint.fmpq(10385251, 753512760)}) ({time.time()-t0:.1f}s)")
for k in sorted(classes):
    say(f"     贴墙轴数 {k}: δ ∈ {sorted(classes[k])}")

# P3: general polycubes
random.seed(1)
def random_polycube(n, box=4):
    S = {(0, 0, 0)}
    while len(S) < n:
        c = random.choice(list(S)); ax = random.randrange(3); s = random.choice((-1, 1))
        d = tuple(c[i] + (s if i == ax else 0) for i in range(3))
        if all(0 <= x < box for x in d): S.add(d)
    return sorted(S)
regions = {
    "L 形三胞": [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
    "只共棱两胞": [(0, 0, 0), (1, 1, 0)],
    "只共点两胞": [(0, 0, 0), (1, 1, 1)],
    "带洞 3×3×1 环": [(i, j, 0) for i in range(3) for j in range(3) if (i, j) != (1, 1)],
    "3×3×3 挖心": [c for c in itertools.product(range(3), repeat=3) if c != (1, 1, 1)],
}
for k in range(4):
    regions[f"随机多立方 #{k}"] = random_polycube(8 + 4 * k)
P3 = True
for name, cells in regions.items():
    faces, owner, A = build_region(cells)
    n = A.shape[0]
    rk = flint.fmpz_mat((A + 3 * np.eye(n, dtype=np.int64)).tolist()).rank()
    nul = n - rk
    bonds = sum(sc_deg(cells).values()) // 2
    ok = nul == 2 * bonds
    P3 &= ok
    say(f"P3 {name}: n_c={len(cells)} nullity={nul} 2·#键={2*bonds} {'✓' if ok else '✗'}")
dL, _ = deltas(regions["L 形三胞"])
sL = sum(dL.values(), flint.fmpq(0))
say(f"   L 形三胞逐 bc 精确 δ = {[str(v) for v in dL.values()]} · Σ = {sL}")
P3 &= (sL == 0)

# arm 1
faces, owner, A = build_region(cells2)
i, j = map(int, np.argwhere(A == 1)[0])
A2 = A.copy(); A2[i, j] = A2[j, i] = 0
dA, nulA = deltas(cells2, A=A2, faces=faces, owner=owner)
sA = sum(dA.values(), flint.fmpq(0))
arm1 = sA != 0
say(f"证伪臂① L=2 删一对邻接 ({i},{j}): nullity={nulA} · Σδ = {sA}（应 ≠ 0）")

# P4 layer sum
t0 = time.time()
T = IM.build_T_matrices()
pix = IM.build_mirror_perm(0)
Nk = 64
ks = 2 * np.pi * np.arange(Nk) / Nk
T0 = T[(0, 0, 0)].astype(complex)
Txp, Txm = T[(1, 0, 0)].astype(complex), T[(-1, 0, 0)].astype(complex)
Typ, Tym = T[(0, 1, 0)].astype(complex), T[(0, -1, 0)].astype(complex)
Tzp, Tzm = T[(0, 0, 1)].astype(complex), T[(0, 0, -1)].astype(complex)
ky, kz = np.meshgrid(ks, ks, indexing='ij')
Q = np.zeros((Nk, 20, 20), dtype=complex)
maxdev = 0.0
for nx, kx in enumerate(ks):
    H = (T0[None, None] + np.exp(1j * kx) * Txp[None, None] + np.exp(-1j * kx) * Txm[None, None]
         + np.exp(1j * ky)[:, :, None, None] * Typ[None, None] + np.exp(-1j * ky)[:, :, None, None] * Tym[None, None]
         + np.exp(1j * kz)[:, :, None, None] * Tzp[None, None] + np.exp(-1j * kz)[:, :, None, None] * Tzm[None, None])
    ev, evec = np.linalg.eigh(H)
    dev = np.abs(ev + 3.0)
    order = np.argsort(dev, axis=-1)[..., :6]
    maxdev = max(maxdev, float(np.take_along_axis(dev, order, -1).max()))
    gap_ok = float(np.sort(dev, axis=-1)[..., 6].min())
    idx = np.broadcast_to(order[..., None, :], evec.shape[:-1] + (6,))
    V = np.take_along_axis(evec, idx, -1)
    Q[nx] = np.einsum('ijab,ijcb->ac', V, np.conj(V)) / (Nk * Nk)
def Pdisp(m):  # P(dR) with dR = (m,0,0): (1/Nk) sum_kx e^{-i kx m} Q(kx)
    return np.einsum('k,kab->ab', np.exp(-1j * ks * m), Q) / Nk
terms = [IM.trace_with_perm(np.real(Pdisp(-(2 * d + 1))), pix) for d in range(11)]
lay = sum(terms)
say(f"P4 N_k={Nk} 平带偏离 max {maxdev:.2e} · 第 7 带与 −3 的最小距离 {gap_ok:.3f}（本 k_x 片）({time.time()-t0:.1f}s)")
for d, t in enumerate(terms):
    say(f"     d={d:2d}: Tr[Π_xᵀ P(−{2*d+1},0,0)] = {t:+.16e}")
say(f"   Σ_{{d=0}}^{{10}} = {lay:+.16f} · 偏离 −1 = {lay + 1:+.3e}")
P4 = abs(lay + 1) <= 1e-12 and abs(terms[0] - (-0.997421930635)) < 1e-11
terms_even = [IM.trace_with_perm(np.real(Pdisp(-(2 * d))), pix) for d in range(11)]
lay_e = sum(terms_even)
arm2 = abs(lay_e + 1) > 1e-3
say(f"证伪臂② 偶位移 Σ Tr[Π_xᵀ P(−2d,0,0)] = {lay_e:+.12f} · 偏离 −1 = {lay_e + 1:+.3e}（应 > 1e-3）")
ok = P1 and P2 and P3 and P4
head = (f"VERDICT: {'命题成立' if ok else '命中 FAIL 格'} · δ(2) 全 0 {P1} · L=3 Σ27δ = {s3} · 一般多立方 nullity=2#键 {P3}"
        f" · 层和偏离 −1 = {lay + 1:+.2e} · 臂①{'正常' if arm1 else '异常'} 臂②{'正常' if arm2 else '异常'}")
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join([head] + LOG) + "\n")
print(head)
