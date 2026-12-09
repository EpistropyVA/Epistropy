# -*- coding: utf-8 -*-
"""
把 Z 的几何规则写死，逐元素对账 —— 验证「Z 由过体心的中心反演搭成」。

上游（同目录 `identify_z_the_central_involution_results.txt`，Q 上精确）：
  Z := e_1 - e_2，Z^2 = I，与七个生成元全部对易，条目 {-1,-1/2,0,1/2}，
  44 个非零，迹 0，对四面体劈分块反对角（22+22）。
  按 (|F_i ∩ F_j|, 9 个顶点对平方距离的多重集) 分 14 类，每类 Z 值唯一，非零三类：
      |交|=0, 谱 (4^7,12^2) -> -1/2
      |交|=0, 谱 (4^6,12^3) -> +1/2
      |交|=1, 谱 (0,3^4,4^4) -> -1

加倍坐标下 3 = bc-角点 · 4 = 立方边 · 12 = 体对角。
==> 谱里 12 的个数 = 两张面之间**对径配对**的个数。

**待验的解码（上游是推出来的，本脚本测它）**：
  记 ap := 过 bc 的中心反演在角点上的作用（ap(c) = 2*bc - c），它把 tet0 与 tet1 对调。
  面分两型：纯角点面（四面体自己的 3-子集，每个四面体 4 张）· 含 bc 面（每个四面体 6 张）。
  规则 R：
    (a) 两张都是纯角点面且分属两个四面体：ap(F_i) = F_j -> +1/2，否则 -1/2
    (b) 两张都是含 bc 面且分属两个四面体：corners(F_j) = tet(j) \ ap(corners(F_i)) -> -1，否则 0
    (c) 其余（混型、同四面体）：0

面的标号取自 `ref.REF_FACES`，不自建（`:151` 标号陷阱）。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
G1  由规则 R 构造的 Z_pred 与实测 Z **逐元素精确相等**（全部 400 个条目）。
G2  计数对账：规则 (a) 给每个跨块 16 个非零、(b) 给 6 个，合计 22。
G3  证伪臂：把 ap 换成另外三个同型映射（恒等 · 沿 x 轴的镜射 · 随机对合），
    G1 应当**失败**。若换了也相等，则「中心反演」不是承重的那一步。照报。

辖域：
  * 本脚本只验规则 R 与 Z 的逐元素相等，**不主张** Z 的这个写法唯一。
  * 不判「为什么这个算子会与七个生成元对易」——那是下一格。
"""

import importlib.util
import io
import sys
from fractions import Fraction

import numpy as np
from sympy.polys.domains import ZZ
from sympy.polys.galoistools import gf_factor

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("D:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/z_equals_inversion_incidence_rule_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


_spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)
ref = prevmod.ref
_Td = ref.build_T_matrices()
_tei = prevmod.to_exact_int
T = {
    'x': _tei(_Td[(1, 0, 0)]), 'X': _tei(_Td[(-1, 0, 0)]),
    'y': _tei(_Td[(0, 1, 0)]), 'Y': _tei(_Td[(0, -1, 0)]),
    'z': _tei(_Td[(0, 0, 1)]), 'Z': _tei(_Td[(0, 0, -1)]),
    '0': _tei(_Td[(0, 0, 0)]),
}
SEVEN = ['x', 'X', 'y', 'Y', 'z', 'Z', '0']
N, P = 20, 1000003
FACES = [list(f) for f in ref.REF_FACES]


# ---------- 取 Z（复用上游做法） ----------
class Span:
    def __init__(self, p):
        self.p, self.rows, self.piv = p, [], []

    def reduce(self, v):
        v = v % self.p
        for r, c in zip(self.rows, self.piv):
            if v[c]:
                v = (v - v[c] * r) % self.p
        return v

    def add(self, M):
        v = self.reduce(np.asarray(M, dtype=object).reshape(-1) % self.p)
        nz = np.nonzero(v)[0]
        if len(nz) == 0:
            return False
        c = int(nz[0])
        v = (v * pow(int(v[c]), self.p - 2, self.p)) % self.p
        for i in range(len(self.rows)):
            if self.rows[i][c]:
                self.rows[i] = (self.rows[i] - self.rows[i][c] * v) % self.p
        self.rows.append(v)
        self.piv.append(c)
        return True


def mm(A, B):
    return (np.asarray(A, dtype=object) @ np.asarray(B, dtype=object)) % P


def nullspace(A):
    A = np.asarray(A, dtype=object) % P
    m, n = A.shape
    piv, r = [], 0
    for c in range(n):
        pr = next((i for i in range(r, m) if A[i, c] % P), None)
        if pr is None:
            continue
        A[[r, pr]] = A[[pr, r]]
        A[r] = (A[r] * pow(int(A[r, c]), P - 2, P)) % P
        for i in range(m):
            if i != r and A[i, c] % P:
                A[i] = (A[i] - A[i, c] * A[r]) % P
        piv.append(c)
        r += 1
        if r == m:
            break
    out = []
    for fc in [c for c in range(n) if c not in piv]:
        v = [0] * n
        v[fc] = 1
        for ri, pc in enumerate(piv):
            v[pc] = int((-A[ri, fc]) % P)
        out.append(v)
    return out


I = np.eye(N, dtype=object)
s, basis, frontier = Span(P), [I % P], [I % P]
s.add(I)
for _ in range(12):
    new = []
    for B in frontier:
        for g in SEVEN:
            M = mm(B, T[g] % P)
            if s.add(M):
                basis.append(M)
                new.append(M)
    if not new:
        break
    frontier = new
blocks = []
for g in SEVEN:
    G = T[g] % P
    blocks.append(np.array([(mm(B, G) - mm(G, B)).reshape(-1) % P for B in basis],
                           dtype=object).T)
zmats = []
for col in nullspace(np.vstack(blocks)):
    M = np.zeros((N, N), dtype=object)
    for ci, B in zip(col, basis):
        if ci:
            M = (M + int(ci) * B) % P
    zmats.append(M % P)
rng = np.random.default_rng(11)
Zc = np.zeros((N, N), dtype=object)
for c, M in zip([int(v) for v in rng.integers(1, P, size=len(zmats))], zmats):
    Zc = (Zc + c * M) % P
pows, sp2, coef = [I % P], Span(P), None
sp2.add(I)
for d in range(1, 5):
    nxt = mm(pows[-1], Zc)
    if not sp2.add(nxt):
        rows = np.array([np.asarray(Q, dtype=object).reshape(-1) % P for Q in pows],
                        dtype=object).T
        aug = np.hstack([rows, np.asarray(nxt, dtype=object).reshape(-1, 1) % P])
        for v in nullspace(aug):
            if v[-1] % P:
                sc = pow(int((-v[-1]) % P), P - 2, P)
                coef = [int((ci * sc) % P) for ci in v[:-1]]
                break
        break
    pows.append(nxt)
d = len(coef)
_lc, facs = gf_factor([1] + [int((-coef[d - 1 - i]) % P) for i in range(d)], P, ZZ)
roots = [int((-f[-1]) % P) for f, m in facs for _ in range(m)]
E = []
for i, li in enumerate(roots):
    M = I % P
    for j, lj in enumerate(roots):
        if i == j:
            continue
        M = mm(M, (Zc - lj * I) % P)
        M = (M * pow(int((li - lj) % P), P - 2, P)) % P
    E.append(M % P)
Zmod = (E[0] - E[1]) % P


def ratrec(v, p=P, bound=707):
    r0, r1, s0, s1 = p, int(v) % p, 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        s0, s1 = s1, s0 - q * s1
    return None if (abs(s1) > bound or s1 == 0) else Fraction(r1 if s1 > 0 else -r1, abs(s1))


Z = [[ratrec(int(Zmod[i, j])) for j in range(N)] for i in range(N)]
log(f"Z 已取得（Q 上有理重构），非零 {sum(1 for r in Z for x in r if x != 0)} 个")

# ---------- 几何规则 ----------
BC = next(v for f in FACES for v in f if v[0] == 'bc')
BCc = (BC[1], BC[2], BC[3])


def is_bc(v):
    return v[0] == 'bc'


def ap(v):
    """过 bc 的中心反演：角点 c -> 2*bc+1-c（加倍坐标下 2*bc_pt - c）。bc 不动。"""
    if is_bc(v):
        return v
    return ('c', 2 * BCc[0] + 1 - v[1], 2 * BCc[1] + 1 - v[2], 2 * BCc[2] + 1 - v[3])


def corners(f):
    return frozenset(v for v in f if not is_bc(v))


def has_bc(f):
    return any(is_bc(v) for v in f)


TET = [set(), set()]
for idx, f in enumerate(FACES):
    TET[0 if idx < 10 else 1].add(idx)
TETC = [frozenset(v for i in TET[t] for v in corners(FACES[i])) for t in (0, 1)]
log(f"tet0 角点数 = {len(TETC[0])} · tet1 角点数 = {len(TETC[1])} (各 4)")
log(f"ap 把 tet0 角点映到 tet1? {frozenset(ap(v) for v in TETC[0]) == TETC[1]}")


def build_pred(apmap):
    Zp = [[Fraction(0)] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            ti, tj = (0 if i < 10 else 1), (0 if j < 10 else 1)
            if ti == tj:
                continue
            Fi, Fj = FACES[i], FACES[j]
            ci, cj = corners(Fi), corners(Fj)
            if not has_bc(Fi) and not has_bc(Fj):
                Zp[i][j] = Fraction(1, 2) if frozenset(apmap(v) for v in ci) == cj \
                    else Fraction(-1, 2)
            elif has_bc(Fi) and has_bc(Fj):
                comp = TETC[tj] - frozenset(apmap(v) for v in ci)
                Zp[i][j] = Fraction(-1) if comp == cj else Fraction(0)
    return Zp


Zpred = build_pred(ap)
same = all(Zpred[i][j] == Z[i][j] for i in range(N) for j in range(N))
diff = [(i, j, str(Z[i][j]), str(Zpred[i][j]))
        for i in range(N) for j in range(N) if Zpred[i][j] != Z[i][j]]
log()
log(f"G1 · 规则 R 构造的 Z_pred 与实测 Z 逐元素相等: {'PASS' if same else 'FAIL'}")
if diff:
    log(f"     不合的条目 {len(diff)} 个，样本 {diff[:5]}")

na = sum(1 for i in TET[0] for j in TET[1]
         if not has_bc(FACES[i]) and not has_bc(FACES[j]) and Zpred[i][j] != 0)
nb = sum(1 for i in TET[0] for j in TET[1]
         if has_bc(FACES[i]) and has_bc(FACES[j]) and Zpred[i][j] != 0)
log(f"G2 · 跨块非零计数: 纯角点型 {na} ＋ 含 bc 型 {nb} = {na+nb}  (期望 16+6=22)")
log(f"G2: {'PASS' if (na, nb) == (16, 6) else 'FAIL'}")

log()
log("G3 · 证伪臂：把中心反演换成别的同型映射")
CS = sorted(TETC[0] | TETC[1])


def mk_perm_map(perm):
    d = dict(zip(CS, perm))
    return lambda v: v if is_bc(v) else d[v]


alts = []
# 恒等
alts.append(("恒等", mk_perm_map(CS)))
# 沿 x 轴镜射（x -> 2*bc_x+1-x，其余不动）
alts.append(("x 轴镜射", mk_perm_map(
    [('c', 2 * BCc[0] + 1 - v[1], v[2], v[3]) for v in CS])))
# 两个随机对合
rg = np.random.default_rng(3)
for t in range(2):
    pm = list(CS)
    idx = list(range(8))
    rg.shuffle(idx)
    for a, b in zip(idx[::2], idx[1::2]):
        pm[a], pm[b] = pm[b], pm[a]
    alts.append((f"随机对合{t}", mk_perm_map(pm)))

for name, f in alts:
    try:
        Zi = build_pred(f)
        eq = all(Zi[i][j] == Z[i][j] for i in range(N) for j in range(N))
    except KeyError:
        eq = False
        log(f"  {name}: 映射越出角点集，规则不可构造")
        continue
    log(f"  {name}: 与 Z 相等? {eq}  {'<-- 证伪臂未开火' if eq else ''}")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
