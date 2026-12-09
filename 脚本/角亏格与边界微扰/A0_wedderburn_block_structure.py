#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A0_wedderburn_block_structure.py

Object: A_0 := 六字母 {T_a : a in +-x,+-y,+-z} 在 Mat(20,R) 里生成的（含单位元）
子代数（不含 T_0）。已定稿：dim A_0 = 73, dim Z(A_0) = 3。

本脚本问：A_0 的实 Wedderburn 结构塌在哪一格（Q1）；每个块限制到它的不变
子空间（im S / im M / D）上是否"满"（Q2）；A_0 在外围 200 维算法 A =
<六字母, T_0> 的两个 Mat(10,R) 块 e1,e2 里怎么坐（Q3）。

复用（不另起炉灶）：
  - T_a 的几何构造函数（enumerate_simplex_faces / bc_faces / adjacency_block）
    逐字复制自
    rebuild_four_numbers_A0_73_center3_residual_D44.py（与
    bcc_image_method_test.py 的同名函数逐行核对，face 索引顺序完全相同）。
  - GF(p) 精确 span-closure BFS 与 commutator-nullspace 秩计算逐字复用自
    同一份脚本（gf_rank_and_basis / build_span_closure 风格）。
  - Wedderburn 半单性判据（Dickson 迹型根）与双素数一致性检查的写法复用自
    bcc_algebra_structure_wedderburn.py 的 W4。
  - S, M 的定义（S = sum T_a T_{-a}, M = D1^T D1, D1 = sum_perm T_x T_y T_z 排列）
    逐字复用自 bcc_6_8_6_gluing_test.py。
  - e1, e2（200 维 A 的两个中心本原幂等元）的构造算法逐字复用自
    does_j_swap_the_two_central_idempotents.py 的二次方程解法。

辖域声明（Dickson 迹型根判据）：tr(xy)=0 for all y ⟺ x in rad(A) 这个等价，
在 char 0 或 char p 充分大（p 不整除任何相关维数/群阶）时成立；char p 很小
时会失效。本脚本两个测试素数 1000003, 998244353 都 >> 73，属于"大素数"辖域，
判据在此辖域内成立，但这只是一个 mod-p 读数，不是 char-0 精确证明——两素数
一致只说明"两个大素数都读出同一个秩"，不是对 char 0 秩的解析证明。

Results -> A0_wedderburn_block_structure_results.txt (same dir)
"""

import io
import itertools
import sys

import numpy as np
import sympy as sp
from fractions import Fraction

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT = __file__.replace(".py", "_results.txt")
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def flush_log():
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")


def die():
    flush_log()
    sys.exit(1)


# ---------------------------------------------------------------------------
# 0. 几何构造 T_a：逐字复用 rebuild_four_numbers...py 的函数
#    （与 bcc_image_method_test.py 的同名函数逐行核对，face 索引顺序相同）
# ---------------------------------------------------------------------------

def enumerate_simplex_faces(i, j, k):
    bc_v = ('bc', i, j, k)
    even, odd = [], []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        v = ('c', i + dx, j + dy, k + dz)
        (even if (dx + dy + dz) % 2 == 0 else odd).append(v)
    assert len(even) == 4 and len(odd) == 4
    faces = []
    for tet in (even, odd):
        simplex = [bc_v] + tet
        for combo in itertools.combinations(simplex, 3):
            faces.append(frozenset(combo))
    assert len(faces) == 20
    return faces


def translate_vertex(v, shift):
    si, sj, sk = shift
    if v[0] == 'bc':
        _, i, j, k = v
        return ('bc', i + si, j + sj, k + sk)
    _, cx, cy, cz = v
    return ('c', cx + si, cy + sj, cz + sk)


def translate_face(face, shift):
    return frozenset(translate_vertex(v, shift) for v in face)


REF_FACES = enumerate_simplex_faces(0, 0, 0)


def bc_faces(i, j, k):
    return [translate_face(f, (i, j, k)) for f in REF_FACES]


def adjacency_block(faces_a, faces_b):
    n, m = len(faces_a), len(faces_b)
    Mm = np.zeros((n, m), dtype=np.int64)
    for a in range(n):
        for b in range(m):
            if len(faces_a[a] & faces_b[b]) == 2:
                Mm[a, b] = 1
    return Mm


AXES = {'+x': (1, 0, 0), '-x': (-1, 0, 0), '+y': (0, 1, 0), '-y': (0, -1, 0),
        '+z': (0, 0, 1), '-z': (0, 0, -1)}
NEG = {'+x': '-x', '-x': '+x', '+y': '-y', '-y': '+y', '+z': '-z', '-z': '+z'}

# 字母命名对照（本脚本内部用 x,X,y,Y,z,Z，与其余脚本一致；X := T_{-x} 等）
LETTER_OF_AXIS = {'+x': 'x', '-x': 'X', '+y': 'y', '-y': 'Y', '+z': 'z', '-z': 'Z'}
AXIS_OF_LETTER = {v: k for k, v in LETTER_OF_AXIS.items()}
AXIAL_LETTERS = ['x', 'X', 'y', 'Y', 'z', 'Z']
REV = {'x': 'X', 'X': 'x', 'y': 'Y', 'Y': 'y', 'z': 'Z', 'Z': 'z'}


def build_T_all():
    faces0 = bc_faces(0, 0, 0)
    blocks_by_axis = {name: adjacency_block(faces0, bc_faces(*R)) for name, R in AXES.items()}
    T = {LETTER_OF_AXIS[name]: blocks_by_axis[name] for name in AXES}
    T['0'] = adjacency_block(faces0, faces0)
    return T


log("=" * 78)
log("STEP 0 · 独立重建六字母 + T_0（20x20），逐字复用几何构造")
log("=" * 78)
T = build_T_all()
for l in AXIAL_LETTERS + ['0']:
    log(f"  T[{l}]: nnz={np.count_nonzero(T[l])}")

# 证伪臂0：§2.1 三恒等式（六字母，不含 T_0）
ok0 = True
for l in AXIAL_LETTERS:
    if np.count_nonzero(T[l] @ T[l]) != 0:
        ok0 = False
        log(f"  FAIL: T_{l}^2 != 0")
    if np.max(np.abs(T[l] @ T[l].T @ T[l] - 9 * T[l])) != 0:
        ok0 = False
        log(f"  FAIL: T_{l} T_{l}^T T_{l} != 9 T_{l}")
    if np.max(np.abs(T[l].T - T[REV[l]])) != 0:
        ok0 = False
        log(f"  FAIL: T_{l}^T != T_{{{REV[l]}}}")
log(f"证伪臂0（§2.1 三恒等式）: {'PASS' if ok0 else 'FAIL -- STOP'}")
if not ok0:
    die()

N = 20
PRIMES = [1000003, 998244353]

# ---------------------------------------------------------------------------
# GF(p) 精确工具：逐字复用 rebuild 脚本的 gf_rank_and_basis 风格
# ---------------------------------------------------------------------------


def flatten_mod(Mm, p):
    return (Mm.reshape(-1) % p).astype(np.int64)


class ModSpan:
    """增量维护的 GF(p) RREF（逐字复用 bcc_algebra_structure_wedderburn.py 的 ModSpan）。"""

    def __init__(self, p, ncols):
        self.p = p
        self.ncols = ncols
        self.rows = []
        self.pivs = []

    def reduce(self, vec):
        w = vec % self.p
        for r, pc in zip(self.rows, self.pivs):
            if w[pc]:
                w = (w - int(w[pc]) * r) % self.p
        return w

    def add(self, vec):
        w = self.reduce(vec)
        nz = np.nonzero(w)[0]
        if len(nz) == 0:
            return False
        pc = int(nz[0])
        inv = pow(int(w[pc]), -1, self.p)
        w = (w * inv) % self.p
        for i in range(len(self.rows)):
            r = self.rows[i]
            if r[pc]:
                self.rows[i] = (r - int(r[pc]) * w) % self.p
        self.rows.append(w)
        self.pivs.append(pc)
        return True

    @property
    def dim(self):
        return len(self.rows)

    def in_span(self, vec):
        return not np.any(self.reduce(vec))


def matmul_mod(A, B, p):
    C = A.astype(object) @ B.astype(object)
    return (C % p).astype(np.int64)


# ---------------------------------------------------------------------------
# STEP 1 · A_0 基（六字母生成，不含 T_0），双素数 span-closure BFS
#          （F1 GATE：dim A_0 == 73，复现闸）
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 1 · dim(A_0)（六字母生成，双素数 span-closure BFS，复现闸 F1）")
log("=" * 78)

span1 = ModSpan(PRIMES[0], N * N)
span2 = ModSpan(PRIMES[1], N * N)
I20 = np.eye(N, dtype=object)

basis_words = []
basis_mats = []  # 精确整数矩阵（object dtype，不取模）


def try_add(word, Mm):
    new1 = span1.add(flatten_mod(Mm.astype(np.int64), PRIMES[0]))
    new2 = span2.add(flatten_mod(Mm.astype(np.int64), PRIMES[1]))
    if new1 != new2:
        log(f"  [WARN] 双素数分歧 at word '{word}': p1_new={new1} p2_new={new2}")
    if new1 or new2:
        basis_words.append(word)
        basis_mats.append(Mm)
        return True
    return False


try_add('(I)', I20)
work = [(basis_words[0], basis_mats[0])]
while work:
    new_work = []
    for word, Mm in work:
        for l in AXIAL_LETTERS:
            cand = T[l].astype(object) @ Mm
            w2 = (l + word) if word != '(I)' else l
            if try_add(w2, cand):
                new_work.append((basis_words[-1], basis_mats[-1]))
    work = new_work
    log(f"  round: dim now {span1.dim} (p1) / {span2.dim} (p2)")

NB = len(basis_words)
log(f"basis words count = {NB}")
ok_F1 = (span1.dim == 73 and span2.dim == 73 and NB == 73)
log(f"F1 GATE (dim A_0 == 73, 双素数一致且与基数一致): {'PASS' if ok_F1 else 'FAIL -- STOP, 后面全部作废'}")
if not ok_F1:
    log(f"  实测: span1.dim={span1.dim}, span2.dim={span2.dim}, NB={NB}")
    die()

# ---------------------------------------------------------------------------
# STEP 2 · dim Z(A_0)（commutator nullspace，双素数）
#          （F2 GATE：dim Z(A_0) == 3，复现闸）
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 2 · dim Z(A_0)（commutator nullspace，双素数，复现闸 F2）")
log("=" * 78)


def gf_rank_of_vectors(vectors, p):
    """精确 GF(p) 秩（逐字复用 rebuild 脚本 gf_rank_and_basis 的算法思路）。"""
    span = ModSpan(p, len(vectors[0]))
    for v in vectors:
        span.add(v.copy() % p)
    return span.dim


def commutator_nullspace_dim(basis_mats_, T_, letters, p):
    n = len(basis_mats_)
    SYS_blocks = []
    for l in letters:
        g = (T_[l].astype(object)) % p
        cols = []
        for Bi in basis_mats_:
            Bi_p = Bi % p
            comm = (matmul_mod(Bi_p.astype(np.int64), g.astype(np.int64), p)
                    - matmul_mod(g.astype(np.int64), Bi_p.astype(np.int64), p)) % p
            cols.append(comm.reshape(-1))
        block = np.stack(cols, axis=1) % p
        SYS_blocks.append(block)
    SYS = np.concatenate(SYS_blocks, axis=0) % p
    cols_list = [SYS[:, j].copy() for j in range(n)]
    r = gf_rank_of_vectors(cols_list, p)
    return n - r


center_dims = {}
for p in PRIMES:
    cdim = commutator_nullspace_dim(basis_mats, T, AXIAL_LETTERS, p)
    center_dims[p] = cdim
    log(f"  p={p}: dim Z(A_0) = {cdim}")
ok_F2 = (center_dims[PRIMES[0]] == center_dims[PRIMES[1]] == 3)
log(f"F2 GATE (dim Z(A_0) == 3, 双素数一致): {'PASS' if ok_F2 else 'FAIL'} -- {center_dims}")

# ---------------------------------------------------------------------------
# STEP 3 · Q1a：rad(A_0) —— Dickson 迹型根，双素数 Gram 秩
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 3 · Q1a: rad(A_0) via Dickson 迹型 Gram 矩阵 Tr(b_i b_j)，双素数")
log("=" * 78)
log("辖域：tr(xy)=0 for all y <=> x in rad(A) 在 char 0 / 大素数下成立；")
log("两个测试素数 (1000003, 998244353) 皆 >> dim A_0=73，属于该辖域。")

rad_dims = {}
for p in PRIMES:
    Fmat = np.zeros((NB, N * N), dtype=np.int64)
    Gmat = np.zeros((NB, N * N), dtype=np.int64)
    for i in range(NB):
        Bi = basis_mats[i] % p
        Fmat[i] = Bi.reshape(-1).astype(np.int64) % p
        Gmat[i] = Bi.T.reshape(-1).astype(np.int64) % p
    Fobj = Fmat.astype(object)
    Gobj = Gmat.astype(object)
    Gram = ((Fobj @ Gobj.T) % p).astype(np.int64)  # Tr(b_i b_j)
    rows_list = [Gram[i] % p for i in range(NB)]
    rank = gf_rank_of_vectors(rows_list, p)
    rad_dims[p] = NB - rank
    log(f"  p={p}: rank(Gram) = {rank}, dim rad(A_0) = {rad_dims[p]}")

ok_rad_agree = (rad_dims[PRIMES[0]] == rad_dims[PRIMES[1]])
rad_dim = rad_dims[PRIMES[0]]
log(f"双素数 rad(A_0) 维数一致: {'PASS' if ok_rad_agree else 'FAIL (finding)'} -- {rad_dims}")
log(f">>> dim rad(A_0) = {rad_dim} (若不一致，报出来不选一个: {rad_dims})")

semisimple_target = 73 - rad_dim
log(f"半单商维数 = 73 - {rad_dim} = {semisimple_target}")

# ---------------------------------------------------------------------------
# STEP 4 · Q1b：枚举 "3 个实单块，实维数和 = semisimple_target，中心维数和 = 3"
#          的全部可能方案（不预设二值答案）
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 4 · Q1b: 枚举全部候选 Wedderburn 方案（不预设二值答案）")
log("=" * 78)
log(f"约束: sum(实维数_i) = {semisimple_target}, sum(中心维数_i) = 3 (= dim Z(A_0)，若半单)")
log("类型 (实维数, 中心维数): R -> (k^2, 1), C -> (2k^2, 2), H -> (4k^2, 4)")

candidates = []
KMAX = 10
type_dim = {'R': (1, 1), 'C': (2, 2), 'H': (4, 4)}


def enumerate_blocks(remaining_dim, remaining_center, blocks_left, current):
    if blocks_left == 0:
        if remaining_dim == 0 and remaining_center == 0:
            candidates.append(tuple(sorted(current)))
        return
    for typ, (mult, cdim) in type_dim.items():
        if cdim > remaining_center:
            continue
        for k in range(1, KMAX + 1):
            rd = mult * k * k
            if rd > remaining_dim:
                break
            enumerate_blocks(remaining_dim - rd, remaining_center - cdim,
                              blocks_left - 1, current + [(typ, k, rd)])


# 中心维数=3 只能是 3 个 R 块(1+1+1)，或 1 个 R + 1 个 C 块(1+2)，
# 不能是单块(无单一类型维数=3)，不能含 H(4>3)。枚举块数 1..3。
for nblocks in (1, 2, 3):
    enumerate_blocks(semisimple_target, 3, nblocks, [])
seen = set()
uniq_candidates = []
for c in candidates:
    if c not in seen:
        seen.add(c)
        uniq_candidates.append(c)

log(f"若 rad(A_0) = {rad_dim}, 半单商目标维数 = {semisimple_target}, 中心维数 = 3：")
if not uniq_candidates:
    log("  枚举无解 -- 半单假设与中心维数3不兼容于该目标维数（需要重判 rad 或中心）")
else:
    for c in uniq_candidates:
        desc = " + ".join(f"{typ}({k}) dim={rd}" for typ, k, rd in c)
        log(f"  候选: {desc}")

log("")
log("（后续 STEP 5/6 用直接测量在 im S / im M / D 上的限制维数来命中")
log(" 上面哪一个候选，而不是先假设 36+36+1。）")

# ---------------------------------------------------------------------------
# STEP 5 · Q1c/Q2：S, M, D 精确重建（sympy Rational），T_a-不变性核验
#          S, M 定义逐字复用 bcc_6_8_6_gluing_test.py
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 5 · S, M, D 精确重建 (sympy exact)，T_a-不变性核验")
log("=" * 78)


def to_sym(Mm):
    return sp.Matrix(N, N, lambda r, c: int(Mm[r, c]))


T_sym = {l: to_sym(T[l]) for l in AXIAL_LETTERS + ['0']}

S_sym = T_sym['x'] * T_sym['X'] + T_sym['y'] * T_sym['Y'] + T_sym['z'] * T_sym['Z']
D1_sym = None
for w in itertools.permutations('xyz'):
    Q = T_sym[w[0]] * T_sym[w[1]] * T_sym[w[2]]
    D1_sym = Q if D1_sym is None else D1_sym + Q
M_sym = D1_sym.T * D1_sym

U_S = sp.Matrix.hstack(*S_sym.columnspace()) if S_sym.columnspace() else sp.zeros(N, 0)
U_M = sp.Matrix.hstack(*M_sym.columnspace()) if M_sym.columnspace() else sp.zeros(N, 0)
D_ns = sp.Matrix.vstack(S_sym, M_sym).nullspace()
U_D = sp.Matrix.hstack(*D_ns) if D_ns else sp.zeros(N, 0)

log(f"dim im S = {U_S.cols}, dim im M = {U_M.cols}, dim D(=ker S & ker M) = {U_D.cols}")
stacked = sp.Matrix.hstack(U_S, U_M, U_D)
rank_stacked = stacked.rank()
log(f"rank[im S | im M | D] = {rank_stacked} (直和 <=> 20)")
ok_G2_dims = (U_S.cols == 6 and U_M.cols == 6 and U_D.cols == 8 and rank_stacked == 20)
log(f"20 = im S(6) + im M(6) + D(8) 直和: {'PASS' if ok_G2_dims else 'FAIL'}")

# 独立对照：D2 := ∩_a ker T_a（六字母公共核，问题陈述里"已知"的 D），
# 核对与上面 D(=ker S & ker M) 维数/子空间是否一致
stacked_axial = sp.Matrix.vstack(*[T_sym[l] for l in AXIAL_LETTERS])
D2_ns = stacked_axial.nullspace()
U_D2 = sp.Matrix.hstack(*D2_ns) if D2_ns else sp.zeros(N, 0)
log(f"D2 := ∩ ker T_a (六字母公共核) 维数 = {U_D2.cols} (预期 8)")
rank_D_D2 = sp.Matrix.hstack(U_D, U_D2).rank()
same_D = (rank_D_D2 == U_D.cols == U_D2.cols)
log(f"D(=ker S&ker M) 与 D2(=∩ker T_a) 是否是同一个子空间: {'是 (rank 一致)' if same_D else '不是 (两个 D 不同!)'} "
    f"(dim D={U_D.cols}, dim D2={U_D2.cols}, rank[D|D2]={rank_D_D2})")

# T_a-不变性（六字母全部），足以推出 A_0-不变（A_0 由六字母生成）
log("")
log("T_a-不变性核验（六字母，全部 6 个，X in {im S, im M, D}）：")
inv_report = {}
for name, U in (('im S', U_S), ('im M', U_M), ('D', U_D)):
    r0 = U.rank()
    bad = []
    for l in AXIAL_LETTERS:
        TU = T_sym[l] * U
        r1 = sp.Matrix.hstack(U, TU).rank()
        if r1 != r0:
            bad.append(l)
    inv_report[name] = bad
    log(f"  T_a({name}) subset {name} for all 6 letters: {'PASS' if not bad else 'FAIL at ' + str(bad)}")

all_invariant = all(not v for v in inv_report.values())
log(f"=> im S, im M, D 皆是 A_0-不变子空间（由六字母生成推出）: {'是' if all_invariant else '否 -- 下面 Q2 的限制维数计算失去前提'}")

# ---------------------------------------------------------------------------
# STEP 6 · Q2：A_0 限制到 im S / im M / D 的维数是否"满"
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 6 · Q2: dim(A_0|_X) for X in {im S, im M, D}，是否等于 dim End(X)")
log("=" * 78)


def restriction_dim(U, basis_mats_local, label):
    """A_0 -> End(X) 的限制表示的像维数：
    对每个基元素 x（20x20 精确整数矩阵），x 在 U 不变子空间上的限制 B 满足
    x U = U B；用 L = (U^T U)^{-1} U^T（精确有理左逆）解出 B = L (x U)。
    返回 {B 的 flatten}_i 张成的秩。"""
    dimX = U.cols
    if dimX == 0:
        return 0, dimX
    UtU = U.T * U
    L = UtU.inv() * U.T  # dimX x 20, exact rational left-inverse
    flat_Bs = []
    for Bi in basis_mats_local:
        Bi_sym = sp.Matrix(N, N, lambda r, c, Bi=Bi: int(Bi[r, c]))
        Bres = L * (Bi_sym * U)  # dimX x dimX
        flat_Bs.append(list(Bres))
    Mstack = sp.Matrix(flat_Bs)  # NB x dimX^2 (as list-of-rows matrix build)
    r = Mstack.rank()
    return r, dimX


results_Q2 = {}
for name, U in (('im S', U_S), ('im M', U_M), ('D', U_D)):
    r, dimX = restriction_dim(U, basis_mats, name)
    endX = dimX * dimX
    results_Q2[name] = (r, dimX, endX)
    log(f"  dim(A_0|_{name}) = {r}  vs dim End({name}) = {dimX}^2 = {endX}  "
        f"=> {'FULL (满)' if r == endX else 'NOT full (r=%d < %d)' % (r, endX)}")

log("")
log("Q2 读数（亲算）: im S: %d/%d, im M: %d/%d, D: %d/%d"
    % (results_Q2['im S'][0], results_Q2['im S'][2],
       results_Q2['im M'][0], results_Q2['im M'][2],
       results_Q2['D'][0], results_Q2['D'][2]))

full_S = results_Q2['im S'][0] == results_Q2['im S'][2]
full_M = results_Q2['im M'][0] == results_Q2['im M'][2]
dimA0_D = results_Q2['D'][0]
log(f"预期: A_0|_D 是标量 (dim=1)。实测 dim(A_0|_D) = {dimA0_D} : "
    f"{'与预期一致' if dimA0_D == 1 else 'FAIL，与预期(1)不同'}")

sum_measured = results_Q2['im S'][0] + results_Q2['im M'][0] + results_Q2['D'][0]
log(f"三个限制维数之和（若三者互不重叠地覆盖 A_0）: {sum_measured} "
    f"(vs dim A_0={NB}; 不相等是正常的——限制表示允许有核，不是断言 A_0 本身分解为这三者之和)")

# ---------------------------------------------------------------------------
# STEP 6a-2 · 追问：im S 单独不是 A_0-不变（FAIL at X,Y,Z / x,y,z），但枚举
#             候选里 C(6)+R(1) 恰好 72+1=73 命中——测 imS⊕imM(12维合并) 是否
#             才是真正的 A_0-不变块（C(6) 作用在 6 复维 = 12 实维空间上）
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 6a-2 · 追问: im S 与 im M 分别不是 A_0-不变——那 im S ⊕ im M (12维合并) 是不是？")
log("=" * 78)

U_SM = sp.Matrix.hstack(U_S, U_M)
r0_SM = U_SM.rank()
bad_SM = []
for l in AXIAL_LETTERS:
    TU = T_sym[l] * U_SM
    r1 = sp.Matrix.hstack(U_SM, TU).rank()
    if r1 != r0_SM:
        bad_SM.append(l)
log(f"dim(im S ⊕ im M) = {r0_SM} (预期 12, 因为各自 6 维且直和已在 STEP5 rank[S|M|D]=20 中核验过不重叠)")
log(f"T_a(im S ⊕ im M) subset im S ⊕ im M for all 6 letters: "
    f"{'PASS -- 合并后是 A_0-不变' if not bad_SM else 'FAIL at ' + str(bad_SM)}")

if not bad_SM:
    r_SM, dimSM = restriction_dim(U_SM, basis_mats, 'im S+im M')
    endSM = dimSM * dimSM
    log(f"dim(A_0|_{{imS+imM}}) = {r_SM}  vs dim End(12维实空间) = {dimSM}^2 = {endSM}")
    log(f"  作为 Mat(6,C) 的实维数预期 = 2*6^2 = 72 (若 A_0 在此 12 维空间上恰好实现 Mat(6,C))")
    log(f"  实测 {r_SM} vs 72: {'命中 C(6) 假说' if r_SM == 72 else '不命中 (r=%d)' % r_SM}")
    combined_full = (r_SM == endSM)
    log(f"  是否'满'(=End(12,R)=144, 即整个12维空间上的全部实线性变换): "
        f"{'满(144) -- 那就不是 C(6) 而是 Mat(12,R) 的一部分' if combined_full else '非满(<144)'}")

    # 独立交叉核：若真是 Mat(6,C) 的实形式，其在 End(12,R) 里的中心化子
    # (commutant) 应恰好 2 维（= C 自身），且其中存在元素 J 满足 J^2 = -scalar*I。
    log("")
    log("  交叉核：A_0|_{imS+imM} 在 End(12,R) 内的中心化子维数（预期 2，若真是 Mat(6,C)）")
    UtU_SM = U_SM.T * U_SM
    L_SM = UtU_SM.inv() * U_SM.T
    Bres_list = []
    for Bi in basis_mats:
        Bi_sym = sp.Matrix(N, N, lambda r, c, Bi=Bi: int(Bi[r, c]))
        Bres_list.append(L_SM * (Bi_sym * U_SM))
    # 取一组张成 72 维像空间的独立子集（用 rank 逐个加入）
    indep = []
    cur = sp.zeros(0, 144)
    for B in Bres_list:
        vec = sp.Matrix([[B[i, j] for i in range(12) for j in range(12)]])
        cand = sp.Matrix.vstack(cur, vec) if cur.rows else vec
        if cand.rank() > cur.rows:
            cur = cand
            indep.append(B)
        if len(indep) >= r_SM:
            break
    log(f"  取到 {len(indep)} 个线性独立的限制矩阵张成 72 维像（预期 72）")
    I12 = sp.eye(12)

    def commute_all(Cm):
        return all((Cm * B - B * Cm) == sp.zeros(12, 12) for B in indep)

    # 中心化子 = {C in Mat(12,Q) : C B = B C for all B in indep}；
    # 用线性系统求解（vec(CB-BC)=0 对每个 B 展开成关于 C 的 144 个未知数的线性方程）
    # vec(CB - BC) = (B^T ⊗ I - I ⊗ B) vec(C)（列主序 vec，用 kron 直接构造系数矩阵，
    # 避免 144 个符号的显式微分——纯速度优化，不改变所解的方程）
    I12sp = sp.eye(12)
    blocks = []
    for B in indep:
        Kb = sp.Matrix(sp.kronecker_product(B.T, I12sp) - sp.kronecker_product(I12sp, B))
        blocks.append(Kb)
    Amat = sp.Matrix.vstack(*blocks)
    centralizer_dim = 144 - Amat.rank()
    log(f"  中心化子维数（严格线性系统零空间）= {centralizer_dim} (预期 2，若 C(6) 假说成立)")
    log(f"  => {'与 Mat(6,C) 假说一致（中心化子恰2维=C自身）' if centralizer_dim == 2 else '与 Mat(6,C) 假说不一致（FAIL，照报）'}")
else:
    r_SM, dimSM, endSM = None, U_SM.cols, None
    log("跳过限制维数计算（im S ⊕ im M 本身不是 A_0-不变，前提不成立）")

# ---------------------------------------------------------------------------
# STEP 6b · 独立第二臂：若某块非满，用随机元特征多项式在该块上的因子重数
#           交叉核（sympy, 精确有理）
# ---------------------------------------------------------------------------
log()
log("STEP 6b · 独立第二臂（仅对未测出'满'的块跑）: 随机元限制的特征多项式因子分解")

import random as _rnd
_rnd.seed(20260922)


def random_A0_element():
    coeffs = [_rnd.randrange(-3, 4) for _ in range(NB)]
    Mm = np.zeros((N, N), dtype=object)
    for c, Bi in zip(coeffs, basis_mats):
        if c:
            Mm = Mm + c * Bi
    return Mm, coeffs


for name, U in (('im S', U_S), ('im M', U_M), ('D', U_D)):
    r, dimX, endX = results_Q2[name]
    if r == endX:
        log(f"  {name}: 已测得满 (Mat({int(dimX**0.5) if False else dimX},R) 若不可再约), 跳过独立臂"
            f"（满 => 中心=标量=1维 => 类型 R，无需再测）")
        continue
    if dimX == 0:
        continue
    Mm, coeffs = random_A0_element()
    UtU = U.T * U
    L = UtU.inv() * U.T
    Mm_sym = sp.Matrix(N, N, lambda rr, cc, Mm=Mm: int(Mm[rr, cc]))
    Bres = L * (Mm_sym * U)
    cp = Bres.charpoly()
    fac = sp.factor_list(cp.as_expr())
    log(f"  {name}: 随机元 (系数种子 20260922, 非零项数={sum(1 for c in coeffs if c)}) "
        f"限制矩阵特征多项式因子: {fac}")

# ---------------------------------------------------------------------------
# STEP 7 · Q3: e1, e2（200 维 A=<六字母,T_0> 的中心本原幂等元）
#          构造算法逐字复用 does_j_swap_the_two_central_idempotents.py
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 7 · Q3: A(200维,含T_0)的中心本原幂等元 e1,e2 —— 逐字复用二次解法")
log("=" * 78)

ALL_LETTERS = AXIAL_LETTERS + ['0']


def rref_frac(A):
    A = [row[:] for row in A]
    rows = len(A)
    cols = len(A[0]) if rows else 0
    piv = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        i = None
        for k in range(r, rows):
            if A[k][c] != 0:
                i = k
                break
        if i is None:
            continue
        A[r], A[i] = A[i], A[r]
        inv = Fraction(1, 1) / A[r][c]
        A[r] = [v * inv for v in A[r]]
        for k in range(rows):
            if k != r and A[k][c] != 0:
                f = A[k][c]
                A[k] = [A[k][j] - f * A[r][j] for j in range(cols)]
        piv.append(c)
        r += 1
    return A, piv


def matmul_frac(A, B):
    n = len(A)
    m = len(B[0])
    k = len(B)
    C = [[Fraction(0) for _ in range(m)] for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        Ci = C[i]
        for t in range(k):
            a = Ai[t]
            if a == 0:
                continue
            Bt = B[t]
            for j in range(m):
                if Bt[j]:
                    Ci[j] += a * Bt[j]
    return C


def rank_frac(A):
    _, piv = rref_frac(A)
    return len(piv)


def eq_frac(A, B):
    return all(A[i][j] == B[i][j] for i in range(len(A)) for j in range(len(A[0])))


def to_frac(Mm):
    return [[Fraction(int(Mm[i][j])) for j in range(Mm.shape[1])] for i in range(Mm.shape[0])]


def trace_frac(A):
    return sum(A[i][i] for i in range(len(A)))


def commutator_system_full(gens_np, letters):
    rows = []
    I = np.eye(N, dtype=np.int64)
    for a in letters:
        Tm = np.asarray(gens_np[a], dtype=object).astype(np.int64)
        Mk = np.kron(Tm, I) - np.kron(I, Tm.T)
        rows.append(Mk)
    return np.vstack(rows)


gens_np = {l: T[l] for l in ALL_LETTERS}
S_full = commutator_system_full(gens_np, ALL_LETTERS)
Sf = [[Fraction(int(v)) for v in row] for row in S_full]
R_, piv_ = rref_frac(Sf)
free = [c for c in range(N * N) if c not in piv_]
log(f"rank(commutator system of A) = {len(piv_)}, dim commutant(A) over Q = {len(free)} (预期 2)")

if len(free) != 2:
    log("ABORT Q3: A 的中心不是 2 维，e1/e2 构造前提不成立 (标记为 ⬜)")
    Q3_available = False
else:
    Q3_available = True
    basis_center = []
    for f in free:
        v = [Fraction(0)] * (N * N)
        v[f] = Fraction(1)
        for r, c in enumerate(piv_):
            v[c] = -R_[r][f]
        basis_center.append([[v[i * N + j] for j in range(N)] for i in range(N)])

    Ifr = [[Fraction(1 if i == j else 0) for j in range(N)] for i in range(N)]
    z = None
    for B in basis_center:
        offdiag = any(B[i][j] != 0 for i in range(N) for j in range(N) if i != j)
        diagvar = len({B[i][i] for i in range(N)}) > 1
        if offdiag or diagvar:
            z = B
            break
    zz = matmul_frac(z, z)
    alpha = beta = None
    for i in range(N):
        for j in range(N):
            for k in range(N):
                for l in range(N):
                    det = z[i][j] * Ifr[k][l] - z[k][l] * Ifr[i][j]
                    if det != 0:
                        alpha = (zz[i][j] * Ifr[k][l] - zz[k][l] * Ifr[i][j]) / det
                        beta = (z[i][j] * zz[k][l] - z[k][l] * zz[i][j]) / det
                        break
                if alpha is not None:
                    break
            if alpha is not None:
                break
        if alpha is not None:
            break
    lhs = [[zz[i][j] - alpha * z[i][j] - beta * Ifr[i][j] for j in range(N)] for i in range(N)]
    quad_ok = all(lhs[i][j] == 0 for i in range(N) for j in range(N))
    log(f"z^2 = ({alpha}) z + ({beta}) I : {'holds exactly' if quad_ok else 'DOES NOT HOLD -- ABORT'}")
    if not quad_ok:
        Q3_available = False
    else:
        disc = alpha * alpha + 4 * beta
        import math
        num, den = disc.numerator, disc.denominator
        sr_num = math.isqrt(num) if num >= 0 else -1
        sr_den = math.isqrt(den) if den >= 0 else -1
        if num < 0 or sr_num * sr_num != num or sr_den * sr_den != den:
            log("discriminant not a rational square -- ABORT Q3")
            Q3_available = False
        else:
            sq = Fraction(sr_num, sr_den)
            lam1, lam2 = (alpha + sq) / 2, (alpha - sq) / 2
            e1 = [[(z[i][j] - lam2 * Ifr[i][j]) / (lam1 - lam2) for j in range(N)] for i in range(N)]
            e2 = [[Ifr[i][j] - e1[i][j] for j in range(N)] for i in range(N)]
            e1e1 = matmul_frac(e1, e1)
            e2e2 = matmul_frac(e2, e2)
            e1e2 = matmul_frac(e1, e2)
            zero = [[Fraction(0)] * N for _ in range(N)]
            G2ok = eq_frac(e1e1, e1) and eq_frac(e2e2, e2) and eq_frac(e1e2, zero)
            r1 = rank_frac([row[:] for row in e1])
            r2 = rank_frac([row[:] for row in e2])
            log(f"e1^2=e1,e2^2=e2,e1e2=0: {'PASS' if G2ok else 'FAIL'}; rank(e1)={r1}, rank(e2)={r2} (预期 10,10)")
            bad = []
            for a in ALL_LETTERS:
                Tf = to_frac(np.asarray(gens_np[a], dtype=object).astype(np.int64))
                if not eq_frac(matmul_frac(e1, Tf), matmul_frac(Tf, e1)):
                    bad.append(a)
            log(f"e1 central in A (7 generators): {'PASS' if not bad else 'FAIL at ' + str(bad)}")
            if not (G2ok and r1 == 10 and r2 == 10 and not bad):
                log("e1/e2 复现未通过全部核验 -- 后续 Q3 数值标 ⬜")
                Q3_available = False

if Q3_available:
    # ---- Q3a: dim(e_i A_0 e_j) ----
    log("")
    log("Q3a: dim(e_i A_0 e_j), i,j in {1,2}")

    def restricted_dim_eAe(ei, ej):
        flat = []
        for Bi in basis_mats:
            Bf = to_frac(Bi)
            prod = matmul_frac(matmul_frac(ei, Bf), ej)
            flat.append([prod[r][c] for r in range(N) for c in range(N)])
        return rank_frac(flat)

    d11 = restricted_dim_eAe(e1, e1)
    d22 = restricted_dim_eAe(e2, e2)
    d12 = restricted_dim_eAe(e1, e2)
    d21 = restricted_dim_eAe(e2, e1)
    total = d11 + d22 + d12 + d21
    log(f"  dim(e1 A_0 e1) = {d11}")
    log(f"  dim(e2 A_0 e2) = {d22}")
    log(f"  dim(e1 A_0 e2) = {d12}")
    log(f"  dim(e2 A_0 e1) = {d21}")
    log(f"  sum = {total} (<= dim A_0={NB} ? {'YES' if total <= NB else 'NO -- 不配平'})")
    log(f"  配平核验（sum 是否恰好覆盖 A_0 的一个分解，即 sum==dim A_0）: "
        f"{'恰好相等' if total == NB else '不相等（四块之和 %d vs dim A_0 %d，差 %d，说明 e_i A_0 e_j 之间有重叠或 A_0 未被四块耗尽——两者都可能）' % (total, NB, NB - total)}")

    # ---- Q3b: dim(im e_i ∩ {im S, im M, D}) ----
    log("")
    log("Q3b: dim(im e_i ∩ X), i in {1,2}, X in {im S, im M, D}")

    def colspace_frac_to_sym(e_frac):
        Mm = sp.Matrix(N, N, lambda r, c: sp.Rational(e_frac[r][c].numerator, e_frac[r][c].denominator))
        return sp.Matrix.hstack(*Mm.columnspace())

    U_e1 = colspace_frac_to_sym(e1)
    U_e2 = colspace_frac_to_sym(e2)
    log(f"  dim im e1 = {U_e1.cols}, dim im e2 = {U_e2.cols} (预期各 10)")

    inter_table = {}
    for ename, Ue in (('e1', U_e1), ('e2', U_e2)):
        for xname, Ux in (('im S', U_S), ('im M', U_M), ('D', U_D)):
            rA, rB = Ue.rank(), Ux.rank()
            rAB = sp.Matrix.hstack(Ue, Ux).rank()
            dim_int = rA + rB - rAB
            inter_table[(ename, xname)] = dim_int
            log(f"  dim(im {ename} ∩ {xname}) = {dim_int}")

    row_e1 = sum(inter_table[('e1', x)] for x in ('im S', 'im M', 'D'))
    row_e2 = sum(inter_table[('e2', x)] for x in ('im S', 'im M', 'D'))
    log(f"  行和: im e1 交三者之和 = {row_e1} (vs dim im e1=10) ; im e2 交三者之和 = {row_e2} (vs dim im e2=10)")
else:
    log("Q3 数值：⬜ 未测（e1/e2 复现前提未通过）")

# ---------------------------------------------------------------------------
# STEP 8 · F3 证伪臂（预注册，先写后跑；FAIL 照报不模糊）
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 8 · F3 预注册证伪臂")
log("=" * 78)
log("F1: dim A_0 == 73 (复现闸)                       -- 见 STEP 1")
log("F2: dim Z(A_0) == 3 (复现闸)                      -- 见 STEP 2")
log("F3: 预期 A_0 ≅ Mat(6,R)+Mat(6,R)+R, 即 73=36+36+1, 根为0。")
log("    预期至少一条断言会失败——尤其是'根为0'这一格（生成元全幂零 T_a^2=0）。")

F1_pass = ok_F1
F2_pass = ok_F2
F3_pred_rad0 = (rad_dim == 0)
F3_pred_36_36_1 = (results_Q2['im S'][0] == 36 and results_Q2['im M'][0] == 36
                   and results_Q2['D'][0] == 1 and rad_dim == 0)
log(f"F1 dim A_0==73                : {'PASS' if F1_pass else 'FAIL'}")
log(f"F2 dim Z(A_0)==3               : {'PASS' if F2_pass else 'FAIL'}")
log(f"F3a 根为0 (rad(A_0)==0)        : {'PASS' if F3_pred_rad0 else 'FAIL -- 实测 dim rad(A_0)=%d' % rad_dim}")
log(f"F3b 73=36+36+1 精确命中        : {'PASS' if F3_pred_36_36_1 else 'FAIL (照报不模糊，见 STEP 4/6 的完整读数)'}")

# ---------------------------------------------------------------------------
# 总表
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("VERDICT 总表")
log("=" * 78)
log(f"Q1  dim rad(A_0) = {rad_dim} (双素数: {rad_dims})")
log(f"    候选 Wedderburn 方案（枚举）: {uniq_candidates if uniq_candidates else '无解'}")
log(f"    实测限制维数 -> im S: {results_Q2['im S'][0]}/{results_Q2['im S'][2]}, "
    f"im M: {results_Q2['im M'][0]}/{results_Q2['im M'][2]}, D: {results_Q2['D'][0]}/{results_Q2['D'][2]}")
log(f"Q2  full(im S)={full_S}, full(im M)={full_M}, dim(A_0|_D)={dimA0_D}")
log(f"    追问: im S⊕im M(12维合并) A_0-不变: {'PASS' if not bad_SM else 'FAIL'}; "
    f"dim(A_0|_{{S+M合并}})={r_SM} (72=C(6)? {'YES' if r_SM == 72 else 'NO/⬜'})")
if Q3_available:
    log(f"Q3  dim(e1A0e1)={d11}, dim(e2A0e2)={d22}, dim(e1A0e2)={d12}, dim(e2A0e1)={d21}, sum={total}")
    log(f"    交叉表: {inter_table}")
else:
    log("Q3  ⬜ 未测（e1/e2 复现前提未通过）")
log(f"F1/F2/F3: {F1_pass}/{F2_pass}/rad0={F3_pred_rad0},精确36_36_1={F3_pred_36_36_1}")

flush_log()
