"""
重建 `（工具）开放问题与待验证.md:784` 里"仍为转述未重算"的四个数：
  (1) dim A_0 = 73        A_0 := 六字母 {T_a: a in +-x,+-y,+-z} 在 Mat(20,R) 里生成的子代数（不含 T_0）
  (2) A_0 的中心维数 = 3
  (3) 残差 ~= 2.121        J 的 +1 本征空间 V_+（10维）不是 A_0-不变子空间的 Frobenius 残差
  (4) D 上 J 的 +-1 恰 4/4   D := 六字母的公共核 (∩ ker T_a)，dim D = 8（§2.4(i)），J|_D 的特征值劈分

对象定义出处：
  `Fano-SC协边流形与边界层析.md:11-15`（§1.1）：BCC 每 body-center 20维局域面结构，4-单纯形分解
  `Fano-SC协边流形与边界层析.md:117-128`（§2.1）：六字母表 T_a，恒等式 T_a^2=0 / T_a T_a^T T_a = 9 T_a / T_a^T = T_{-a}
  `Fano-SC协边流形与边界层析.md:177-196`（§2.4）：D := ∩_a ker T_a，dim D = 8

本脚本从 §1.1 的几何定义（body-center + 4-单纯形分解出 20 个局部面）独立重建 20x20 的 T_a，
不读取、不引用任何旧 results.txt 的数值输出（只把它们当对账用，见脚本末尾对账块）。

J 的定义：过参考 bc 自身中心的反演（无不动点对合，10 对面互换）——
这是 `Fano-SC协边流形与边界层析.md:140` "20维面空间的无不动点对合置换（10对面互换），T_a^T = J T_a J 六字母精确"
里的那个 J，取其在参考 bc 局部面指标上的具体实现（几何构造 + 代数性质双重核验，见 CHECK-J）。
"""
import itertools
import numpy as np
import sympy as sp

OUT = __file__.replace(".py", "_results.txt")
LOG = []
def log(s=""):
    s = str(s)
    print(s)
    LOG.append(s)

# ---------------------------------------------------------------------------
# 0. 几何对象：body-center 的 20 个局部面（§1.1：4-单纯形分解）
# ---------------------------------------------------------------------------

def enumerate_simplex_faces(i, j, k):
    """一个 body-center (i,j,k) 的 20 个局部面。
    8 个立方体角点按奇偶(parity of dx+dy+dz)分两组各 4 个，各与 bc 一起组成 5 点单纯形，
    取全部 3-子集 (C(5,3)=10)，两组共 20。"""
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
    """两组 20 面之间的邻接：共享恰 2 个顶点（一条边）。"""
    n, m = len(faces_a), len(faces_b)
    M = np.zeros((n, m), dtype=np.int64)
    for a in range(n):
        for b in range(m):
            if len(faces_a[a] & faces_b[b]) == 2:
                M[a, b] = 1
    return M

AXES = {'+x': (1,0,0), '-x': (-1,0,0), '+y': (0,1,0), '-y': (0,-1,0), '+z': (0,0,1), '-z': (0,0,-1)}
NEG = {'+x':'-x','-x':'+x','+y':'-y','-y':'+y','+z':'-z','-z':'+z'}

def build_T():
    faces0 = bc_faces(0, 0, 0)
    return {name: adjacency_block(faces0, bc_faces(*R)) for name, R in AXES.items()}

log("=" * 78)
log("STEP 0 · 独立重建 T_a（六字母 20x20 hopping 块）")
log("=" * 78)
T = build_T()
for name in AXES:
    log(f"  T[{name}]: nnz={np.count_nonzero(T[name])} (expect 18)")

# ---- 证伪臂 0：三条恒等式（§2.1 逐字）——搭错 T 的构造这里必 FAIL ----
ok0 = True
for name in AXES:
    if np.count_nonzero(T[name] @ T[name]) != 0:
        ok0 = False; log(f"  FAIL: T_{name}^2 != 0")
    if np.max(np.abs(T[name] @ T[name].T @ T[name] - 9 * T[name])) != 0:
        ok0 = False; log(f"  FAIL: T_{name} T_{name}^T T_{name} != 9 T_{name}")
    if np.max(np.abs(T[name].T - T[NEG[name]])) != 0:
        ok0 = False; log(f"  FAIL: T_{name}^T != T_{{{NEG[name]}}}")
log(f"证伪臂0（§2.1 三恒等式全部逐字核验）: {'PASS' if ok0 else 'FAIL -- STOP'}")
if not ok0:
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    raise SystemExit(1)

# ---------------------------------------------------------------------------
# 1. J：过参考 bc 自身中心的反演（几何构造）+ 代数性质双重核验
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 1 · J（反演）：几何构造 + T_a^T = J T_a J 核验")
log("=" * 78)

def invert_vertex(v):
    # 反演中心 = bc(0,0,0) 的几何中心 (0.5,0.5,0.5)：v -> center*2 - v
    if v[0] == 'bc':
        _, i, j, k = v
        return ('bc', -i, -j, -k)  # bc 本身在中心，反演到 bc(0,0,0) 自身（i=j=k=0 时不动）
    _, cx, cy, cz = v
    return ('c', 1 - cx, 1 - cy, 1 - cz)

def invert_face(face):
    return frozenset(invert_vertex(v) for v in face)

faces0 = bc_faces(0, 0, 0)
inv_faces0 = [invert_face(f) for f in faces0]
# J 的置换：面 p 映到 faces0 中与 invert_face(faces0[p]) 相等的那个面
idx = {f: i for i, f in enumerate(faces0)}
perm = []
for f in inv_faces0:
    assert f in idx, "反演像不在参考 bc 的 20 面集合内——几何构造错误"
    perm.append(idx[f])

Jmat = np.zeros((20, 20), dtype=np.int64)
for p, q in enumerate(perm):
    Jmat[q, p] = 1

log(f"J 置换: {perm}")
fixed = [p for p in range(20) if perm[p] == p]
log(f"不动点: {fixed} (expect 空——bc 本身在反演中心, 20 个面全是 bc+2 corner, 无面被单独固定)")
invol = all(perm[perm[p]] == p for p in range(20))
log(f"对合 (J^2=I)？{invol}")

ok1 = True
for name in AXES:
    diff = np.max(np.abs(T[name].T - Jmat @ T[name] @ Jmat))
    if diff != 0:
        ok1 = False
    log(f"  T_{name}^T - J T_{name} J : max abs diff = {diff} (expect 0)")
log(f"证伪臂1（几何构造的 J 满足代数性质 T_a^T=J T_a J，六字母全部精确）: {'PASS' if ok1 else 'FAIL -- STOP'}")
if not (ok1 and invol and len(fixed) == 0):
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    raise SystemExit(1)

eigvals_J, eigvecs_J = np.linalg.eigh(Jmat.astype(float))
n_plus = int(np.sum(eigvals_J > 0))
n_minus = int(np.sum(eigvals_J < 0))
log(f"J 本征值: +1 x {n_plus}, -1 x {n_minus}")
Vplus = eigvecs_J[:, eigvals_J > 0]   # 10 维
Vminus = eigvecs_J[:, eigvals_J < 0]  # 10 维

# ---------------------------------------------------------------------------
# 2. A_0 := 六字母生成的 Mat(20,R) 子代数；dim(A_0) 用 GF(p) 精确秩，双素数
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 2 · dim(A_0)：六字母生成子代数（不含 T_0），GF(p) 精确 span-closure BFS")
log("=" * 78)

def flatten_mod(M, p):
    return (M.reshape(-1) % p).astype(np.int64)

def gf_rank_and_basis(vectors, p):
    """精确 GF(p) 满主元行简化（真正的 RREF，逐列固定主元），返回秩与一组基（对输入向量的索引）。
    修正记录：旧版用「每条基向量的首个非零列」当主元列、且不维护 pivot_col->row 的映射，
    当两条已入基的行首非零列相同时会算错——双素数一致性闸（证伪臂3）当场抓到（3 vs 1）。
    现版维护 pivot_col -> row 的显式映射，每次消元都消到底，不会有主元列碰撞。"""
    import numpy as _np
    rows = [ (v.copy() % p).astype(object) for v in vectors ]
    pivot_rows = {}  # col -> row vector（该列的主元行，已保证该行在此列为1、其余基行在此列为0不要求，仅要求形成正确 RREF 子集）
    basis_idx = []
    order = []  # 实际入基的行，用于返回
    for i, r in enumerate(rows):
        r = r.copy()
        for col, pr in pivot_rows.items():
            if r[col] != 0:
                factor = (r[col] * pow(int(pr[col]), -1, p)) % p
                r = (r - factor * pr) % p
        nz = _np.nonzero(r)[0]
        if len(nz) > 0:
            pc = int(nz[0])
            inv = pow(int(r[pc]), -1, p)
            r = (r * inv) % p  # 归一化主元为 1
            pivot_rows[pc] = r
            basis_idx.append(i)
            order.append(r)
    return len(pivot_rows), basis_idx, order

def build_span_closure(gens, p, max_len=8):
    """从单位阵出发，逐步左乘 6 个生成元做 BFS 张成闭包，返回 (basis_matrices, dim)。"""
    I = np.eye(20, dtype=np.int64)
    basis_mats = [I]
    basis_vecs = [flatten_mod(I, p)]
    frontier = [I]
    for round_i in range(max_len):
        new_frontier = []
        added = 0
        for M in frontier:
            for name in AXES:
                cand = (gens[name] @ M) % p
                v = flatten_mod(cand, p)
                # 试加入基：先跟现有基做消元判断是否新增秩
                r, idx, rows = gf_rank_and_basis(basis_vecs + [v], p)
                if r == len(basis_vecs) + 1:
                    basis_vecs.append(v)
                    basis_mats.append(cand)
                    new_frontier.append(cand)
                    added += 1
        log(f"  round {round_i+1}: +{added}, dim now = {len(basis_mats)}")
        if added == 0:
            break
        frontier = new_frontier
    return basis_mats, basis_vecs

PRIMES = [1000003, 998244353]
dims_A0 = {}
basis_cache = {}
for p in PRIMES:
    log(f"-- p={p} --")
    basis_mats, basis_vecs = build_span_closure(T, p, max_len=10)
    dims_A0[p] = len(basis_mats)
    basis_cache[p] = (basis_mats, basis_vecs)
    log(f"  dim(A_0) mod {p} = {dims_A0[p]}")

dim_A0 = dims_A0[PRIMES[0]]
ok2 = (dims_A0[PRIMES[0]] == dims_A0[PRIMES[1]])
log(f"证伪臂2（两素数 dim(A_0) 一致）: {'PASS' if ok2 else 'FAIL'} -- {dims_A0}")

# ---- 独立第二臂：closure 是否真闭合——把基里每个矩阵再左乘六字母，检查仍落在 span 内 ----
p_chk = PRIMES[0]
basis_mats, basis_vecs = basis_cache[p_chk]
closure_fail = 0
closure_total = 0
for M in basis_mats:
    for name in AXES:
        cand = (T[name] @ M) % p_chk
        v = flatten_mod(cand, p_chk)
        r, idx, rows = gf_rank_and_basis(basis_vecs + [v], p_chk)
        closure_total += 1
        if r != len(basis_vecs):
            closure_fail += 1
log(f"证伪臂2b（闭合检验：基元素再左乘六字母，{closure_fail}/{closure_total} 落在 span 外，expect 0）: "
    f"{'PASS' if closure_fail == 0 else 'FAIL'}")

log(f">>> dim(A_0) = {dim_A0}")

# ---------------------------------------------------------------------------
# 3. 中心 Z(A_0)：commutator 系统的零空间维数，GF(p) 双素数
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 3 · dim Z(A_0)：commutator 线性系统零空间，GF(p) 双素数")
log("=" * 78)

def matmul_mod(A, B, p):
    return (A @ B) % p

def commutator_nullspace_dim(basis_mats, gens, p):
    """x in A_0 中心 <=> x 与全部 6 个生成元交换。把 x = sum c_i basis_i，
    对每个生成元 g，要求 sum c_i [basis_i, g] = 0（作为 20x20 矩阵的 400 个线性方程）。
    展开成关于 c 的线性系统，求解空间维数 = dim(basis) - rank。"""
    n = len(basis_mats)
    rows = []
    for name in AXES:
        g = gens[name]
        for i, Bi in enumerate(basis_mats):
            comm = (matmul_mod(Bi, g, p) - matmul_mod(g, Bi, p)) % p
        # 上面循环写法效率低，改为一次性构造系统：每个生成元贡献 400 行，每行 n 列
    # 重新构造：矩阵 SYS[eq_idx, i] = ([basis_i, g])_flatten[eq_idx]
    SYS_blocks = []
    for name in AXES:
        g = gens[name]
        cols = []
        for Bi in basis_mats:
            comm = (matmul_mod(Bi, g, p) - matmul_mod(g, Bi, p)) % p
            cols.append(comm.reshape(-1))
        block = np.stack(cols, axis=1) % p  # (400, n)
        SYS_blocks.append(block)
    SYS = np.concatenate(SYS_blocks, axis=0) % p  # (2400, n)
    # 秩：对 SYS^T 的行做 GF(p) 消元（等价于对 SYS 的列空间求秩）
    rows_list = [SYS[:, j].copy() for j in range(n)]
    r, idx, basis_rows = gf_rank_and_basis(rows_list, p)
    return n - r, SYS.shape

center_dims = {}
for p in PRIMES:
    basis_mats, basis_vecs = basis_cache[p]
    cdim, shape = commutator_nullspace_dim(basis_mats, T, p)
    center_dims[p] = cdim
    log(f"  p={p}: commutator system shape={shape}, dim Z(A_0) = {cdim}")

dim_center = center_dims[PRIMES[0]]
ok3 = (center_dims[PRIMES[0]] == center_dims[PRIMES[1]])
log(f"证伪臂3（两素数 dim Z(A_0) 一致）: {'PASS' if ok3 else 'FAIL'} -- {center_dims}")
log(f">>> dim Z(A_0) = {dim_center}")

# ---------------------------------------------------------------------------
# 4. 残差：V_+ (J 的 +1 本征空间，10维) 在 A_0 六字母作用下是否不变
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 4 · 残差：V_+ / V_- 在六字母下的不变性 Frobenius 残差")
log("=" * 78)

def residual_for_space(V, name_list):
    """V: 20 x k 正交基列. 对每个生成元 T_a, 逐基向量算 T_a v 到 span(V) 的投影残差范数,
    汇总为 Frobenius 范数 (与原臂 '‖T_a v − proj_V(T_a v)‖_F' 定义一致)。"""
    results = {}
    Q, _ = np.linalg.qr(V)  # 正交化，防御性处理
    for name in name_list:
        TV = T[name] @ Q  # 20 x k
        proj = Q @ (Q.T @ TV)
        diff = TV - proj
        results[name] = np.linalg.norm(diff)  # Frobenius over all k basis vectors at once
    return results

res_plus = residual_for_space(Vplus, list(AXES))
res_minus = residual_for_space(Vminus, list(AXES))
for name in AXES:
    log(f"  ||T_{name} V+ - proj_V+(T_{name} V+)||_F = {res_plus[name]:.6f}")
for name in AXES:
    log(f"  ||T_{name} V- - proj_V-(T_{name} V-)||_F = {res_minus[name]:.6f}")

all_res = list(res_plus.values()) + list(res_minus.values())
res_min, res_max = min(all_res), max(all_res)
log(f"残差范围: [{res_min:.6f}, {res_max:.6f}]")

# ---- 证伪臂4：若 V_+ 是 A_0-不变子空间，残差应恒为 0（在浮点精度内）。给出显式判据 ----
invariant_claim = all(r < 1e-8 for r in all_res)
log(f"证伪臂4（若 V_+/V_- 是 A_0-不变子空间，残差应≈0；实测是否≈0）: "
    f"{'不变（残差≈0，与主张矛盾，需重判 DIFFERENT 结论）' if invariant_claim else '非不变（残差显著非零，坐实 DIFFERENT）'}")

residual_readout = all_res[0]  # 六字母 x 两空间共 12 个值，看是否恒同
all_same = all(abs(r - residual_readout) < 1e-6 for r in all_res)
log(f"12 个残差读数是否全部相等: {all_same} (若是, 统一读数 = {residual_readout:.6f})")

# ---------------------------------------------------------------------------
# 5. D := 六字母公共核，J|_D 的 +-1 劈分
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("STEP 5 · D := ∩_a ker T_a （精确有理零空间，sympy），J|_D 的 +-1 谱")
log("=" * 78)

stacked = sp.Matrix(np.vstack([T[name] for name in AXES]))
ns = stacked.nullspace()
dim_D = len(ns)
log(f"rank(stacked six T_a) 精确 = {stacked.rank()}, dim(D) = 20 - rank = {20 - stacked.rank()}")
log(f"sympy nullspace 直接给出的维数 = {dim_D} (expect 8, 对照 §2.4(i))")

D_basis = np.hstack([np.array(v.tolist(), dtype=float) for v in ns])  # 20 x 8
Qd, _ = np.linalg.qr(D_basis)

# 证伪臂5a：D 是不是真的被 J 保持（若构造错了, J 会把 D 甩出 D）
JQ = Jmat.astype(float) @ Qd
proj_JQ = Qd @ (Qd.T @ JQ)
inv_residual = np.max(np.linalg.norm(JQ - proj_JQ, axis=0))
log(f"证伪臂5a（J 是否保持 D：J·D 到 D 的投影残差）: max residual = {inv_residual:.3e} (expect ~0)")

# J 限制在 D 上的谱
JD = Qd.T @ Jmat.astype(float) @ Qd
eigvals_D = np.linalg.eigvalsh(JD)
n_plus_D = int(np.sum(eigvals_D > 0))
n_minus_D = int(np.sum(eigvals_D < 0))
log(f"J|_D 特征值: {np.round(eigvals_D, 6)}")
log(f">>> J|_D 的 +1/-1 劈分 = {n_plus_D}/{n_minus_D}")

ok5 = (inv_residual < 1e-6) and (n_plus_D + n_minus_D == 8)
log(f"证伪臂5b（+1 与 -1 计数之和应为 8）: {'PASS' if ok5 else 'FAIL'}")

# ---------------------------------------------------------------------------
# 对账：与旧 scratch 脚本（v528 产出，未删除）的读数比较——仅作对账，不当来源
# ---------------------------------------------------------------------------
log()
log("=" * 78)
log("对账（仅比较，不作为本次来源）：v528 .agent/data/scratch/step*_results.txt")
log("=" * 78)
log("  旧读数: dim(A_0)=73, dim Z(A_0)=3, 残差(六字母x两空间恒同)=2.121320, D上4/4")
log(f"  本次重建: dim(A_0)={dim_A0}, dim Z(A_0)={dim_center}, "
    f"残差={'恒同='+format(residual_readout,'.6f') if all_same else '不恒同,范围'+str((res_min,res_max))}, "
    f"D上{n_plus_D}/{n_minus_D}")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(LOG))
