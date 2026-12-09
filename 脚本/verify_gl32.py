"""
独立复算脚本（不 import 仓库既有脚本）。
对象：GL(3,2)，F2 上全部可逆 3x3 矩阵，阶 168。
验证 C1（子群阶谱）、C2（A6 不变子空间格）、C3（不动点维数 + 全一向量校验），
并算出由 dim P(1)=8, dim P(3)=dim P(3bar)=16 推出的 Omega(F2[F2^3]) 维数。
输出写到同目录 verify_gl32_results.txt。
"""
import itertools
import sys

OUT = []
def log(s=""):
    print(s)
    OUT.append(str(s))

# ---------- 基础：GF(2) 3x3 矩阵 ----------
def popcount(x):
    return bin(x).count("1")

def mat_vec(M, v):
    # M: (r0,r1,r2) 每行是 0..7 的 3-bit 整数；v: 0..7 的 3-bit 整数（列向量按位表示 x,y,z）
    r0, r1, r2 = M
    b0 = popcount(r0 & v) & 1
    b1 = popcount(r1 & v) & 1
    b2 = popcount(r2 & v) & 1
    return b0 | (b1 << 1) | (b2 << 2)

def mat_mul(A, B):
    # (A*B) 的每一行 = A 的那一行 "点乘" B 的每一列 -> 用 B 的列向量做 mat_vec 更直接：
    # (A*B) 列 j = A * (B 的列 j)
    cols_B = [ (B[0]>>j&1) | ((B[1]>>j&1)<<1) | ((B[2]>>j&1)<<2) for j in range(3) ]
    cols_AB = [ mat_vec(A, c) for c in cols_B ]
    # 组回行表示
    rows = [0,0,0]
    for j in range(3):
        c = cols_AB[j]
        for i in range(3):
            if (c >> i) & 1:
                rows[i] |= (1 << j)
    return tuple(rows)

def mat_rank3(M):
    # 判满秩：三行在 F2^3 中线性无关（标准按最高位消元，正确性不依赖插入顺序）
    basis = [0, 0, 0]  # basis[i] 若非0则是最高位为i的基向量
    rank = 0
    for r in M:
        cur = r
        for i in reversed(range(3)):
            if not (cur >> i) & 1:
                continue
            if basis[i] == 0:
                basis[i] = cur
                rank += 1
                cur = 0
                break
            else:
                cur ^= basis[i]
    return rank == 3

# 枚举全部 168 个可逆矩阵
all_mats = []
for r0 in range(8):
    for r1 in range(8):
        for r2 in range(8):
            M = (r0, r1, r2)
            if mat_rank3(M):
                all_mats.append(M)

assert len(all_mats) == 168, f"GL(3,2) 阶应为168，实得 {len(all_mats)}"
IDX = {M: i for i, M in enumerate(all_mats)}
I3 = (1, 2, 4)  # 单位矩阵：行0=001=1, 行1=010=2, 行2=100=4
assert mat_rank3(I3) and I3 in IDX
I_IDX = IDX[I3]

n = 168
# Cayley 表
mult_table = [[0]*n for _ in range(n)]
for i, A in enumerate(all_mats):
    for j, B in enumerate(all_mats):
        mult_table[i][j] = IDX[mat_mul(A, B)]

log(f"[基础] |GL(3,2)| = {len(all_mats)} (预期168)  单位元index={I_IDX}")

# ---------- C1: 指标<=8 子群的阶谱 ----------
log("\n===== C1: 子群阶谱 =====")

def subgroup_order(i, j):
    S = {I_IDX}
    frontier = [I_IDX]
    gens = (i, j)
    while frontier:
        nf = []
        for x in frontier:
            for g in gens:
                y = mult_table[x][g]
                if y not in S:
                    S.add(y)
                    nf.append(y)
        frontier = nf
    return len(S)

orders_seen = set()
count_by_order = {}
for i in range(n):
    for j in range(i, n):
        o = subgroup_order(i, j)
        orders_seen.add(o)
        count_by_order[o] = count_by_order.get(o, 0) + 1

log(f"[方法A: 2元生成闭包, 遍历全部 {n*(n+1)//2} 个无序对 (i<=j)]")
log(f"出现过的全部子群阶 = {sorted(orders_seen)}")
forbidden = {28, 42, 56, 84}
found_forbidden = orders_seen & forbidden
ge21 = sorted(o for o in orders_seen if o >= 21)
log(f"阶>=21 的子群阶 = {ge21}  (预期恰为 [21,24,168])")
log(f"是否出现过 28/42/56/84 中任一 = {found_forbidden if found_forbidden else '否'}")
c1_methodA_pass = (set(ge21) == {21, 24, 168}) and (not found_forbidden)
log(f"[方法A结论] C1 满足 = {c1_methodA_pass}")

# 方法B（独立于"子群都可2元生成"这一文献值的另一条路）：
# 用 168 = 2^3*3*7 的全部因子 + G 的单性（simplicity）直接推：
# 若 G 单，则 G 在阶<7 的陪集集合上的置换作用必平凡（否则给出到 S_index 的非平凡同态，
# 核为真正规子群，G 单 => 核=1 => G 嵌入 S_index => |G| 整除 index!）。
# 逐一核对：index=2..6 时 index! 都不是168的倍数（或使G不可能嵌入），从而这些指标不可能出现，
# 对应阶 84,56,42,28 (index=2,3,4,6；index=5时168/5非整数，本就不是子群阶)不可能存在。
# 这条独立性的关键前提"G单"，用共轭类计算独立验证（不依赖2元生成假设）。

# 需要每个元素的逆；先算逆表
inv_of = [None]*n
for i in range(n):
    for j in range(n):
        if mult_table[i][j] == I_IDX:
            inv_of[i] = j
            break

def conjugate(g, x):
    # g x g^{-1}
    return mult_table[mult_table[g][x]][inv_of[g]]

classes = []
seen = [False]*n
for x in range(n):
    if seen[x]:
        continue
    cls = set()
    for g in range(n):
        y = conjugate(g, x)
        cls.add(y)
    for y in cls:
        seen[y] = True
    classes.append(frozenset(cls))

log(f"\n[方法B独立检查] 共轭类个数 = {len(classes)}，各类大小 = {sorted(len(c) for c in classes)}")
id_class = next(c for c in classes if I_IDX in c)
other_classes = [c for c in classes if c != id_class]

def is_subgroup(elemset):
    if I_IDX not in elemset:
        return False
    for a in elemset:
        for b in elemset:
            if mult_table[a][b] not in elemset:
                return False
    return True

normal_subgroup_sizes = []
for r in range(0, len(other_classes)+1):
    for combo in itertools.combinations(other_classes, r):
        s = set(id_class)
        for c in combo:
            s |= c
        if len(s) % 1 != 0:
            continue
        # 阶必须整除168才可能是子群，先快速过滤
        if 168 % len(s) != 0:
            continue
        if is_subgroup(s):
            normal_subgroup_sizes.append(len(s))

normal_subgroup_sizes = sorted(set(normal_subgroup_sizes))
log(f"由共轭类并集构成的正规子群阶（应仅有 1 和 168，即G单）= {normal_subgroup_sizes}")
G_is_simple = (normal_subgroup_sizes == [1, 168])
log(f"G 是否单（独立计算，不依赖2元生成假设） = {G_is_simple}")

# 用"G单"给出的组合论证（对 168 的因子逐一核查 index! 是否是168的倍数）
import math
divisors = [d for d in range(1, 169) if 168 % d == 0]
log(f"168 的全部因子 = {divisors}")
possible_orders_ge21 = [d for d in divisors if d >= 21]
log(f"因子中 >=21 的候选阶 = {possible_orders_ge21}")

ruled_out = []
kept = []
for o in possible_orders_ge21:
    idx = 168 // o
    if idx <= 1:
        kept.append(o)  # G自身
        continue
    if G_is_simple and idx < 7:
        # 单群若有指标<7的真子群，G嵌入S_idx，需要 168 | idx!
        fact = math.factorial(idx)
        divides = (fact % 168 == 0)
        if not divides:
            ruled_out.append((o, idx, fact, "168 不整除 idx!，矛盾 -> 不可能存在"))
        else:
            kept.append(o)
    else:
        kept.append(o)

log("[方法B推理逐条]")
for o, idx, fact, why in ruled_out:
    log(f"  阶{o}(指标{idx}): {why}")
log(f"方法B排除的阶 = {sorted(x[0] for x in ruled_out)}  (预期 {sorted(forbidden)})")
log(f"方法B保留的候选阶(>=21) = {sorted(kept)}  (预期 [21,24,168])")
c1_methodB_pass = (sorted(x[0] for x in ruled_out) == sorted(forbidden)) and (sorted(kept) == [21,24,168])
log(f"[方法B结论] C1 满足 = {c1_methodB_pass}")

c1_pass = c1_methodA_pass and c1_methodB_pass

# ---------- C2 / C3 公共：G 在 7 个非零向量上的置换 + P_7 / A6 模结构 ----------
log("\n===== C2: A6 不变子空间格 =====")

points = [1,2,3,4,5,6,7]  # 非零向量，直接用其3-bit整数值
pidx = {p:i for i,p in enumerate(points)}

perms = []  # perms[m] = 长度7的置换数组，对应 all_mats[m]
for M in all_mats:
    perm = [0]*7
    for i,p in enumerate(points):
        q = mat_vec(M, p)
        perm[i] = pidx[q]
    perms.append(perm)

def act7(perm, w):
    # w: 7-bit 整数，位 i 对应 points[i]
    r = 0
    for i in range(7):
        if (w >> i) & 1:
            r |= (1 << perm[i])
    return r

def weight(w):
    return bin(w).count("1")

A6 = [w for w in range(128) if weight(w) % 2 == 0]
assert len(A6) == 64, f"A6应有64个向量(2^6)，实得{len(A6)}"
log(f"|A6| (偶重向量个数) = {len(A6)} (预期64=2^6)")

def linear_basis(vectors, nbits=7):
    basis = [0]*nbits
    for v in vectors:
        cur = v
        for i in reversed(range(nbits)):
            if not (cur >> i) & 1:
                continue
            if basis[i] == 0:
                basis[i] = cur
                break
            else:
                cur ^= basis[i]
    return [b for b in basis if b != 0]

def span_elements(gens):
    basis = linear_basis(gens)
    elems = {0}
    for b in basis:
        elems |= {e ^ b for e in elems}
    return frozenset(elems), len(basis)

# 1) 对每个 v in A6，生成子模 <v> = span(orbit(v))
cyclic_submodules = {}  # key: frozenset(elems) -> dim
for v in A6:
    orbit = {act7(perm, v) for perm in perms}
    elems, dim = span_elements(orbit)
    cyclic_submodules[elems] = dim

log(f"A6 中 64 个向量各自生成的循环子模，去重后得到 {len(cyclic_submodules)} 个不同子模")
log(f"这些子模的维数分布 = {sorted(set(cyclic_submodules.values()))}")

# 2) 对生成子模集合做"求和(join)"闭包，得到完整不变子空间格
known = dict(cyclic_submodules)  # elems(frozenset) -> dim
known[frozenset({0})] = 0
changed = True
while changed:
    changed = False
    items = list(known.keys())
    for a in items:
        for b in items:
            if a is b:
                continue
            u = a | b
            if u in known:
                continue
            elems, dim = span_elements(u)
            if elems not in known:
                known[elems] = dim
                changed = True

log(f"求和闭包后，A6 的全部不变子空间个数 = {len(known)}")
dims_present = sorted(set(known.values()))
log(f"这些不变子空间的维数分布 = {dims_present}")
count_by_dim = {}
for elems, dim in known.items():
    count_by_dim.setdefault(dim, 0)
    count_by_dim[dim] += 1
for d in sorted(count_by_dim):
    log(f"  维数{d}: {count_by_dim[d]} 个")

expected_dims = {0, 3, 6}
c2_pass = (set(dims_present) == expected_dims) and (count_by_dim.get(3,0) == 1) and (count_by_dim.get(0,0)==1) and (count_by_dim.get(6,0)==1)
log(f"[C2结论] 不变子空间恰为 {{0, 唯一3维, A6本身}} = {c2_pass}")

# 全一向量校验
all_ones_7 = 127  # 1111111
log(f"\n全一向量(7位全1) = {all_ones_7}, 权重 = {weight(all_ones_7)} (应为7,奇)")
is_fixed = all(act7(perm, all_ones_7) == all_ones_7 for perm in perms)
log(f"全一向量是否被整个G固定(不变) = {is_fixed}")
in_A6 = all_ones_7 in A6
log(f"全一向量是否在A6(偶重子空间)里 = {in_A6} (预期 False)")
c3b_pass = is_fixed and (not in_A6)

# ---------- C3: F2[F2^3] 的不动点空间维数 ----------
log("\n===== C3: F2[F2^3] 不动点维数 =====")
vecs8 = list(range(8))  # 0..7 代表 F2^3 全部向量(含0)
vidx = {v:i for i,v in enumerate(vecs8)}
perms8 = []
for M in all_mats:
    perm = [0]*8
    for i,v in enumerate(vecs8):
        w = mat_vec(M, v)
        perm[i] = vidx[w]
    perms8.append(perm)

def act8(perm, w):
    r = 0
    for i in range(8):
        if (w >> i) & 1:
            r |= (1 << perm[i])
    return r

fixed_vectors = []
for w in range(256):
    ok = True
    for perm in perms8:
        if act8(perm, w) != w:
            ok = False
            break
    if ok:
        fixed_vectors.append(w)

log(f"不动向量个数 = {len(fixed_vectors)}")
import math as _m
assert (len(fixed_vectors) & (len(fixed_vectors)-1)) == 0, "不动点个数应为2的幂"
fixed_dim = len(fixed_vectors).bit_length() - 1
log(f"不动点空间维数 = {fixed_dim} (预期2)")
log(f"不动向量列表(8位, bit0=e_0(原点), bit(1..7)对应vecs8[1..7]) = {fixed_vectors}")
c3a_pass = (fixed_dim == 2)

# 轨道确认：{0}是一个轨道(平凡), 非零7个是另一个轨道
orbit0 = {act8(perm, 1) for perm in perms8}  # bit0 对应 vecs8[0]=0向量, 用1(即e_0系数向量)做代表
log(f"e_0(原点对应基向量)在G下的轨道大小 = {len(orbit0)} (预期1, 因为0向量被所有矩阵固定)")
rep_nonzero = 1 << vidx[1]  # e_1, 1是一个非零向量
orbit_nonzero = {act8(perm, rep_nonzero) for perm in perms8}
log(f"e_v(v=1，非零向量代表)在G下的轨道大小 = {len(orbit_nonzero)} (预期7)")
c3c_pass = (len(orbit0) == 1) and (len(orbit_nonzero) == 7)

c3_pass = c3a_pass and c3b_pass and c3c_pass

# ---------- Omega(F2[F2^3]) 维数，由 dim P(1)=8, dim P(3)=dim P(3bar)=16 推出 ----------
log("\n===== 由 C2/C3 推出 Omega(F2[F2^3]) 维数 =====")
dimP1 = 8
dimP3 = 16
dim_X = 8  # F2[F2^3]
# top X 的单纯构成: 1_origin(平凡) + 1_allone(平凡) + top(A6)=3维单纯(A6的唯一3维不变子空间是A6的极大子模,
#   故 top(A6)=A6/3维 是3维单纯)
top_list = [("trivial", dimP1), ("trivial", dimP1), ("3-dim simple", dimP3)]
sum_dimP = sum(d for _, d in top_list)
Omega_X = sum_dimP - dim_X
log(f"top(F2[F2^3]) 的单纯构成 = 1(平凡) + 1(平凡) + (A6的3维单纯商)")
log(f"sum_S dim P(S) = {dimP1} + {dimP1} + {dimP3} = {sum_dimP}")
log(f"dim X = {dim_X}")
log(f"Omega(F2[F2^3]) = {sum_dimP} - {dim_X} = {Omega_X}")
expected_total = 24
match24 = (Omega_X == expected_total)
log(f"是否等于 24=7+7+10 = {match24}")
# 分解校验
Omega_1_origin = dimP1 - 1
Omega_1_allone = dimP1 - 1
Omega_A6 = dimP3 - 6
log(f"分部校验: Omega(1_origin)={Omega_1_origin}, Omega(1_allone)={Omega_1_allone}, Omega(A6)={Omega_A6}, 求和={Omega_1_origin+Omega_1_allone+Omega_A6}")

# ---------- 汇总表 ----------
log("\n===== 汇总表 =====")
log("主张 | 独立值 | 与主张一致? | 方法")
log(f"C1 子群阶谱∈{{21,24,168}}且无28/42/56/84 | 方法A阶集={sorted(ge21)}; 方法B保留={sorted(kept)},排除={sorted(x[0] for x in ruled_out)} | {c1_pass} | A:2元生成闭包(遍历全部{n*(n+1)//2}对) + B:G单性(共轭类并集检验)+因子/阶乘整除论证")
log(f"C2 A6不变子空间恰{{0,3维(唯一),6维}} | 维数分布={dims_present},计数={count_by_dim} | {c2_pass} | 循环子模生成+求和闭包枚举全部64个向量的轨道张成")
log(f"C3 F2[F2^3]不动点维数=2 | {fixed_dim} | {c3_pass} | 遍历256个向量,检验被全部168个矩阵固定")
log(f"C3附 全一向量不在A6里 | 权重={weight(all_ones_7)},在A6={in_A6},被G固定={is_fixed} | {c3b_pass} | 直接位运算校验(权重奇偶+置换作用)")
log(f"Omega(F2[F2^3])推出值 | {Omega_X} | {match24} | 公式 sum[topX:S]dimP(S)-dimX，S取自C2(3维单纯)+C3(两个平凡)的结论")

all_pass = c1_pass and c2_pass and c3_pass and match24
log(f"\n全部主张是否通过 = {all_pass}")
if not all_pass:
    log("FAIL明细:")
    if not c1_pass: log("  - C1 FAIL")
    if not c2_pass: log("  - C2 FAIL")
    if not c3_pass: log("  - C3 FAIL")
    if not match24: log("  - Omega!=24 FAIL")

with open("verify_gl32_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT))
