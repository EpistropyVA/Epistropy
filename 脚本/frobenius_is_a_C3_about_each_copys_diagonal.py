"""
frobenius_is_a_C3_about_each_copys_diagonal.py

算什么：对每份拷贝 b，标号 x（复用 `why_the_rigid_shell_cannot_close_orbit_reading.py` 的 lab/f8mul：
        x 本身就是 GF(8) 域元素的整数表示，Frobenius F(x) = f8mul(x,x) = x^2）问：是否存在
        R_b in O(3)（先在 48 个带号置换矩阵里搜）使 loc_B(b, F(x)) = R_b . loc_B(b, x) 对全部
        8 个 x 都成立；若存在，报 R_b 的阶、det、不动向量（转轴方向）；转轴是否过
        loc_B(b, x=0)（lab[0]=(0,0,0)）与 loc_B(b, x=1)（lab[1]=(1,1,1)，即"标号 000/111"）；
        8 份拷贝的转轴共几条方向、哪些拷贝共用同一条；这些方向是否等于
        t1=(1,1,1), t2=(1,-1,-1), t3=(-1,1,-1), t4=(-1,-1,1) 中的一个（正负号视为同一条轴线）。

辖域：8 份拷贝，48 个带号置换矩阵（octahedral group order 48，det=+1 的 24 个是纯转动）。
      整数精确算术（loc_B 输出整数三元组，矩阵乘法/行列式为整数运算，转轴用穷举 {-1,0,1}^3 找不动向量）。

预注册（运行前写）：
  R1 8/8 拷贝都能找到 R_b（48 个候选中至少一个）满足全部 8 对 x 的等式。FAIL 格：若任一拷贝找不到。
  R2 找到的 R_b 全部 det = +1（是真转动不是瑕旋转），且阶 = 3。FAIL 格：若某 R_b 的 det != +1 或阶 != 3。
  R3 转轴（不动向量方向）经过 loc_B(b,0) 与 loc_B(b,1)（即两个"标号 000/111"的位置，对每个 b 都应恰为
     该轴线上的一对对径点，因为 loc_B(b,0) = sgn(lab[b])、loc_B(b,1) = -sgn(lab[b])，正是拷贝 b
     自身体对角线的两端）。FAIL 格：若某 b 的这两点不在轴线上。
  R4 8 份拷贝的转轴方向共 4 条（互为正负号视为同一条），且恰等于 t1..t4 的方向；"对径拷贝"
     （lab 坐标逐位取反后对应的另一个标号，而非整数 XOR 7）与本拷贝共用同一条轴。
     FAIL 格：若轴线条数 != 4，或与 {t1,t2,t3,t4} 方向不完全对应，或任一对径拷贝不共轴。
证伪臂：把标号改为"位掩码直读"（即令 lab2[x] = 由 x 的二进制位直接给出的三元组，不再走 nb/lab 的
        正规基构造），在同一套 loc/Frobenius 检验下，至少一份拷贝应找不到满足全部 8 对等式的 R_b
        （因为位掩码直读打破了 loc_B 的 wt/lab 结构，Frobenius 不再是该结构下的等距）。
"""
import io
import itertools
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/frobenius_is_a_C3_about_each_copys_diagonal_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, wt, lab, f8mul = ns["loc_B"], ns["wt"], ns["lab"], ns["f8mul"]

LOC = [[loc_B(b, x)[1:] for x in range(8)] for b in range(8)]


def F(x):
    return f8mul(x, x)


MATS = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        M = [[0] * 3 for _ in range(3)]
        for col, (p, s) in enumerate(zip(perm, signs)):
            M[p][col] = s
        MATS.append(tuple(tuple(row) for row in M))
assert len(MATS) == 48


def matvec(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) for i in range(3))


def matmul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def det3(M):
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


I3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def order(M):
    X = M
    for k in range(1, 9):
        if X == I3:
            return k
        X = matmul(X, M)
    return None


def fixed_vec(M):
    for v in itertools.product((-1, 0, 1), repeat=3):
        if v == (0, 0, 0):
            continue
        if matvec(M, v) == v:
            return v
    return None


T = {
    "t1": (1, 1, 1),
    "t2": (1, -1, -1),
    "t3": (-1, 1, -1),
    "t4": (-1, -1, 1),
}


def canon(v):
    for c in v:
        if c != 0:
            s = 1 if c > 0 else -1
            break
    return tuple(s * x for x in v)


def on_axis(axis, p):
    """p (integer 3-vec) 与 axis (方向) 是否平行（含零向量原点，恒过）。"""
    if p == (0, 0, 0):
        return True
    ax, ay, az = axis
    px, py, pz = p
    # cross product zero <=> parallel
    cx = ay * pz - az * py
    cy = az * px - ax * pz
    cz = ax * py - ay * px
    return (cx, cy, cz) == (0, 0, 0)


log("=" * 78)
log("frobenius_is_a_C3_about_each_copys_diagonal")
log("=" * 78)

R = {}
axes = {}
for b in range(8):
    Lb = LOC[b]
    found = None
    for M in MATS:
        if all(matvec(M, Lb[x]) == Lb[F(x)] for x in range(8)):
            found = M
            break
    R[b] = found

r1_ok = all(R[b] is not None for b in range(8))
log(f"\nR1: 8 份拷贝都找到 R_b：{r1_ok}  {'PASS' if r1_ok else 'FAIL'}")

r2_ok = True
for b in range(8):
    M = R[b]
    d = det3(M)
    o = order(M)
    ax = fixed_vec(M)
    axes[b] = ax
    ok = (d == 1 and o == 3)
    r2_ok &= ok
    log(f"  b={b}: R_b det={d}, order={o}, 不动向量(轴方向)={ax}  {'OK' if ok else 'MISMATCH'}")
log(f"R2: 全部 R_b 为 det=+1 阶=3 的转动：{r2_ok}  {'PASS' if r2_ok else 'FAIL'}")

r3_ok = True
for b in range(8):
    p0, p1 = LOC[b][0], LOC[b][1]
    ax = axes[b]
    ok = on_axis(ax, p0) and on_axis(ax, p1)
    r3_ok &= ok
    log(f"  b={b}: loc(b,x=0)={p0}（lab 000）, loc(b,x=1)={p1}（lab 111）都在轴上：{ok}")
log(f"R3: 轴过标号 000/111 两点，8/8：{r3_ok}  {'PASS' if r3_ok else 'FAIL'}")

canon_axes = {b: canon(axes[b]) for b in range(8)}
lines = {}
for b, c in canon_axes.items():
    lines.setdefault(c, []).append(b)
log(f"\n轴线分组（方向 canon 化后）：{lines}")
n_lines = len(lines)
match_t = {c: [name for name, v in T.items() if canon(v) == c] for c in lines}
log(f"与 t1..t4 的对应：{match_t}")

# antipodal in lab-space (flip all 3 coordinates), NOT integer XOR 7
antipodal = {}
for b in range(8):
    comp = tuple(1 - c for c in lab[b])
    bprime = next(k for k, v in lab.items() if v == comp)
    antipodal[b] = bprime
log(f"lab-空间对径拷贝映射 b -> b'：{antipodal}")
antipodal_same_axis = all(canon_axes[b] == canon_axes[antipodal[b]] for b in range(8))

r4_ok = (n_lines == 4) and all(len(v) == 1 for v in match_t.values()) and \
        set().union(*match_t.values()) == set(T.keys()) and antipodal_same_axis
log(f"R4: 轴线条数={n_lines}，全部对应 t1..t4 且互异，且 lab-对径拷贝共轴：{antipodal_same_axis}"
    f"  {'PASS' if r4_ok else 'FAIL'}")

log(f"\n汇总：R1 {'PASS' if r1_ok else 'FAIL'} · R2 {'PASS' if r2_ok else 'FAIL'} · "
    f"R3 {'PASS' if r3_ok else 'FAIL'} · R4 {'PASS' if r4_ok else 'FAIL'}")

# ---- falsification arm: bit-mask direct labelling ----
log("\n[证伪臂] 标号改为位掩码直读（不走 nb/lab 的正规基构造）")


def lab2(x):
    return ((x >> 2) & 1, (x >> 1) & 1, x & 1)


def wt2(x):
    return sum(lab2(x))


def loc_B2(b, x):
    if wt2(x) != 2:
        return tuple(s * t for s, t in
                      zip(tuple(1 - 2 * c for c in lab2(x)), tuple(1 - 2 * c for c in lab2(b))))
    k = lab2(x).index(0)
    sigma = tuple(-s for s in tuple(1 - 2 * c for c in lab2(b)))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return tuple(v)


def F2(x):
    return f8mul(x, x)  # 仍用同一个域乘法，只是标号->坐标的读法换了


LOC2 = [[loc_B2(b, x) for x in range(8)] for b in range(8)]
broken_any = False
for b in range(8):
    Lb = LOC2[b]
    found2 = None
    for M in MATS:
        if all(matvec(M, Lb[x]) == Lb[F2(x)] for x in range(8)):
            found2 = M
            break
    if found2 is None:
        broken_any = True
    log(f"  b={b} 位掩码直读下能找到 R_b：{found2 is not None}")
log(f"证伪臂：至少一份拷贝找不到 R_b：{broken_any}  {'PASS(证伪臂应反应)' if broken_any else 'FAIL(证伪臂未反应)'}")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
