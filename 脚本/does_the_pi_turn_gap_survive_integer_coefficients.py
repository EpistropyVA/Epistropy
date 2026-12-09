"""
does_the_pi_turn_gap_survive_integer_coefficients.py

算什么：`W³ ⟦锚:π转动障碍机制⟧` P 半缺口（𝔽₂ 上 1 维 ＝ 4 张固定穿原点面的计数奇偶，见
        `is_the_pi_turn_gap_a_parity_of_the_four_shared_faces.py`）换系数 ℤ／ℤ/4 后的去向。
        面按顶点排序定向，∂[a,b,c] ＝ [b,c] − [a,c] ＋ [a,b]；π 转动 g 作带号置换（像的顶点序对排序序的奇偶）。
        Z_m ＝ ker ∂ mod m（m ＝ 0 即 ℤ）；r ＝ 限制到 12 张穿原点面；P ＝ ker r。
        两个扇区：不变 ε ＝ ＋1（g x ＝ x）与反不变 ε ＝ −1（g x ＝ −x，即符号扭的不变）。
        缺口_ε ＝ r(Z)^{ε} ／ r(Z^{ε})（前者 ＝ r 像里满足 ε 条件者，后者 ＝ 先取 ε 条件再限制）。
        线性代数：整数对角化（只记列变换）解 A x ≡ 0 mod m；子群阶由生成元的对角形读出。
辖域：典范标号、正规基；三个 π 转动；系数 ℤ/2、ℤ/4、ℤ。
预注册（运行前写）：
  P1 每个 π 在它固定的 4 张穿原点面上皆反定向（g·[面] ＝ −[面]，转轴躺在面内）。FAIL 格：任一 ＋。
  P2 m ＝ 2 复现 𝔽₂：dim Z ＝ 29，不变缺口阶 2。FAIL 格 ⟹ 定向／读数器错，以下作废。
  P3「等同，不是抹掉」：m ＝ 0 时不变缺口平凡（阶 1），反不变缺口阶 2 ⟹ 残余被符号搬进反不变扇区。
     FAIL 格：反不变缺口也平凡（残余是 𝔽₂ 造出来的）或不变缺口非平凡（照报）。
  P4 m ＝ 4：照报两扇区的缺口阶与是否初等（2·缺口 ＝ 0）；不预注册。
"""
import io
import builtins
import runpy
import contextlib
import itertools
from math import gcd

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_the_pi_turn_gap_survive_integer_coefficients_results.txt"
_LOG = []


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
        up = runpy.run_path(BASE + "/how_do_the_two_splittings_of_29_cross.py")
finally:
    io.open, builtins.open = _real_open, _real_bopen

ALL, gi, HSMASK = up["ALL"], up["gi"], up["HSMASK"]
NF = len(ALL)
FACES = [tuple(sorted(f)) for f in ALL]
assert all(len(f) == 3 for f in FACES)
EDGES = sorted({(f[i], f[j]) for f in FACES for i, j in ((0, 1), (0, 2), (1, 2))})
ei = {e: i for i, e in enumerate(EDGES)}
HS = [i for i in range(NF) if (HSMASK >> i) & 1]
assert len(HS) == 12

# ∂ 为 |E| × NF 整数矩阵（行 ＝ 方程）
BD = [[0] * NF for _ in EDGES]
for j, (a, b, c) in enumerate(FACES):
    BD[ei[(b, c)]][j] += 1
    BD[ei[(a, c)]][j] -= 1
    BD[ei[(a, b)]][j] += 1


def diag_cols(A, ncols):
    """整数矩阵对角化，只记列变换 Pm（ncols × ncols）。返回 (对角元列表, Pm)；A Pm 经行变换为对角。"""
    A = [row[:] for row in A if any(row)]
    Pm = [[int(i == j) for j in range(ncols)] for i in range(ncols)]
    R = len(A)
    d = []
    t = 0
    while t < min(R, ncols):
        best = None
        for i in range(t, R):
            for j in range(t, ncols):
                if A[i][j] and (best is None or abs(A[i][j]) < best[0]):
                    best = (abs(A[i][j]), i, j)
        if best is None:
            break
        _, i, j = best
        A[t], A[i] = A[i], A[t]
        for row in A:
            row[t], row[j] = row[j], row[t]
        for row in Pm:
            row[t], row[j] = row[j], row[t]
        while True:
            p = A[t][t]
            dirty = False
            for i in range(t + 1, R):
                if A[i][t]:
                    q = A[i][t] // p
                    if q:
                        A[i] = [x - q * y for x, y in zip(A[i], A[t])]
                    if A[i][t]:
                        dirty = True
            for j in range(t + 1, ncols):
                if A[t][j]:
                    q = A[t][j] // p
                    if q:
                        for row in A:
                            row[j] -= q * row[t]
                        for row in Pm:
                            row[j] -= q * row[t]
                    if A[t][j]:
                        dirty = True
            if not dirty:
                break
            # 换上更小的主元
            best = None
            for i in range(t, R):
                if A[i][t] and (best is None or abs(A[i][t]) < best[0]):
                    best = (abs(A[i][t]), i, "r")
            for j in range(t, ncols):
                if A[t][j] and (best is None or abs(A[t][j]) < best[0]):
                    best = (abs(A[t][j]), j, "c")
            _, k, kind = best
            if kind == "r":
                A[t], A[k] = A[k], A[t]
            else:
                for row in A:
                    row[t], row[k] = row[k], row[t]
                for row in Pm:
                    row[t], row[k] = row[k], row[t]
        d.append(A[t][t])
        t += 1
    return d, Pm


def kernel_mod(A, ncols, m):
    """{x : A x ≡ 0 mod m} 的生成元（m ＝ 0 即 ℤ 上的核）。"""
    d, Pm = diag_cols(A, ncols)
    gens = []
    for i in range(ncols):
        col = [Pm[r][i] for r in range(ncols)]
        if i < len(d):
            if m == 0:
                continue
            mult = m // gcd(d[i], m)
            if mult == m:
                continue
            col = [mult * x for x in col]
        gens.append(col if m == 0 else [x % m for x in col])
    return gens


def group_size(gens, n, m):
    """m > 0：⟨gens⟩ ⊂ (ℤ/m)^n 的阶。m ＝ 0：(秩, 对角元乘积)。"""
    if not gens:
        return 1 if m else (0, 1)
    rows = [g[:] for g in gens] + ([[m * int(i == j) for j in range(n)] for i in range(n)] if m else [])
    # 行生成的子群 ⟺ 转置后的列空间；对角元与行列变换无关
    T = [[rows[r][c] for r in range(len(rows))] for c in range(n)]
    d, _ = diag_cols(T, len(rows))
    if m:
        size = 1
        for x in d:
            size *= m // gcd(x, m)
        return size
    prod = 1
    for x in d:
        prod *= abs(x)
    return (len(d), prod)


def signed_perm(perm, signs):
    mv = lambda p: tuple(signs[i] * p[perm[i]] for i in range(3))
    img, sg = [], []
    for f in FACES:
        q = [mv(p) for p in f]
        s = sorted(q)
        j = FACES.index(tuple(s))
        inv = sum(1 for x, y in itertools.combinations(range(3), 2) if q[x] > q[y])
        img.append(j)
        sg.append(-1 if inv % 2 else 1)
    return img, sg


PI = [signed_perm((0, 1, 2), s) for s in itertools.product((1, -1), repeat=3) if s.count(-1) == 2]
assert len(PI) == 3

# 链映射检查：g 与 ∂ 交换（边的带号作用由面推出须自洽 ⟹ 直接验 g(Z_ℤ) ⊂ Z_ℤ）
ZZ = kernel_mod(BD, NF, 0)
log(f"Z_ℤ 秩 {len(ZZ)}（𝔽₂ 上 29）")


def apply(gp, x, eps=1):
    img, sg = gp
    y = [0] * NF
    for j in range(NF):
        if x[j]:
            y[img[j]] += eps * sg[j] * x[j]
    return y


def is_cycle(x, m):
    for row in BD:
        s = sum(a * b for a, b in zip(row, x))
        if (s % m if m else s):
            return False
    return True


assert all(is_cycle(apply(gp, z), 0) for gp in PI for z in ZZ), "g 不保 Z_ℤ ⟹ 定向错"

ok = True
for k, gp in enumerate(PI):
    img, sg = gp
    fixed = [j for j in HS if img[j] == j]
    p1 = len(fixed) == 4 and all(sg[j] == -1 for j in fixed)
    ok &= p1
    log(f"\nπ 转动 #{k}：固定穿原点面 {len(fixed)} 张，定向号 {[sg[j] for j in fixed]} —— P1 预注册全 − {'PASS' if p1 else 'FAIL'}")
    for m in (2, 4, 0):
        Zm = kernel_mod(BD, NF, m)
        res = {}
        for eps in (1, -1):
            # Z^ε：∂x ＝ 0 且 (εg − 1)x ＝ 0
            G1 = [[0] * NF for _ in range(NF)]
            for j in range(NF):
                G1[img[j]][j] += eps * sg[j]
                G1[j][j] -= 1
            Zeps = kernel_mod(BD + G1, NF, m)
            sub = [[z[j] for j in HS] for z in Zeps]
            # r(Z)^ε：x ∈ Z 且 (εg − 1) r(x) ＝ 0
            G2 = [G1[j] for j in HS]
            Zr = kernel_mod(BD + G2, NF, m)
            big = [[z[j] for j in HS] for z in Zr]
            sb, ss = group_size(big, 12, m), group_size(sub, 12, m)
            if m:
                gap = sb // ss
                twice = group_size(sub + [[2 * x % m for x in v] for v in big], 12, m) == ss
                res[eps] = (gap, twice)
                log(f"  m＝{m} ε＝{'+' if eps > 0 else '−'}：|r(Z)^ε| {sb} · |r(Z^ε)| {ss} · 缺口阶 {gap} · 初等 {twice}")
            else:
                gap = sb[1] and ss[1] // sb[1] if sb[0] == ss[0] else None
                res[eps] = (gap, sb, ss)
                log(f"  ℤ ε＝{'+' if eps > 0 else '−'}：r(Z)^ε (秩, 余体积) {sb} · r(Z^ε) {ss} · 指数 {gap}")
        if m == 2:
            dimZ = len(Zm) and group_size([[x % 2 for x in z] for z in Zm], NF, 2).bit_length() - 1
            p2 = dimZ == 29 and res[1][0] == 2
            ok &= p2
            log(f"  P2 dim Z(𝔽₂) {dimZ} · 不变缺口阶 {res[1][0]} —— {'PASS' if p2 else 'FAIL'}")
        if m == 0:
            p3 = res[1][0] == 1 and res[-1][0] == 2
            log(f"  P3 ℤ 不变缺口 {res[1][0]} · 反不变缺口 {res[-1][0]} —— 预注册 1／2 {'PASS' if p3 else 'FAIL'}")
log(f"\nP1／P2 总判 : {'PASS' if ok else 'FAIL'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
