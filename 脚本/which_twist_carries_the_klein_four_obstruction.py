"""
which_twist_carries_the_klein_four_obstruction.py

算什么：`W³ ⟦锚:π转动障碍机制⟧` B 半（𝔽₂ 上 V₄ ＝ 三个 π 转动的障碍 W，2 维，C₃ 3-循环）换系数 ℤ／ℤ/4 后落在哪个扇区。
        面按顶点排序定向（同 `does_the_pi_turn_gap_survive_integer_coefficients.py`）；Z_m ＝ ker ∂ mod m；
        B_m ＝ Z_m(C₊ 四拷贝的面) ＋ Z_m(C₋ 四拷贝的面)。V₄ 的特征 χ（在 π#0、π#1 上取 ±1，π#2 取乘积）定扇区：
        (Z/B)^χ ＝ {z ∈ Z : g z − χ(g) z ∈ B, g ∈ V₄} ／ B；缺口_χ ＝ (Z/B)^χ ／ 像(Z^χ)
        ＝ L_big ／ (Z^χ ＋ B)，L_big ＝ {z ∈ Z : (g − χ(g)) z ∈ B}。阶由生成元对角形读出（m ＝ 0 读余体积比）。
辖域：典范标号、正规基；V₄ ＝ 三个绕坐标轴的 π 转动；系数 ℤ/2、ℤ/4、ℤ。
预注册（运行前写）：
  Q1 m ＝ 2：四个 χ 读数相同（𝔽₂ 上 −1 ＝ ＋1），缺口阶 4（＝ W 2 维）。FAIL 格 ⟹ 搭法错，以下作废。
  Q2 m ＝ 0（主线程上一轮的预测）：平凡 χ 缺口 1；三个非平凡 χ（各恰在一个 π 上取 ＋1）缺口各阶 2。
     FAIL 格：照报四个阶。
  Q3 C₃（绕 111）置换三个非平凡 χ ⟹ 三者读数相同（对称性推出，作一致性检查）。
  m ＝ 4：照报，不预注册。
"""
import io
import builtins
import runpy
import contextlib
import itertools
from math import gcd

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/which_twist_carries_the_klein_four_obstruction_results.txt"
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

ALL, gi, FACES_OF, plus, minus = up["ALL"], up["gi"], up["FACES_OF"], up["plus"], up["minus"]
NF = len(ALL)
FACES = [tuple(sorted(f)) for f in ALL]
EDGES = sorted({(f[i], f[j]) for f in FACES for i, j in ((0, 1), (0, 2), (1, 2))})
ei = {e: i for i, e in enumerate(EDGES)}
BD = [[0] * NF for _ in EDGES]
for j, (a, b, c) in enumerate(FACES):
    BD[ei[(b, c)]][j] += 1
    BD[ei[(a, c)]][j] -= 1
    BD[ei[(a, b)]][j] += 1


def diag_cols(A, ncols):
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
    if not gens:
        return 1 if m else (0, 1)
    rows = [g[:] for g in gens] + ([[m * int(i == j) for j in range(n)] for i in range(n)] if m else [])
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
        j = FACES.index(tuple(sorted(q)))
        inv = sum(1 for x, y in itertools.combinations(range(3), 2) if q[x] > q[y])
        img.append(j)
        sg.append(-1 if inv % 2 else 1)
    return img, sg


def apply(gp, x, eps=1, m=0):
    img, sg = gp
    y = [0] * NF
    for j in range(NF):
        if x[j]:
            y[img[j]] += eps * sg[j] * x[j]
    return [v % m for v in y] if m else y


PI = [signed_perm((0, 1, 2), s) for s in ((1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
C3 = signed_perm((1, 2, 0), (1, 1, 1))
assert all(apply(PI[2], [int(i == j) for i in range(NF)]) == apply(PI[0], apply(PI[1], [int(i == j) for i in range(NF)])) for j in range(NF)), "π#0π#1 ≠ π#2"


def face_set_cols(copies):
    s = set().union(*(FACES_OF[b] for b in copies))
    return [gi[f] for f in s]


def cycles_on(cols, m):
    """支集在 cols 上的闭链（mod m）生成元，嵌回 NF 维。"""
    sub = [[row[j] for j in cols] for row in BD]
    out = []
    for k in kernel_mod(sub, len(cols), m):
        v = [0] * NF
        for t, j in enumerate(cols):
            v[j] = k[t]
        out.append(v)
    return out


def mat_from_cols(cols, nrows):
    return [[c[r] for c in cols] for r in range(nrows)]


CHIS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
res = {}
for m in (2, 4, 0):
    Zg = kernel_mod(BD, NF, m)
    Bg = cycles_on(face_set_cols(plus), m) + cycles_on(face_set_cols(minus), m)
    # B 在带号作用下不变：加入 g b 后子群不变大（m ＝ 0 比秩与余体积）
    base = group_size(Bg, NF, m)
    for gp in PI + [C3]:
        assert group_size(Bg + [apply(gp, b, 1, m) for b in Bg], NF, m) == base, "B 不是 G-不变的"
    log(f"m＝{m} B 在三个 π 与 C₃ 下不变 : PASS")
    for chi in CHIS:
        ch = (chi[0], chi[1], chi[0] * chi[1])
        # L_big：α·Z − β_a·B ＝ 0 经 (a − χa)，同理 b
        cols = []
        nZ, nB = len(Zg), len(Bg)
        for i in range(nZ):
            ca = [x - ch[0] * z for x, z in zip(apply(PI[0], Zg[i]), Zg[i])]
            cb = [x - ch[1] * z for x, z in zip(apply(PI[1], Zg[i]), Zg[i])]
            cols.append(ca + cb)
        for i in range(nB):
            cols.append([-x for x in Bg[i]] + [0] * NF)
        for i in range(nB):
            cols.append([0] * NF + [-x for x in Bg[i]])
        A = mat_from_cols(cols, 2 * NF)
        K = kernel_mod(A, len(cols), m)
        big = []
        for k in K:
            z = [0] * NF
            for i in range(nZ):
                if k[i]:
                    for j in range(NF):
                        z[j] += k[i] * Zg[i][j]
            big.append([x % m for x in z] if m else z)
        big += Bg
        # Z^χ：∂z ＝ 0 且 (g − χ g) z ＝ 0
        G1 = []
        for t in (0, 1):
            for r in range(NF):
                G1.append([0] * NF)
            for j in range(NF):
                img, sg = PI[t]
                G1[-NF + img[j]][j] += sg[j]
                G1[-NF + j][j] -= ch[t]
        Zchi = kernel_mod(BD + G1, NF, m)
        small = Zchi + Bg
        sb, ss = group_size(big, NF, m), group_size(small, NF, m)
        if m:
            gap = sb // ss
            elem = group_size(small + [[2 * x % m for x in v] for v in big], NF, m) == ss
            res[(m, chi)] = gap
            log(f"m＝{m} χ＝{ch}：|L_big| ＝ 2^{sb.bit_length() - 1} · |Z^χ＋B| ＝ 2^{ss.bit_length() - 1} · 缺口阶 {gap} · 初等 {elem}")
        else:
            gap = ss[1] // sb[1] if sb[0] == ss[0] and ss[1] % sb[1] == 0 else None
            res[(m, chi)] = gap
            log(f"ℤ χ＝{ch}：L_big (秩, 余体积) {sb} · Z^χ＋B {ss} · 缺口阶 {gap}")
    log("")

q1 = all(res[(2, c)] == 4 for c in CHIS)
q2 = res[(0, (1, 1))] == 1 and all(res[(0, c)] == 2 for c in CHIS[1:])
q3 = len({res[(0, c)] for c in CHIS[1:]}) == 1 and len({res[(4, c)] for c in CHIS[1:]}) == 1
log(f"Q1 𝔽₂ 四个 χ 缺口皆 4 : {'PASS' if q1 else 'FAIL'}")
log(f"Q2 ℤ 平凡 χ 缺口 1、非平凡各 2 : {'PASS' if q2 else 'FAIL'} —— 实读 {[res[(0, c)] for c in CHIS]}")
log(f"Q3 三个非平凡 χ 读数相同（ℤ 与 ℤ/4）: {'PASS' if q3 else 'FAIL'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
