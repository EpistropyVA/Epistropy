# -*- coding: utf-8 -*-
"""
算什么
------
维度树 `⟦锚:三维表示模2约化⟧`（旧 H.10）：把 ATLAS 的 ρ₃ 生成元在 ℤ[θ] 上取 2 之上的两个素理想
𝔭 = (θ)、𝔭̄ = (θ̄) 约化，本地重算「模 2 约化即自然表示 ; ρ₃' 给其对偶」。精确算术：ℤ[θ] 元记 (a,b) ＝ a + bθ，
θ² = −θ − 2（θ := (−1+i√7)/2，θθ̄ = 2，θ+θ̄ = −1）；𝔽₂ 侧纯整数 mod 2。无浮点。

文献值（照文献取，不是本地读数）
------
ATLAS of Group Representations v3, L3(2) = L2(7)（Wilson · Nickerson · Bray, brauer.maths.qmul.ac.uk/Atlas/v3/lin/L27/）：
  标准生成元 a, b：a 阶 2，b 阶 3，ab 阶 7；表现 ⟨a,b | a² = b³ = (ab)⁷ = [a,b]⁴ = 1⟩。
  L27G1-Ar3aB0.g（χ₂，Ring C）：a = [[1,B,b],[0,−1,0],[0,0,−1]] · b = [[0,1,0],[0,0,1],[1,0,0]]，
      文件内 b := E(7)+E(7)^2+E(7)^4（= b7 = θ），B := −1−b（= b7** = θ̄）。
  L27G1-Ar3bB0.g（χ₃）：a = [[1,b,B],[0,−1,0],[0,0,−1]] · b 同上。
  L27G1-f2r3aB0.m1/.m2（GF(2)，Absolutely irreducible）：a = [[1,0,0],[0,1,0],[1,0,1]] · b = 同上置换阵。
  L27G1-f2r3bB0.m1/.m2（GF(2)）：a = [[1,0,0],[0,1,0],[0,1,1]] · b 同上。
  （GAP／MeatAxe 约定：矩阵右作用于行向量；本脚本的互缠判据与行／列约定无关。2026-12-01 取件。）

预注册（正文原句 · 期望值）
------
R1  正文「ρ₃ 可在 ℤ[θ] 上实现」· 期望：ATLAS 3a 生成元全部元素 ∈ ℤ[θ]，满足表现四关系，生成 168 阶群，det 恒 1
R2  正文「特征标验证 : ATLAS 生成元构造 168 阶矩阵群于 SL(3,C) ; 「Tr(ρ₃)」行与 … 特征标表完全吻合」
    表行「| Tr(ρ₃) | 3 | -1 | 0 | 1 | θ | θ̄ |」· 期望：6 类，类长 1/21/56/42/24/24，迹 3/−1/0/1/θ/θ̄
    （7A := 含 ab 的类；7A/7B 的命名是约定，读数只认「两 7 阶类的迹为 θ 与 θ̄ 各一」）
R3  正文「ρ₃ 经 2 之上的素理想约化（剩余域 𝔽₂）得 GL(3,F₂) 在 F₂³ 上的自然表示」· 期望：
    (a) θ ↦ 0 是 ℤ[θ] → 𝔽₂ 的环同态（ℤ[θ]/(θ) ≅ 𝔽₂）；(b) 约化像 168 个两两不同（单射）且 ＝ GL(3,𝔽₂) 全体（|GL(3,2)| 现算 168）
R4  同句（「自然表示」不可约）· 期望：像在 𝔽₂³ 上无非零真不变子空间（7 线 7 面逐一），且 𝔽₂-张成 M₃(𝔽₂) 全 9 维（绝对不可约，Burnside）
R5  同句的 Brauer 读法（正文「文献值 : GL(3,2) 的 2-模 Brauer 特征标」）· 期望：取与 𝔭 = (θ) 相容的提升（ζ ↦ x³+x+1 的根），
    约化像在 2-正则类（1A 3A 7A 7B，共 105 元）上的 Brauer 特征标 ＝ Tr ρ₃，逐元相等
R6  正文「ρ₃' 给其对偶」· 期望：ρ₃'（ATLAS 3b，＝ 3a 逐元复共轭）模 𝔭 约化 ≅ (模 𝔭 约化的 ρ₃) 的逆转置（∃ S ∈ GL(3,2) 互缠）；
    且 ρ₃ 模 𝔭̄ 约化 ＝ ρ₃' 模 𝔭 约化（逐元相等）
R7  同句隐含「对偶 ≠ 自身」· 期望：ρ₃' 模 𝔭 约化 ≇ ρ₃ 模 𝔭 约化（168 个 S 全不互缠）
R8  文献对账 · 期望：{ρ₃ mod 𝔭 , ρ₃' mod 𝔭} 与 ATLAS {f2r3a , f2r3b} 一一对应（各恰配一个）
R9  正文「坐标轴 (1:0:0) 在 CP² 中的轨道大小 = 21 = Fano 边数 , 非 3      -- 域: ATLAS 生成元所给的基」· 期望：21（行作用；列作用另报）
R10 正文「反向不成立 : 0/1 矩阵按复数乘法不成群 … [[1,1],[0,1]]² 在 F₂ 中为 I , 在 ℂ 中为 [[1,2],[0,1]]」· 期望：如句

对照臂（应 FAIL）
------
C1  R5 的判据换用与 𝔭 不相容的提升（ζ ↦ x³+x²+1 的根）⟹ 7A/7B 上 Brauer 值与 Tr ρ₃ 互换，应 FAIL
C2  R6 的互缠判据喂「ρ₃' mod 𝔭 ≅ ρ₃ mod 𝔭（不取逆转置）」⟹ 应 FAIL（与 R7 同一读数的反向表述，证判据不是恒真）
"""
import functools
import itertools
import os

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


TALLY = {"PASS": 0, "FAIL": 0}
CTRL = {"FAIL": 0, "PASS": 0}


def check(tag, got, want, note=""):
    ok = got == want
    TALLY["PASS" if ok else "FAIL"] += 1
    say(f"[{'PASS' if ok else 'FAIL'}] {tag}: got={got!r} want={want!r} {note}")
    return ok


def control(tag, claim_holds, note=""):
    # 对照臂：判据应当报「不成立」⟹ 记 FAIL（预期）
    CTRL["PASS" if claim_holds else "FAIL"] += 1
    say(f"[对照臂 {'PASS（判据恒真？异常）' if claim_holds else 'FAIL（预期）'}] {tag} {note}")


# ---------------------------------------------------------------- ℤ[θ] 算术
# 元 (a, b) = a + bθ ，θ² = −θ − 2
def zadd(x, y):
    return (x[0] + y[0], x[1] + y[1])


def zmul(x, y):
    a, b = x
    c, d = y
    return (a * c - 2 * b * d, a * d + b * c - b * d)


def zneg(x):
    return (-x[0], -x[1])


def zconj(x):
    # θ̄ = −1 − θ ⟹ a + bθ̄ = (a − b) − bθ
    return (x[0] - x[1], -x[1])


Z0, Z1 = (0, 0), (1, 0)
TH = (0, 1)            # θ
THB = (-1, -1)         # θ̄ = −1 − θ
assert zmul(TH, THB) == (2, 0) and zadd(TH, THB) == (-1, 0)


def mmul(A, B):
    return tuple(tuple(functools.reduce(zadd, (zmul(A[i][k], B[k][j]) for k in range(3)), Z0)
                       for j in range(3)) for i in range(3))


def mconj(A):
    return tuple(tuple(zconj(x) for x in row) for row in A)


def mdet(A):
    def m(i, j, k, l):
        return zadd(zmul(A[i][k], A[j][l]), zneg(zmul(A[i][l], A[j][k])))
    t0 = zmul(A[0][0], m(1, 2, 1, 2))
    t1 = zneg(zmul(A[0][1], m(1, 2, 0, 2)))
    t2 = zmul(A[0][2], m(1, 2, 0, 1))
    return zadd(zadd(t0, t1), t2)


def mtrace(A):
    return zadd(zadd(A[0][0], A[1][1]), A[2][2])


I3 = tuple(tuple(Z1 if i == j else Z0 for j in range(3)) for i in range(3))


def mpow(A, k):
    R = I3
    for _ in range(k):
        R = mmul(R, A)
    return R


def order(A):
    P = A
    for k in range(1, 50):
        if P == I3:
            return k
        P = mmul(P, A)
    return None


def zfmt(x):
    a, b = x
    if b == 0:
        return str(a)
    if (a, b) == (0, 1):
        return "θ"
    if (a, b) == (-1, -1):
        return "θ̄"
    return f"{a}{'+' if b >= 0 else ''}{b}θ"


# ---------------------------------------------------------------- 文献生成元
def L(rows):
    return tuple(tuple(x for x in r) for r in rows)


mone = (-1, 0)
A3a = L([[Z1, THB, TH], [Z0, mone, Z0], [Z0, Z0, mone]])
A3b = L([[Z1, TH, THB], [Z0, mone, Z0], [Z0, Z0, mone]])
Bp = L([[Z0, Z1, Z0], [Z0, Z0, Z1], [Z1, Z0, Z0]])

say("== R1 ρ₃ 在 ℤ[θ] 上：ATLAS 3a 生成元")
ab = mmul(A3a, Bp)
comm = mmul(mmul(mmul(A3a, mpow(Bp, 2)), A3a), Bp)   # [a,b] = a⁻¹b⁻¹ab = a b² a b（a²=1, b³=1）
rels = (mpow(A3a, 2) == I3, mpow(Bp, 3) == I3, mpow(ab, 7) == I3, mpow(comm, 4) == I3)
check("R1 表现四关系 a²=b³=(ab)⁷=[a,b]⁴=1（ℤ[θ] 精确）", rels, (True, True, True, True))
check("R1 ord(a), ord(b), ord(ab), ord([a,b])", (order(A3a), order(Bp), order(ab), order(comm)), (2, 3, 7, 4))

# BFS 生成群
G = [I3]
seen = {I3}
frontier = [I3]
while frontier:
    nf = []
    for g in frontier:
        for s in (A3a, Bp):
            h = mmul(g, s)
            if h not in seen:
                seen.add(h)
                G.append(h)
                nf.append(h)
    frontier = nf
check("R1 |⟨a,b⟩|", len(G), 168)
check("R1 全部 det", {mdet(g) for g in G}, {Z1}, "（SL(3)）")
# 全部元素在 ℤ[θ] —— 由构造（ℤ[θ] 封闭）保证；记一行
say("  注：元素以 (a,b)∈ℤ² 存储，乘法在 ℤ[θ] 内封闭 ⟹「∈ ℤ[θ]」由构造成立")

say()
say("== R2 共轭类与迹")
Gidx = {g: i for i, g in enumerate(G)}


def minv(g):
    # 有限群：g⁻¹ = g^(ord−1)
    return mpow(g, order(g) - 1)


INV = [minv(g) for g in G]
cls_of = [None] * 168
classes = []
for i, g in enumerate(G):
    if cls_of[i] is not None:
        continue
    c = set()
    for j, x in enumerate(G):
        c.add(Gidx[mmul(mmul(x, g), INV[j])])
    k = len(classes)
    for t in c:
        cls_of[t] = k
    classes.append(sorted(c))
ord_of = [order(g) for g in G]
info = []
for k, c in enumerate(classes):
    traces = {mtrace(G[t]) for t in c}
    assert len(traces) == 1
    info.append((ord_of[c[0]], len(c), traces.pop(), k))
c7A = cls_of[Gidx[ab]]
say("  类（阶, 类长, 迹）: " + ", ".join(f"({o},{n},{zfmt(t)})" for o, n, t, _ in sorted(info, key=lambda r: (r[0], r[1], r[3]))))


def lab(o, k):
    if o == 7:
        return "7A" if k == c7A else "7B"
    return {1: "1A", 2: "2A", 3: "3A", 4: "4A"}[o]


got = {lab(o, k): (n, zfmt(t)) for o, n, t, k in info}
want = {"1A": (1, "3"), "2A": (21, "-1"), "3A": (56, "0"), "4A": (42, "1"), "7A": (24, "θ"), "7B": (24, "θ̄")}
check("R2 类数", len(classes), 6)
check("R2 类长与迹（7A := 含 ab 的类）", got, want)

say()
say("== R3 模 𝔭 = (θ) 约化")


def red_p(x):       # θ ↦ 0
    return x[0] % 2


def red_pbar(x):    # θ ↦ 1（θ ≡ −1 − θ̄ ≡ 1 mod θ̄）
    return (x[0] + x[1]) % 2


# (a) 环同态：对一个有界盒穷举加法与乘法相容
box = [(a, b) for a in range(-3, 4) for b in range(-3, 4)]
hom_p = all(red_p(zmul(x, y)) == (red_p(x) * red_p(y)) % 2 and red_p(zadd(x, y)) == (red_p(x) + red_p(y)) % 2
            for x in box for y in box)
hom_pb = all(red_pbar(zmul(x, y)) == (red_pbar(x) * red_pbar(y)) % 2 and red_pbar(zadd(x, y)) == (red_pbar(x) + red_pbar(y)) % 2
             for x in box for y in box)
check("R3a θ↦0 与 θ↦1 皆为环同态（|a|,|b|≤3 盒 49² 对穷举；符号上 ac−2bd ≡ ac）", (hom_p, hom_pb), (True, True))
check("R3a 2 ∈ (θ)：θ·θ̄ = 2", zmul(TH, THB), (2, 0))


def red_mat(A, f):
    return tuple(tuple(f(x) for x in row) for row in A)


def fmul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) % 2 for j in range(3)) for i in range(3))


def fdet(A):
    return (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
            + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])) % 2


GL32 = [m for m in (tuple(tuple(bits[3 * i:3 * i + 3]) for i in range(3)) for bits in itertools.product((0, 1), repeat=9))
        if fdet(m) == 1]
check("R3 |GL(3,𝔽₂)| 现算", len(GL32), 168)
phi_p = [red_mat(g, red_p) for g in G]
check("R3b 约化是同态（168² 对 φ(gh) = φ(g)φ(h)）",
      all(red_mat(mmul(G[i], G[j]), red_p) == fmul(phi_p[i], phi_p[j]) for i in range(168) for j in range(168)), True)
check("R3b 约化单射：像两两不同的个数", len(set(phi_p)), 168)
check("R3b 像 ＝ GL(3,𝔽₂) 全体", set(phi_p) == set(GL32), True)

say()
say("== R4 不可约")
vecs = [v for v in itertools.product((0, 1), repeat=3) if any(v)]


def vM(v, M):
    return tuple(sum(v[k] * M[k][j] for k in range(3)) % 2 for j in range(3))


gens_p = (red_mat(A3a, red_p), red_mat(Bp, red_p))
inv_lines = [v for v in vecs if all(vM(v, M) == v for M in gens_p)]
inv_planes = []
for f in vecs:   # 面 = ker(f·)
    plane = [v for v in vecs if sum(a * b for a, b in zip(v, f)) % 2 == 0]
    if all(vM(v, M) in plane for v in plane for M in gens_p):
        inv_planes.append(f)
check("R4 不变 1 维子空间数（7 线逐一）", len(inv_lines), 0)
check("R4 不变 2 维子空间数（7 面逐一）", len(inv_planes), 0)


def f2_rank(rows):
    rows = [list(r) for r in rows]
    rank, ncol = 0, len(rows[0]) if rows else 0
    for c in range(ncol):
        piv = next((r for r in range(rank, len(rows)) if rows[r][c]), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r][c]:
                rows[r] = [(x + y) % 2 for x, y in zip(rows[r], rows[rank])]
        rank += 1
    return rank


check("R4 168 个像的 𝔽₂-张成维数（Burnside：=9 ⟺ 绝对不可约）",
      f2_rank([sum(m, ()) for m in phi_p]), 9)

say()
say("== R5 Brauer 特征标（2-正则类）")
# 𝔽₈ = 𝔽₂[x]/(x³+x+1)，元记 3 位整数（bit i = xⁱ 系数）；α = x
def f8mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1011 << (d - 3)
    return r


alpha = 0b010
pw = [1]
for _ in range(6):
    pw.append(f8mul(pw[-1], alpha))
log = {v: k for k, v in enumerate(pw)}
assert len(log) == 7
# 校验：α,α²,α⁴ 之和 = 0（x³+x+1 的根，迹 0）；α³,α⁵,α⁶ 之和 = 1（x³+x²+1 的根）
check("R5 𝔽₈：α+α²+α⁴ ＝ 0 · α³+α⁵+α⁶ ＝ 1", (pw[1] ^ pw[2] ^ pw[4], pw[3] ^ pw[5] ^ pw[6]), (0, 1))
QR = {1, 2, 4}


def charpoly_f2(M):
    tr = (M[0][0] + M[1][1] + M[2][2]) % 2
    c1 = (M[0][0] * M[1][1] - M[0][1] * M[1][0] + M[0][0] * M[2][2] - M[0][2] * M[2][0]
          + M[1][1] * M[2][2] - M[1][2] * M[2][1]) % 2
    return (tr, c1, fdet(M))    # x³ + tr x² + c1 x + det（𝔽₂ 上符号无关）


def eig_f8(M):
    # 𝔽₈ 内特征根（含重数不需：7 阶元特征多项式不可约、3 根互异）
    tr, c1, d = charpoly_f2(M)
    roots = []
    for z in range(1, 8):
        z2 = f8mul(z, z)
        z3 = f8mul(z2, z)
        val = z3 ^ (z2 if tr else 0) ^ (z if c1 else 0) ^ (1 if d else 0)
        if val == 0:
            roots.append(z)
    return roots


def zeta_sum_to_Ztheta(exps):
    # Σ ζ^j over a 3-set closed under ×2：{QR} ↦ θ，{NQR} ↦ θ̄
    s = frozenset(e % 7 for e in exps)
    if s == frozenset(QR):
        return TH
    if s == frozenset({3, 5, 6}):
        return THB
    return None


def brauer(M, o, t):
    # t：约化把 ζ 送到 α^t；提升把 α^k 送回 ζ^(k·t⁻¹)
    if o == 1:
        return (3, 0)
    if o == 3:
        return (0, 0) if charpoly_f2(M) == (0, 0, 1) else None   # x³+1 = (x+1)(x²+x+1) ⟹ 1+ω+ω² = 0
    if o == 7:
        tinv = pow(t, -1, 7)
        return zeta_sum_to_Ztheta([log[z] * tinv for z in eig_f8(M)])
    return None


reg = [i for i in range(168) if ord_of[i] in (1, 3, 7)]
check("R5 2-正则元个数", len(reg), 105)
# 与 𝔭=(θ) 相容的 t：θ = ζ+ζ²+ζ⁴ ↦ α^t+α^{2t}+α^{4t} 须 = 0
compat = [t for t in range(1, 7) if pw[t % 7] ^ pw[2 * t % 7] ^ pw[4 * t % 7] == 0]
check("R5 与 𝔭=(θ) 相容的 t（ζ↦α^t）", compat, [1, 2, 4])
mism = [i for i in reg if brauer(phi_p[i], ord_of[i], 1) != mtrace(G[i])]
check("R5 Brauer(φ_𝔭(g)) ＝ Tr ρ₃(g)，105 个 2-正则元的不符数（t=1）", len(mism), 0)
cp7 = {}
for i in range(168):
    if ord_of[i] == 7:
        cp7.setdefault(zfmt(mtrace(G[i])), set()).add(charpoly_f2(phi_p[i]))
say(f"  7 阶元：Tr ρ₃ ↦ φ_𝔭 特征多项式 (x²系数,x系数,常数) = { {k: sorted(v) for k, v in cp7.items()} }")
check("R5 Tr=θ 的 24 元 ↦ x³+x+1 · Tr=θ̄ ↦ x³+x²+1", (cp7.get("θ"), cp7.get("θ̄")), ({(0, 1, 1)}, {(1, 0, 1)}))

# C1 对照臂：不相容提升 t=3
mism_bad = [i for i in reg if brauer(phi_p[i], ord_of[i], 3) != mtrace(G[i])]
say(f"  C1 读数：t=3（ζ ↦ x³+x²+1 的根）时不符数 = {len(mism_bad)}（应为 48 = 7A+7B）")
control("C1 不相容提升下「Brauer ＝ Tr ρ₃ 逐元」", len(mism_bad) == 0)

say()
say("== R6/R7 ρ₃' 给对偶")
check("R6 ATLAS 3b ＝ 3a 逐元复共轭（θ ↔ θ̄）", (A3b == mconj(A3a), Bp == mconj(Bp)), (True, True))
gens_rho = (red_mat(A3a, red_p), red_mat(Bp, red_p))           # ρ₃ mod 𝔭
gens_rhop = (red_mat(A3b, red_p), red_mat(Bp, red_p))          # ρ₃' mod 𝔭
gens_rho_pbar = (red_mat(A3a, red_pbar), red_mat(Bp, red_pbar))  # ρ₃ mod 𝔭̄
check("R6 ρ₃ mod 𝔭̄ ＝ ρ₃' mod 𝔭（生成元逐元）", gens_rho_pbar == gens_rhop, True)


def transpose(M):
    return tuple(tuple(M[j][i] for j in range(3)) for i in range(3))


def finv(M):
    for N in GL32:
        if fmul(M, N) == ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            return N


def dual(gens):
    return tuple(transpose(finv(M)) for M in gens)


def intertwiners(g1, g2):
    # S 使 S·g1 = g2·S 对全部生成元成立
    return [S for S in GL32 if all(fmul(S, X) == fmul(Y, S) for X, Y in zip(g1, g2))]


S_dual = intertwiners(dual(gens_rho), gens_rhop)
check("R6 ρ₃' mod 𝔭 ≅ (ρ₃ mod 𝔭)^∨：互缠 S 个数 >0", len(S_dual) > 0, True, f"（找到 {len(S_dual)} 个）")
S_self = intertwiners(gens_rho, gens_rhop)
check("R7 ρ₃' mod 𝔭 ≇ ρ₃ mod 𝔭：互缠 S 个数", len(S_self), 0)
control("C2 「ρ₃' mod 𝔭 ≅ ρ₃ mod 𝔭（不取对偶）」", len(S_self) > 0)
# 自身不自对偶（V ≇ V*）的直接读数
check("R7 ρ₃ mod 𝔭 与自己的对偶互缠 S 个数（V ≇ V*）", len(intertwiners(gens_rho, dual(gens_rho))), 0)

say()
say("== R8 与 ATLAS 2-模表示对账")
f2a = (((1, 0, 0), (0, 1, 0), (1, 0, 1)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)))
f2b = (((1, 0, 0), (0, 1, 0), (0, 1, 1)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)))
match = {}
for nm, gg in (("ρ₃ mod 𝔭", gens_rho), ("ρ₃' mod 𝔭", gens_rhop)):
    match[nm] = [lab for lab, ff in (("f2r3a", f2a), ("f2r3b", f2b)) if intertwiners(gg, ff)]
say(f"  对应：{match}")
check("R8 各恰配一个且互异", sorted(tuple(v) for v in match.values()), [("f2r3a",), ("f2r3b",)])

say()
say("== R9 坐标轴 (1:0:0) 在 CP² 的轨道")


def proj_eq(v, w):
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if zadd(zmul(v[i], w[j]), zneg(zmul(v[j], w[i]))) != Z0:
            return False
    return True


def orbit_size(vecs_):
    reps = []
    for v in vecs_:
        if not any(proj_eq(v, r) for r in reps):
            reps.append(v)
    return len(reps)


e1 = (Z1, Z0, Z0)
row_imgs = [tuple(functools.reduce(zadd, (zmul(e1[k], g[k][j]) for k in range(3)), Z0) for j in range(3)) for g in G]
col_imgs = [tuple(g[i][0] for i in range(3)) for g in G]
n_row, n_col = orbit_size(row_imgs), orbit_size(col_imgs)
check("R9 行作用 v↦vg 轨道大小", n_row, 21)
say(f"  列作用 v↦gv 轨道大小 = {n_col}（另报，正文未分行／列）")

say()
say("== R10 反向不成立")
check("R10 [[1,1],[0,1]]² 在 ℤ 上", [[1 * 1 + 1 * 0, 1 * 1 + 1 * 1], [0, 1]], [[1, 2], [0, 1]])
bad = sum(1 for A in GL32 for B in GL32
          if any(sum(A[i][k] * B[k][j] for k in range(3)) > 1 for i in range(3) for j in range(3)))
say(f"  GL(3,2) 的 0/1 提升按 ℤ 乘法：168² = 28224 对中积含 ≥2 元素的对数 = {bad}")
check("R10 0/1 提升按 ℤ 乘法不封闭（违例对数 >0）", bad > 0, True)

say()
say(f"总计：PASS {TALLY['PASS']} · FAIL {TALLY['FAIL']} · 对照臂 FAIL {CTRL['FAIL']}/{CTRL['FAIL'] + CTRL['PASS']}")
res = os.path.splitext(os.path.abspath(__file__))[0] + "_results.txt"
with open(res, "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
