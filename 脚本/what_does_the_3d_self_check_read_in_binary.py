"""
what_does_the_3d_self_check_read_in_binary.py

问句：在 3D 把 1 解包成 3 位（立方体 {0,1}³ 的 8 个顶点），自检 ＝ 与补码 Ψ(x) ＝ ¬x 配对求和。换到二进（log₂）上读：
      进位在哪一位、三种系数怎么处理它；3 位信息去了哪里（转移律：不缺失，只转移）。
      框架已有：`W³ ⟦锚:第四坐标即对的总权⟧`（第 4 齐次坐标 ＝ 对的总权 2）· `W² §4.5a`「无进位而 XOR ≠ 归一化和」（三对）·
      `W³`「进位 ＝ 非平凡 2-上循环」· `互洽（终） ⟦锚:两动词是一元素两环⟧`（N ＝ 1 + σ）。

记号：齐次坐标 (x, w)，x ∈ {0,1}³ 的点取 w ＝ 1；Ψ(x, w) ＝ (w·111 − x, w)（𝔽₂ 上 ＝ (x ⊕ w·111, w)）；N ＝ 1 + Ψ，Δ ＝ 1 − Ψ。

预注册（写在运行之前）
  B1 对全部 8 个 x：逐位 x + ¬x ＝ 1（无逐位进位）；权重位 1 + 1 ＝ 10₂：𝔽₂ 读 0（丢进位）· ℤ/4 读 2（留进位）· ℤ[½] 归一化后 x 坐标各为 0.1₂ ＝ ½
  B2 𝔽₂ 上：N(x, w) ＝ (w·111, 0)，N² ＝ 0；dim ker N ＝ 3，dim im N ＝ 1，dim H(N) ＝ ker/im ＝ 2；
     H(N) 的 4 个类恰为 4 个互补对 {x, ¬x}（4 条体对角线）
  B3 ℚ 上：P ＝ N/2 秩 1、Q ＝ Δ/2 秩 3、P + Q ＝ 1、PQ ＝ 0；P 把 8 顶点送到 1 个点（体心），Q 送到 8 个互异偏移 (±½)³
  B4 全符号群 (ℤ/2)³（逐位独立取反）：Σ_g g(x, 1) ＝ (4, 4, 4, 8)，w ＝ 8 ＝ 1000₂（三次进位）；÷ 8 得体心；𝔽₂ 上该和为 0
  B5 log₂ 账：log₂ 8 ＝ 3 ＝ log₂|Ψ-轨道| 1 ＋ log₂|顶点/Ψ| 2，且 2 ＝ dim_{𝔽₂} H(N)；全群平均的系数 1/8 ＝ 2⁻³
  B6 𝔽₂ 上 im N ＝ {0, 111}：自检的像只有「全 1」这一个非零字（方向，w ＝ 0）；逐位 x ⊕ ¬x ＝ 1、x ∧ ¬x ＝ 0
辖域：3 位（立方体）；秩按 𝔽₂ 与 ℚ（分数）精确算。
"""
import itertools
from fractions import Fraction

import numpy as np

out = []
P_ = out.append
verdicts = []


def check(name, ok):
    verdicts.append((name, ok))
    P_(f"   {name}: {'HIT' if ok else 'MISS'}")


V = list(itertools.product((0, 1), repeat=3))


def neg(x):
    return tuple(1 - b for b in x)


# B1
b1_nocarry = all(all(a + b == 1 for a, b in zip(x, neg(x))) for x in V)
w2 = {"𝔽₂": (1 + 1) % 2, "ℤ/4": (1 + 1) % 4}
center = {tuple(Fraction(a + b, 2) for a, b in zip(x, neg(x))) for x in V}
P_(f"B1 逐位无进位 {b1_nocarry} · 权重位 1+1：𝔽₂ {w2['𝔽₂']} · ℤ/4 {w2['ℤ/4']}（= 10₂）· ℤ[½] 归一化后坐标 {center}")
check("B1", b1_nocarry and w2 == {"𝔽₂": 0, "ℤ/4": 2} and center == {(Fraction(1, 2),) * 3})


# B2：𝔽₂⁴ 上的线性映射
def f2_rank(M):
    A = np.array(M, dtype=np.int64) % 2
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i, c]), None)
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r


Psi2 = np.zeros((4, 4), dtype=np.int64)
for i in range(3):
    Psi2[i, i] = 1
    Psi2[i, 3] = 1
Psi2[3, 3] = 1
N2 = (np.eye(4, dtype=np.int64) + Psi2) % 2
nil = not ((N2 @ N2) % 2).any()
rk = f2_rank(N2)
dimker = 4 - rk
dimH = dimker - rk
# H(N) 的类：ker N ＝ {w = 0}，im N ＝ ⟨(1,1,1,0)⟩；类 ＝ {d, d ⊕ 111}
classes = {frozenset({d, tuple((a + 1) % 2 for a in d)}) for d in V}
pairs = {frozenset({x, neg(x)}) for x in V}
P_(f"B2 N² = 0 {nil} · rank N {rk} · dim ker {dimker} · dim H(N) {dimH} · H 的类数 {len(classes)} · 类 ＝ 互补对 {classes == pairs}")
check("B2", nil and rk == 1 and dimker == 3 and dimH == 2 and classes == pairs)

# B3：ℚ
half = Fraction(1, 2)
PsiQ = [[Fraction(0)] * 4 for _ in range(4)]
for i in range(3):
    PsiQ[i][i] = Fraction(-1)
    PsiQ[i][3] = Fraction(1)
PsiQ[3][3] = Fraction(1)
I4 = [[Fraction(int(i == j)) for j in range(4)] for i in range(4)]


def mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def mv(A, v):
    return tuple(sum(A[i][k] * v[k] for k in range(4)) for i in range(4))


PQ = [[(I4[i][j] + PsiQ[i][j]) * half for j in range(4)] for i in range(4)]
QQ = [[(I4[i][j] - PsiQ[i][j]) * half for j in range(4)] for i in range(4)]
sum_ok = all(PQ[i][j] + QQ[i][j] == I4[i][j] for i in range(4) for j in range(4))
prod0 = all(v == 0 for row in mm(PQ, QQ) for v in row)
imgP = {mv(PQ, list(x) + [1]) for x in V}
imgQ = {mv(QQ, list(x) + [1]) for x in V}
from sympy import Matrix
rP, rQ = Matrix(PQ).rank(), Matrix(QQ).rank()
P_(f"B3 rank P {rP} · rank Q {rQ} · P+Q=1 {sum_ok} · PQ=0 {prod0} · |P 像| {len(imgP)} · |Q 像| {len(imgQ)}")
check("B3", rP == 1 and rQ == 3 and sum_ok and prod0 and len(imgP) == 1 and len(imgQ) == 8)

# B4：全符号群
G = list(itertools.product((0, 1), repeat=3))  # g 取反的位
okB4, s2zero = True, True
for x in V:
    S = [0, 0, 0, 0]
    for g in G:
        y = tuple((1 - a) if gi else a for a, gi in zip(x, g))
        for i in range(3):
            S[i] += y[i]
        S[3] += 1
    okB4 &= (S == [4, 4, 4, 8])
    s2zero &= all(v % 2 == 0 for v in S)
P_(f"B4 Σ_g g(x,1) ＝ (4,4,4,8) 全部 x {okB4} · w ＝ 8 ＝ {format(8, 'b')}₂ · ÷8 ＝ (½,½,½,1) · 𝔽₂ 上和为 0 {s2zero}")
check("B4", okB4 and s2zero)

# B5
import math
orbit_bits = math.log2(2)
quot_bits = math.log2(len(pairs))
P_(f"B5 log₂ 8 ＝ {math.log2(8)} ＝ {orbit_bits} ＋ {quot_bits} · dim H(N) ＝ {dimH} · 全群系数 1/8 ＝ 2^{int(math.log2(Fraction(1, 8)))}")
check("B5", math.log2(8) == orbit_bits + quot_bits and quot_bits == dimH)

# B6
imN = set()
for v in itertools.product((0, 1), repeat=4):
    imN.add(tuple(int(t) % 2 for t in N2 @ np.array(v)))
lem = all(all((a ^ b) == 1 and (a & b) == 0 for a, b in zip(x, neg(x))) for x in V)
P_(f"B6 𝔽₂ 上 im N ＝ {sorted(imN)} · 逐位 x⊕¬x=1 且 x∧¬x=0 {lem}")
check("B6", imN == {(0, 0, 0, 0), (1, 1, 1, 0)} and lem)

P_("—— 汇总：" + " · ".join(f"{n} {'HIT' if v else 'MISS'}" for n, v in verdicts))
text = "\n".join(out)
print(text)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write(text + "\n")
