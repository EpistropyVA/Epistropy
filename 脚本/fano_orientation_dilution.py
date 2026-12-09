#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么: 「加法骨架被乘法自由度稀释了多少」的可算版本。

设问: Fano 的加法结构 (共线 <=> a^b^c = 0) 是给定的。乘法结构 = 每条线选一个定向,
      共 2^7 = 128 种。其中有多少真给出交错代数 (八元数)?
      比值 = 加法骨架在提升到 R 之后还剩多少约束力。

三项:
  A  Fano 关联复形在 F2 上的秩/核 —— 「核在哪一层」这句话的字面对象
  B  128 种定向逐个测交错律 —— 分子
  C  7 个标号点上的 Fano 平面总数 = 7!/|PGL(3,2)| = 5040/168 —— 两路算 (穷举 vs 商)

辖域: 只算基向量乘法表 e_i e_j = ± e_k (i,j,k 共线), e_i^2 = -1, 反对称。
      不测 Moufang, 不测除法代数性质。交错律 = 结合子在三个变元上交替。
"""
import sys, io, os
from itertools import combinations, permutations, product as iproduct

sys.stdout.reconfigure(encoding='utf-8')
_buf = io.StringIO()
def P(*a):
    s = " ".join(str(x) for x in a); print(s); _buf.write(s + "\n")
def H(t):
    P("\n" + "=" * 78); P(t); P("=" * 78)

PTS = list(range(1, 8))                      # F2^3 \ {0}, 用整数 1..7 表示
LINES = sorted({tuple(sorted(t)) for t in combinations(PTS, 3)
                if t[0] ^ t[1] ^ t[2] == 0})

H("A  Fano 关联复形在 F2 上")
P(f"  点数 {len(PTS)}   线数 {len(LINES)}   (应各 7)")
P(f"  线: {LINES}")

def rank2(rows, ncol):
    A = [r[:] for r in rows]; r = 0
    for c in range(ncol):
        piv = next((i for i in range(r, len(A)) if A[i][c]), None)
        if piv is None: continue
        A[r], A[piv] = A[piv], A[r]
        for i in range(len(A)):
            if i != r and A[i][c]:
                A[i] = [(x + y) % 2 for x, y in zip(A[i], A[r])]
        r += 1
    return r

M = [[1 if p in L else 0 for p in PTS] for L in LINES]     # 7 线 x 7 点
rk = rank2(M, 7)
P(f"\n  关联矩阵 (线 x 点) 在 F2 上: rank = {rk} / 7   ker 维数 = {7 - rk}")
Mt = [[M[i][j] for i in range(7)] for j in range(7)]
P(f"  转置 (点 x 线):              rank = {rank2(Mt, 7)} / 7   ker 维数 = {7 - rank2(Mt, 7)}")
P(f"  ⟹ 「核」在字面意义下是 {7-rk} 维, 住在 F2^7 里, 不是 1D 也不是 2D 对象。")
P(f"     ⚠ 这说明「核 = 1D∩2D」若要成为断言, 需换一个复形; 本复形给的核维数是 {7-rk}。")

H("B  128 种定向 —— 逐个测交错律")
P("  定向: 每条线 (a,b,c) 取一个循环序; 参考序 = 升序, 符号 s_L = ±1 翻转它。")
P("  乘法: e_a e_b = s * e_c 按循环序; e_i^2 = -1; e_i e_j = -e_j e_i (i≠j)")
P("  交错律 <=> 结合子 [x,y,z] = (xy)z - x(yz) 在三变元上交替")
P("")

line_of = {}
for L in LINES:
    a, b, c = L
    for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
        line_of[(x, y)] = (z, +1, L)          # 参考循环序 (a,b,c)
        line_of[(y, x)] = (z, -1, L)

def build(signs):
    """signs: dict line -> ±1。返回 mul(i,j) -> (k, coef), 索引 0 表示单位元"""
    def mul(i, j):
        if i == 0: return (j, 1)
        if j == 0: return (i, 1)
        if i == j: return (0, -1)
        k, sgn, L = line_of[(i, j)]
        return (k, sgn * signs[L])
    return mul

def assoc(mul, x, y, z):
    """[x,y,z] = (xy)z - x(yz), 基元输入, 返回 (基, 系数) 差; 用字典表示"""
    a, ca = mul(x, y); r1, c1 = mul(a, z); c1 *= ca
    b, cb = mul(y, z); r2, c2 = mul(x, b); c2 *= cb
    d = {}
    d[r1] = d.get(r1, 0) + c1
    d[r2] = d.get(r2, 0) - c2
    return {k: v for k, v in d.items() if v != 0}

def is_alternative(mul):
    for i in PTS:
        for j in PTS:
            for k in PTS:
                A1 = assoc(mul, i, j, k)
                A2 = assoc(mul, j, i, k)
                # [x,y,z] + [y,x,z] = 0
                s = dict(A1)
                for t, v in A2.items(): s[t] = s.get(t, 0) + v
                if any(v != 0 for v in s.values()): return False
    return True

good = []
for bits in iproduct((1, -1), repeat=7):
    signs = dict(zip(LINES, bits))
    if is_alternative(build(signs)): good.append(bits)

P(f"  128 种定向中满足交错律的: **{len(good)}**")
P(f"  比值 = {len(good)}/128 = 1/{128//len(good) if good else 0}")
P("")
P("  ⟹ 加法骨架 (Fano 关联) 把 128 压到 %d, 压缩比 %d 倍。" % (len(good), 128 // len(good)))
P("     「稀释」的可算读数: 提升到 R 之后, 加法骨架仍锁死 %d/128 = %.4f 的选择空间,"
  % (128 - len(good), (128 - len(good)) / 128))
P("     剩下 %d 种是真正外部指定的自由度。" % len(good))

H("C  7 个标号点上的 Fano 平面数 —— 两路")
cnt = 0
allpts = set(PTS)
for perm in permutations(PTS):
    m = {p: perm[p - 1] for p in PTS}
    imgs = {tuple(sorted(m[x] for x in L)) for L in LINES}
    if imgs == set(LINES): cnt += 1
P(f"  路1 穷举: |Aut(Fano)| = {cnt}   (应 168 = |PGL(3,2)|)")
P(f"  路2 商:   7! / |Aut| = {5040} / {cnt} = {5040 // cnt}   = 标号 Fano 平面数")
P(f"  ⚠ 5040 = 7! 即已记录的 32D 那堵墙 (组合穷尽 = 拓扑边界)")
P(f"  ⟹ 每个 Fano 平面上 {len(good)} 种乘法 ⟹ 全体八元数乘法表 = "
  f"{5040 // cnt} x {len(good)} = {5040 // cnt * len(good)}")
P(f"     (文献值 480, 若相符则本脚本与文献互验; 不符则本脚本的交错律测试范围偏窄)")

H("汇总")
P(f"  A  Fano 关联矩阵 F2-秩 {rk}, 核维 {7-rk}  ——「核在 1D∩2D」在本复形上不成立, 需换复形")
P(f"  B  128 -> {len(good)}  ——「稀释」= 加法骨架仍锁 {128-len(good)}/128,"
  f" 乘法真正自由的只有 {len(good)} 种")
P(f"  C  |Aut(Fano)| = {cnt} = 168 (两路合), 标号 Fano {5040//cnt} 个, "
  f"乘法表总数 {5040//cnt*len(good)}")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fano_orientation_dilution_results.txt")
with open(out, "w", encoding="utf-8") as f: f.write(_buf.getvalue())
print(f"\n[written] {out}")
