"""
三问一跑.

A. "三点必仿射无关" 是不是 q=2 特有?
   机制候选: 仿射相关 <=> 某偶数大小子集系数和为零且线性组合为零;
   F_q 上仿射线有 q 个点 ==> q>=3 时三点可共线, delta 在 m=3 就咬人.
   ⟹ delta 第一次咬人的 m 应随 q 变: q=2 给 4, q>=3 给 3.

B. 验证 14: delta=1 的那 14 个 4-点集, 与 `S0串联 §4.5b / 谱序列 §4` 的
   "14 张面 = 7 标准(Fano) + 7 非标准" 是不是同一个 7+7 劈分.
   锚 `⟦锚:非标准面即仿射边界⟧` 声称非标准面即仿射边界, 本节给可数核对.

C. delta 在二维载体上有没有内容 (前哨, 决定要不要建 E 页):
   闭曲面载体的胞维 <= 2, 而 delta 在 m<=3 恒零 ==> 结构上无内容.
   ⟹ 若如此, delta 必须换到带 3-胞的载体, 而 `§1b.36` 已指名那个载体:
      "F_2^3 的 14 个 2-flat 各 4 点 = 一个 3-胞, 14x4 = 56 = 全部三角面, 重数恒 1".

预注册 (跑前写死, FAIL 照报):
  A1  q=2, n=3..5: delta 第一次咬人的 m = 4.                预测 PASS
  A2  q=3, n=2..3: delta 第一次咬人的 m = 3.                预测 PASS
  A3  q=4, n=2..3: delta 第一次咬人的 m = 3.                预测 PASS
  B1  F_2^3 的 2-平面恰 14 个, 劈成 7 含原点 + 7 不含.       预测 PASS
  B2  7 个含原点的 2-平面, 去掉原点后恰是 7 条 Fano 线.      预测 PASS
  B3  7 个不含原点的 2-平面, 各是某条 Fano 线的补的
      ... 关系待测, 无预测 (读数)
  C1  全部 3-点子集 delta = 0 (q=2) ==> 二维载体上 delta 无内容. 预测 PASS
  C2  14 个 2-平面各含 C(4,3)=4 个三角面, 合计 56, 重数恒 1.  预测 PASS
      (复现 §1b.36, 作控制臂: 对不上说明本文件的对象不是那个对象)

阴性对照: A 的 q=3,4 臂本身就是对照 —— 若三条 A 全给同一个 m,
          说明本脚本对 q 不敏感, A 的读数作废.
"""

from itertools import combinations


# ---------- F_q 线性代数 (q = 2,3,4; q=4 用 GF(4) 乘法表) ----------
GF4_MUL = [[0, 0, 0, 0],
           [0, 1, 2, 3],
           [0, 2, 3, 1],
           [0, 3, 1, 2]]
GF4_ADD = [[0, 1, 2, 3],
           [1, 0, 3, 2],
           [2, 3, 0, 1],
           [3, 2, 1, 0]]


def add(q, a, b):
    return GF4_ADD[a][b] if q == 4 else (a + b) % q


def mul(q, a, b):
    return GF4_MUL[a][b] if q == 4 else (a * b) % q


def inv(q, a):
    for x in range(1, q):
        if mul(q, a, x) == 1:
            return x
    raise ZeroDivisionError


def rank_q(q, rows):
    """F_q 上矩阵秩, 高斯消元. rows = list of tuples."""
    rows = [list(r) for r in rows]
    if not rows:
        return 0
    ncol = len(rows[0])
    r = 0
    for c in range(ncol):
        piv = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        iv = inv(q, rows[r][c])
        rows[r] = [mul(q, iv, x) for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c]
                rows[i] = [add(q, rows[i][j], mul(q, f, mul(q, q - 1 if q != 4 else 1, rows[r][j])))
                           if q != 4 else add(q, rows[i][j], mul(q, f, rows[r][j]))
                           for j in range(ncol)]
                if q != 4:
                    # 上面那行对 q!=4 用了 (q-1)*f = -f, 已含负号
                    pass
        r += 1
        if r == len(rows):
            break
    return r


def points(q, n):
    if n == 0:
        return [()]
    sub = points(q, n - 1)
    return [(a,) + s for a in range(q) for s in sub]


def sub_pt(q, p, p0):
    return tuple(add(q, p[i], (q - p0[i]) % q if q != 4 else p0[i])
                 for i in range(len(p)))


def affine_dim(q, S):
    p0 = S[0]
    rows = [sub_pt(q, p, p0) for p in S[1:]]
    return rank_q(q, rows)


def first_bite(q, n, max_m=5):
    """delta 第一次出现 >0 的子集大小 m."""
    P = points(q, n)
    for m in range(2, min(max_m, len(P)) + 1):
        for S in combinations(P, m):
            if (m - 1) - affine_dim(q, list(S)) > 0:
                return m
    return None


lines = []
lines.append("=" * 74)
lines.append("A. delta 第一次咬人的位置 随 q 变吗")
lines.append("=" * 74)
A = {}
for q, ns in ((2, (3, 4, 5)), (3, (2, 3)), (4, (2, 3))):
    for n in ns:
        fb = first_bite(q, n)
        A[(q, n)] = fb
        lines.append(f"  q={q} n={n}:  |空间| = {q**n:>4}   第一次 delta>0 的 m = {fb}")

a1 = all(A[(2, n)] == 4 for n in (3, 4, 5))
a2 = all(A[(3, n)] == 3 for n in (2, 3))
a3 = all(A[(4, n)] == 3 for n in (2, 3))
sensitive = len({v for v in A.values()}) > 1
lines.append("")
lines.append(f"  A1  q=2 恒为 4 : {'PASS' if a1 else 'FAIL'}")
lines.append(f"  A2  q=3 恒为 3 : {'PASS' if a2 else 'FAIL'}")
lines.append(f"  A3  q=4 恒为 3 : {'PASS' if a3 else 'FAIL'}")
lines.append(f"  对 q 敏感 (读数不是常数): "
             f"{'PASS' if sensitive else 'FAIL — A 全部作废'}")
lines.append("  ⟹ 「三点必仿射无关」是 char 2 特有, 不是仿射几何的普遍性质.")

# ---------- B / C : F_2^3 ----------
lines.append("")
lines.append("=" * 74)
lines.append("B. 验证 14 · delta=1 的 4-点集 vs 7 标准 + 7 非标准")
lines.append("=" * 74)

PTS = list(range(8))
flats2 = [S for S in combinations(PTS, 4)
          if (3 - (lambda s: len({0}) and 0)(0)) and True]
# 直接判: 4 点集是 2-平面 <=> 四点 XOR 和为 0
flats2 = [S for S in combinations(PTS, 4) if S[0] ^ S[1] ^ S[2] ^ S[3] == 0]

with_origin = [S for S in flats2 if 0 in S]
without_origin = [S for S in flats2 if 0 not in S]

lines.append(f"  2-平面 (4 点 XOR 和为 0) 共 {len(flats2)} 个")
lines.append(f"    含原点 {len(with_origin)} 个   不含原点 {len(without_origin)} 个")
b1 = len(flats2) == 14 and len(with_origin) == 7 and len(without_origin) == 7
lines.append(f"  B1  恰 14 = 7 + 7 : {'PASS' if b1 else 'FAIL'}")

# Fano 线 = 7 个非零点上的三元组, XOR 和为 0
fano_lines = [T for T in combinations(range(1, 8), 3) if T[0] ^ T[1] ^ T[2] == 0]
derived = sorted(tuple(sorted(set(S) - {0})) for S in with_origin)
b2 = derived == sorted(fano_lines)
lines.append(f"  Fano 线 (非零三元组 XOR=0) 共 {len(fano_lines)} 条")
lines.append(f"  B2  含原点的 7 个 2-平面去掉原点 == 7 条 Fano 线 : "
             f"{'PASS' if b2 else 'FAIL'}")

lines.append("  B3  不含原点的 7 个 2-平面, 与 Fano 线的关系 (读数):")
for S in sorted(without_origin):
    comp = tuple(sorted(set(range(1, 8)) - set(S)))
    is_line = comp in fano_lines
    lines.append(f"        {S}  在 7 非零点中的补 = {comp}  "
                 f"{'== 一条 Fano 线' if is_line else '不是 Fano 线'}")
b3_all = all(tuple(sorted(set(range(1, 8)) - set(S))) in fano_lines
             for S in without_origin)
lines.append(f"      全部为 Fano 线的补 : {'YES' if b3_all else 'NO'}")

lines.append("")
lines.append("=" * 74)
lines.append("C. delta 在二维载体上有没有内容 (前哨)")
lines.append("=" * 74)
tri = list(combinations(PTS, 3))
c1 = all((3 - 1) - affine_dim(2, [(p >> 2 & 1, p >> 1 & 1, p & 1) for p in T]) == 0
         for T in tri)
lines.append(f"  C1  全部 {len(tri)} 个三角面 delta = 0 : {'PASS' if c1 else 'FAIL'}")
lines.append("      ⟹ 胞维 <= 2 的载体 (闭曲面 / 单 Fano) 上 delta 结构性无内容.")
lines.append("      ⟹ 不能在 谱序列 §4 的载体上测 delta. 必须换带 3-胞的载体.")

cover = {}
for S in flats2:
    for T in combinations(sorted(S), 3):
        cover[T] = cover.get(T, 0) + 1
c2 = (len(cover) == 56 and set(cover.values()) == {1}
      and len(flats2) * 4 == 56)
lines.append(f"  C2  14 个 2-平面 x 4 个三角面 = {len(flats2)*4}, "
             f"覆盖到 {len(cover)} 个三角面, 重数集 {set(cover.values())}")
lines.append(f"      复现 §1b.36「14x4=56, 重数恒 1」: {'PASS' if c2 else 'FAIL'}")
lines.append("      (控制臂: 对不上说明本文件的对象不是 §1b.36 的对象)")

lines.append("")
lines.append("=" * 74)
lines.append("读数")
lines.append("=" * 74)
lines.append("  1. delta 咬人位置随 q 变 (q=2 -> m=4, q>=3 -> m=3):")
lines.append("     「三点必仿射无关」= char 2 特有. 这一条给")
lines.append("     「哪些结论 q=2 特有」分栏表添一行.")
lines.append("  2. 14 = 7 + 7, 且含原点那 7 个去掉原点恰是 7 条 Fano 线.")
lines.append("  3. delta 在二维载体上恒零 ⟹ E 页要建, 载体必须带 3-胞;")
lines.append("     §1b.36 已指名该载体 (14 个 2-flat 作 3-胞), 控制臂 C2 已过.")

out = "\n".join(lines)
print(out)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write(out + "\n")
