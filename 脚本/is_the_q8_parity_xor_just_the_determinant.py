# -*- coding: utf-8 -*-
"""
辖域：384 个容许双射 phi: F_2^3 -> Q8（条件 phi(x XOR 111) = -phi(x)）全部穷举，非抽样。
精确算术（整数矩阵行列式，无浮点）。

问的是什么：⟦锚:护边球⟧ 的 192:192 分割，外部臂实测与「perm 奇偶 XOR flip 奇偶」
逐元素重合，但报「该组合读法有无几何意义不在辖域内」。本脚本只判一件事——
那个 XOR 是不是带符号置换矩阵的行列式，即 B_4 = S_4 ⋉ (Z/2)^4 的定向字符。

本脚本不重建握手环面 T，不独立复核「闭合集 == 异侧集」那一步（那一步仍是转述）。

预注册（跑前写死，跑完不改）：
  P1  (perm, flip) -> phi 是双射：384 个参数给 384 个互异的映射
  P2  对全部 384 个：det(带符号置换矩阵) == sgn(perm) * (-1)^{#flip}
  P3  det = +1 的那 192 个参数构成 B_4 的子群（对乘法封闭、含单位元、含逆）
  P4  det = -1 的那 192 个是该子群的陪集（非子群：不含单位元）
  P5  |B_4| = 384 且 |B_4^+| = 192
证伪臂：把 det 换成只读 sgn(perm)（丢掉 flip 那一半），P2 必须 FAIL —— 若仍 PASS，
  说明该闸没在测 flip 这一位，是恒真闸。
"""

from itertools import permutations, product

# Q8 表示为 (符号, 单位)：单位 0,1,2,3 = 1,i,j,k
UNITS = [0, 1, 2, 3]


def sgn(perm):
    """置换奇偶：+1 偶 / -1 奇。逆序数计数。"""
    inv = 0
    n = len(perm)
    for a in range(n):
        for b in range(a + 1, n):
            if perm[a] > perm[b]:
                inv += 1
    return -1 if inv % 2 else 1


def det4(mat):
    """4x4 整数矩阵行列式，Laplace 展开（精确整数，无浮点）。"""
    n = len(mat)
    if n == 1:
        return mat[0][0]
    total = 0
    for c in range(n):
        if mat[0][c] == 0:
            continue
        minor = [row[:c] + row[c + 1:] for row in mat[1:]]
        total += ((-1) ** c) * mat[0][c] * det4(minor)
    return total


def build_phi(perm, flip):
    """4 个甲板对 {x, x^7}（代表 x=0,1,2,3）-> Q8 的 4 个 {q,-q} 对。
    flip[a]=0 时代表元取 +q，=1 时取 -q；对偶点自动取相反号。
    返回 dict: F_2^3 的 8 个点 -> (符号, 单位)。"""
    phi = {}
    for a in range(4):
        q = perm[a]
        s = -1 if flip[a] else 1
        phi[a] = (s, q)
        phi[a ^ 7] = (-s, q)
    return phi


def signed_matrix(perm, flip):
    """(perm, flip) 对应的带符号置换矩阵：第 a 列在第 perm[a] 行放 ±1。"""
    m = [[0] * 4 for _ in range(4)]
    for a in range(4):
        m[perm[a]][a] = -1 if flip[a] else 1
    return m


def compose(p1, f1, p2, f2):
    """B_4 的乘法：(p1,f1)·(p2,f2)，作用在带符号置换矩阵乘法上。"""
    perm = tuple(p1[p2[a]] for a in range(4))
    flip = tuple(f1[p2[a]] ^ f2[a] for a in range(4))
    return perm, flip


def main():
    lines = []
    params = [(p, f) for p in permutations(range(4))
              for f in product((0, 1), repeat=4)]
    lines.append("=" * 70)
    lines.append("384 个容许双射与 B_4 = S_4 ⋉ (Z/2)^4")
    lines.append("=" * 70)
    lines.append(f"参数个数 |S_4| x |(Z/2)^4| = {len(params)}")
    lines.append(f"P5 (|B_4| = 384): {len(params) == 384}")

    # P1
    phis = {}
    for p, f in params:
        key = tuple(sorted(build_phi(p, f).items()))
        phis.setdefault(key, []).append((p, f))
    lines.append(f"P1  互异 phi 个数: {len(phis)} | 双射: {len(phis) == 384}")

    # P2 主臂
    ok = 0
    bad = []
    for p, f in params:
        d = det4(signed_matrix(p, f))
        pred = sgn(p) * ((-1) ** sum(f))
        if d == pred:
            ok += 1
        else:
            bad.append((p, f, d, pred))
    lines.append(f"P2  det == sgn(perm)*(-1)^#flip : {ok}/384"
                 f" | PASS: {ok == 384}")
    if bad:
        lines.append(f"    反例前 3 个: {bad[:3]}")

    # 证伪臂：只读 sgn(perm)
    ok2 = sum(1 for p, f in params
              if det4(signed_matrix(p, f)) == sgn(p))
    lines.append(f"证伪臂  det == sgn(perm)（丢掉 flip）: {ok2}/384"
                 f" | 应当 FAIL: {ok2 != 384}")

    # P3 / P4
    plus = {(p, f) for p, f in params if det4(signed_matrix(p, f)) == 1}
    minus = {(p, f) for p, f in params if det4(signed_matrix(p, f)) == -1}
    lines.append(f"det=+1 个数: {len(plus)} | det=-1 个数: {len(minus)}")
    ident = (tuple(range(4)), (0, 0, 0, 0))
    closed = all(compose(*a, *b) in plus for a in list(plus)[:40]
                 for b in list(plus)[:40])
    lines.append(f"P3  det=+1 含单位元: {ident in plus}"
                 f" | 抽 40x40 乘法封闭: {closed}")
    closed_full = all(compose(*a, *b) in plus for a in plus for b in plus)
    lines.append(f"    全 192x192 = 36864 次乘法全封闭: {closed_full}")
    lines.append(f"P4  det=-1 不含单位元（非子群）: {ident not in minus}")
    lines.append(f"P5  |B_4^+| = 192: {len(plus) == 192}")

    lines.append("")
    lines.append("⚠ 本脚本未重建握手环面 T，未独立复核「闭合集 == det 异侧集」。")
    lines.append("   那一步来自外部臂，状态为转述未亲验。")

    text = "\n".join(lines)
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
