"""一个完整周期要几次 S⁰：不握手（分裂仿射群 AGL(d,2)）时，单个映射能否一圈走遍 2^d 个地址？（v615，V 11-08）

完整周期的 S⁰ 次数与背景空间（坐标轴）相关；1D 施加 1 次基础；与其他对象握手也施加 S⁰；满足局部与全集定向。
框架已有：`intel v577/八步钟即四阶加翻号`（d=3：不裂 1344 里 4 阶提升全为 8 阶，8 ＝ 4 × 一次翻号）·
          `W³ ⟦锚:缺席点钉旋转放定向⟧`（转动就地消化，−I 留为全局一位）。
预注册主张：AGL(d,2) 含 2^d-循环（一圈走遍全部地址）⟺ d ≤ 2；d=3 时最大 2-幂阶为 4，差 ×2 ＝ 一次翻号。
证伪臂：若 d=3 也有 8-循环，「3D 起需要握手那一位」不成立。
"""
from itertools import product
FAILS = []
def check(n, c):
    print(("PASS " if c else "FAIL ") + n)
    if not c: FAILS.append(n)
def gl(d):
    vecs = list(range(1, 2 ** d))
    out = []
    for cols in product(vecs, repeat=d):
        span = {0}
        for c in cols: span |= {s ^ c for s in span}
        if len(span) == 2 ** d: out.append(cols)
    return out
def apply(cols, x):
    y = 0
    for i, c in enumerate(cols):
        if (x >> i) & 1: y ^= c
    return y
res = {}
for d in range(1, 5):
    G = gl(d); N = 2 ** d
    maxord, full, cnt = 0, 0, {}
    for A in G:
        img = [apply(A, x) for x in range(N)]
        for b in range(N):
            perm = [img[x] ^ b for x in range(N)]
            seen, o = [False] * N, 1
            lens = []
            for s in range(N):
                if not seen[s]:
                    l, t = 0, s
                    while not seen[t]: seen[t] = True; t = perm[t]; l += 1
                    lens.append(l)
            from math import lcm
            o = lcm(*lens)
            maxord = max(maxord, o)
            if lens == [N]: full += 1
            p2 = o & -o
            cnt[p2] = cnt.get(p2, 0) + 1
    res[d] = (len(G) * N, maxord, full, max(cnt))
    print(f"d={d}: |AGL|={len(G)*N} · 最大阶 {maxord} · 2^d-循环（一圈走遍 {N} 址）{full} 个 · 最大 2-幂阶 {max(cnt)} · 缺口 ×{N // max(cnt)}")
check("d=1：有 2-循环（1 根轴 1 次 S⁰ 就走遍）", res[1][2] > 0)
check("d=2：有 4-循环（不握手也走遍）", res[2][2] > 0)
check("[证伪臂] d=3：0 个 8-循环，最大 2-幂阶 4 ⟹ 缺 ×2 ＝ 一次翻号", res[3][2] == 0 and res[3][3] == 4)
# v615 当场更正：初稿此处判「d=3 缺口 ×2 与 v577 同值」并据此说「翻号补上了地址周期」。☠ 同值异物：
#   不裂 G 由 𝕆 自同构组成，恒固定 e₀=1（地址 000），它的 8 阶走的是 4 个单位 × 正负号，不是 8 个地址（`v577/三个8不可合并`）。
print("  ⚠ d=3 地址缺口 ×2 与 v577「8 ＝ 4 × 翻号」只是同值：G 固定原点，不在地址上走 8-循环")
print(f"d=4：最大 2-幂阶 {res[4][3]}，2^4-循环 {res[4][2]} 个 ⟹ 缺口 ×{16 // res[4][3]}")
print("\n[上界] 任意扩张 1 → 𝔽₂^d → E → GL(d,2) → 1：元素阶的 2-部分 ≤ 2·(GL(d,2) 中最大幺幂阶) = 2^(⌈log₂d⌉+1)")
print("    （g 的像阶 m ⟹ g^m ∈ 𝔽₂^d，指数 2 ⟹ g^{2m}=1；GL(d,2) 的 2-部分来自幺幂部分，Jordan 块长 d 时阶 2^⌈log₂d⌉）")
from math import ceil, log2
def unip_max(d):  # 实算 GL(d,2) 最大 2-幂阶（d ≤ 4），对照闭式
    best = 1
    for A in gl(d):
        x, o = list(range(2 ** d)), 1
        cur = [apply(A, v) for v in range(2 ** d)]
        while cur != list(range(2 ** d)):
            cur = [apply(A, v) for v in cur]; o += 1
        best = max(best, o & -o)
    return best
for d in range(1, 5):
    um = unip_max(d); closed = 2 ** ceil(log2(d)) if d > 1 else 1
    check(f"d={d}: GL(d,2) 最大 2-幂阶 实算 {um} ＝ 闭式 {closed}", um == closed)
for d in range(1, 9):
    b = 2 ** ((ceil(log2(d)) if d > 1 else 0) + 1)
    print(f"    d={d}: 抽象阶上界 2-部分 ≤ {b} · 需要 2^d = {2**d} · 上界{'不排除' if b >= 2**d else '排除'}")
check("抽象阶上界只排除 d ≥ 4（作用于地址时扩张落在 AGL(d,2) 内，d=3 已是 0 个 8-循环；v615 原印「⟹ d ≤ 3 能走遍」已撤）", all((2 ** ((ceil(log2(d)) if d > 1 else 0) + 1) >= 2 ** d) == (d <= 3) for d in range(1, 30)))
check("ℤ/2^d（带进位的地址）恒有 2^d-循环 x ↦ x+1", all(len({(k) % 2 ** d for k in range(2 ** d)}) == 2 ** d for d in range(1, 9)))

print("\n" + ("0 FAIL" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}"))
