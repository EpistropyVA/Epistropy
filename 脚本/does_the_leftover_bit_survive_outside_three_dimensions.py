"""
does_the_leftover_bit_survive_outside_three_dimensions.py

算什么：`谱序列 §8.5`「余位 ＝ det」指认的两道检验。
        L1 族检验：𝔽₂ⁿ（n＝2,3,4,5）上「收进原点」的容量增益 g(n) ＝ (2ⁿ−1) − 1（§8.1 增长律）
           对整体性声明 s(n) ＝ log₂((2ⁿ)!/|AGL(n,2)|)，整数账余位 r(n) ＝ g(n) − ⌈s(n)⌉。
           几何定向在每个 n 都恰为 1 位（det ＝ ±1）；若「余位 ＝ 定向」是机制，r(n) 应恒为 1。
        L2 标号层有没有「恰 1 位」的定向细化：AGL(3,2) 的导群阶（完全群 ⟹ 无指数 2 子群
           ⟹ 8 点标号结构上不存在把 30 加倍成 60 的等变细化）；对照：带乘法的结构（𝔽₈ 域结构，
           稳定子 AΓL(1,8)）个数与位数。
辖域：L1 的 g(n) 取增长律闭式，n＝2,3 另以 K_m 的圈秩直接核；s(n) 的结构数 n＝2,3 以全枚举核。
      L2 只做 n＝3。
预注册（运行前写）：
  L1 r(3) ＝ 1（复现闸）；检验格：r(2) 与 r(4) 是否为 1。FAIL 格（对「机制」读法）：任一 ≠ 1。
  L2 AGL(3,2) 导群阶 ＝ 1344（完全）；𝔽₈ 域结构数 ＝ 240 ＝ 30 × 8，log₂240 > 6。
证伪臂：L1 若 r(2)＝r(4)＝1 则「只在 n＝3」的说法 FAIL，照报。
"""
import io
import itertools
from math import factorial, log2, ceil

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_the_leftover_bit_survive_outside_three_dimensions_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def agl_order(n):
    o = 2 ** n
    for i in range(n):
        o *= (2 ** n - 2 ** i)
    return o


def cycle_rank_complete(m):
    return m * (m - 1) // 2 - (m - 1)


def count_affine_structures(n):
    """(2ⁿ)! 个标号下标准 2-flat 族（n＝2 时为全部 4 点集，退化）的互异像数；只在 n ≤ 3 枚举。"""
    N = 2 ** n
    flats = set()
    for a, b, c in itertools.combinations(range(N), 3):
        d = a ^ b ^ c
        if d not in (a, b, c):
            flats.add(frozenset((a, b, c, d)))
    seen = set()
    for p in itertools.permutations(range(N)):
        seen.add(frozenset(frozenset(p[x] for x in f) for f in flats))
    return len(seen)


log("== L1 族检验 ==")
rows = []
for n in (2, 3, 4, 5):
    m = 2 ** n - 1
    gain = (m + 1) * m // 2 - m - cycle_rank_complete(m)
    assert gain == m - 1
    structs = factorial(2 ** n) // agl_order(n)
    chk = count_affine_structures(n) if n <= 3 else None
    s = log2(structs) if structs > 1 else 0.0
    r = gain - ceil(s)
    rows.append((n, r))
    log(f"  n={n}: 增益 g ＝ {gain} · |AGL| ＝ {agl_order(n)} · 结构数 ＝ {structs}"
        f"{'（枚举 ' + str(chk) + '）' if chk is not None else ''} · s ＝ {s:.3f} · 整数账余位 r ＝ {gain} − {ceil(s)} ＝ {r} · 实数账余 {gain - s:.3f}")
r_of = dict(rows)
log(f"复现闸 r(3) ＝ 1 : {'PASS' if r_of[3] == 1 else 'FAIL'}")
log(f"检验格「余位恒为 1」: {'PASS' if all(v == 1 for v in r_of.values()) else 'FAIL'} · r ＝ {r_of}")
log(f"证伪臂「r(2)＝r(4)＝1」: {'成立（只在 n＝3 的说法 FAIL）' if r_of[2] == 1 and r_of[4] == 1 else '不成立'}")

log("\n== L2 标号层的定向细化 ==")
N = 8


def lin(M):
    out = []
    for x in range(N):
        y = 0
        for i in range(3):
            if bin(M[i] & x).count("1") & 1:
                y |= 1 << i
        out.append(y)
    return tuple(out)


gens = [tuple(x ^ 1 for x in range(N)), lin((0b010, 0b100, 0b011)), lin((0b011, 0b010, 0b100))]


def mul(p, q):
    return tuple(p[q[x]] for x in range(N))


def inv(p):
    r = [0] * N
    for x, y in enumerate(p):
        r[y] = x
    return tuple(r)


def closure(gs):
    ident = tuple(range(N))
    seen, frontier = {ident}, [ident]
    while frontier:
        nxt = []
        for a in frontier:
            for gg in gs:
                b = mul(gg, a)
                if b not in seen:
                    seen.add(b)
                    nxt.append(b)
        frontier = nxt
    return seen


G = closure(gens)
log(f"  生成群阶 ＝ {len(G)}（|AGL(3,2)| ＝ 1344 {'PASS' if len(G) == 1344 else 'FAIL'}）")
Gl = sorted(G)
comm = set()
for a in gens:
    ai = inv(a)
    for b in Gl:
        comm.add(mul(mul(a, b), mul(ai, inv(b))))
D = closure(sorted(comm))
# 导群由生成元与全体元素的换位子及其共轭生成；对共轭取闭包
changed = True
while changed:
    changed = False
    for gg in gens:
        gi = inv(gg)
        for d in list(D):
            c = mul(mul(gg, d), gi)
            if c not in D:
                D = closure(sorted(D | {c}))
                changed = True
                break
        if changed:
            break
log(f"  导群阶 ＝ {len(D)} ⟹ {'完全群，无指数 2 子群' if len(D) == 1344 else '阿贝尔化阶 ' + str(1344 // len(D))} : {'PASS' if len(D) == 1344 else 'FAIL'}")
log(f"  ⟹ 8 点标号结构上把 30 加倍成 60 的等变细化个数 ＝ {0 if len(D) == 1344 else '未定'}；log₂60 ＝ {log2(60):.3f} 只在标号账之外（ℝ³ 嵌入的 det）成立")
afl = 8 * 7 * 3
log(f"  对照：𝔽₈ 域结构（稳定子 AΓL(1,8)，阶 {afl}）个数 ＝ {factorial(8) // afl} ＝ 30 × {factorial(8) // afl // 30} · log₂ ＝ {log2(factorial(8) // afl):.3f}"
    f" · 对 6 位 {'装不下' if log2(factorial(8) // afl) > 6 else '装得下'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
