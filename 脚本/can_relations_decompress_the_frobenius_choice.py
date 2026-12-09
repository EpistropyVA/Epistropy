"""Can relations decompress the Frobenius choice?

算什么：W³ 「缺口 = 一个 Z/3 = Frobenius」——Singer 循环 C = <g> 的生成元选哪一个（g, g², g⁴），
        问三层关系里有没有一层能把这个选择从结构里读回来（解压），还是选择必须外给（钥匙）。
        判据：某层关系的对称群 S（保该层全部关系的双射）中，正规化 C 的那部分以共轭作用在
        C 的 6 个生成元上；g 的轨道大小 1 ⟹ 该层能解压；3 ⟹ 不能，钥匙 log2(3) 位。
辖域：F_8 = F_2[t]/(t^3+t^2+1)（同 互洽（二） §1b.38），g = t，正规基 (β, β², β⁴)，β = t。
      三层：R1 关联（Fano 线 {a,b,a+b}）· R2 域（+ 与 ×）· R3 立方体几何（以正规基坐标落在
      {0,1}^3 上，O_h 中固定 000 的元素，即 48 个带符号置换里保 {0,1}^3 且固定原点者）。
      穷举：R1 枚举 7! = 5040 个点置换；R2 枚举 8! 中固定 0 的全部；R3 枚举 O_h 全 48 元。
预注册：R1 · R2 · R3 三层 g 的轨道全为 {g,g²,g⁴}（大小 3）。FAIL 格：任一层轨道为 1。
对照臂：同一共轭轨道代码在 R1 上必须分出 2 个轨道（7A {1,2,4} / 7B {3,5,6}），否则闸恒传递、0 bit。
钥匙臂：加一条「有序标架」关系（三轴各有名字），g 的轨道必须塌成 1——即钥匙确为 log2(3) 位。
"""
import itertools
import math
import sys

OUT = []


def say(s=""):
    OUT.append(s)
    print(s)


# ── F_8 ──
MOD = 0b1101  # t^3 + t^2 + 1


def mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0b1000:
            a ^= MOD
    return r


def power(a, k):
    r = 1
    for _ in range(k):
        r = mul(r, a)
    return r


g = 0b010  # t
assert len({power(g, k) for k in range(7)}) == 7, "t 非本原"
PTS = list(range(1, 8))
LINES = {frozenset((a, b, a ^ b)) for a in PTS for b in PTS if a < b}
assert len(LINES) == 7

# Singer 循环作为点置换；生成元 g^k 的乘法映射
def mult_map(c):
    return tuple(mul(c, x) for x in PTS)  # index x-1


GENS = {k: mult_map(power(g, k)) for k in range(1, 7)}
C = {mult_map(power(g, k)) for k in range(7)}


def compose(p, q):  # (p∘q)(x) = p(q(x)), perms as tuples over PTS
    return tuple(p[q[i] - 1] for i in range(7))


def inverse(p):
    inv = [0] * 7
    for i, v in enumerate(p):
        inv[v - 1] = i + 1
    return tuple(inv)


def orbit_of_generators(sym):
    """sym 中正规化 C 者以共轭作用在 6 个生成元上；返回轨道划分。"""
    norm = [h for h in sym if all(compose(compose(h, c), inverse(h)) in C for c in C)]
    key = {v: k for k, v in GENS.items()}
    parent = {k: k for k in GENS}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for h in norm:
        for k, m in GENS.items():
            j = key[compose(compose(h, m), inverse(h))]
            parent[find(k)] = find(j)
    orbs = {}
    for k in GENS:
        orbs.setdefault(find(k), []).append(k)
    return len(norm), sorted(sorted(o) for o in orbs.values())


# ── R1 关联 ──
R1 = [p for p in itertools.permutations(PTS)
      if all(frozenset(p[x - 1] for x in L) in LINES for L in LINES)]
n1, orb1 = orbit_of_generators(R1)
say(f"R1 关联：保线置换 {len(R1)} 个（预期 168）；其中正规化 C 者 {n1} 个（预期 21）")
say(f"   生成元轨道 {orb1}")
assert len(R1) == 168 and n1 == 21

# ── R2 域 ──
R2 = []
for p in itertools.permutations(PTS):
    f = (0,) + p  # f[x]
    if all(f[a ^ b] == f[a] ^ f[b] for a in range(8) for b in range(8)) and \
       all(f[mul(a, b)] == mul(f[a], f[b]) for a in range(8) for b in range(8)):
        R2.append(p)
n2, orb2 = orbit_of_generators(R2)
frob = tuple(mul(x, x) for x in PTS)
say(f"R2 域：保 + 与 × 的双射 {len(R2)} 个（预期 3 = Gal(F8/F2)）；Frobenius x↦x² 在其中：{frob in R2}")
say(f"   生成元轨道 {orb2}")
# 极小多项式：g^k 的共轭类
minpoly_class = {k: frozenset(power(g, (k * 2 ** i) % 7) for i in range(3)) for k in GENS}
say(f"   极小多项式分类（共轭根集）：{sorted({tuple(sorted(v)) for v in minpoly_class.values()})}")
assert len(R2) == 3 and frob in R2

# ── R3 立方体几何 ──
beta = g
NB = [beta, mul(beta, beta), power(beta, 4)]
# 正规基坐标：x = c0 β + c1 β² + c2 β⁴
to_xyz, from_xyz = {}, {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, b in zip(c, NB):
        if ci:
            v ^= b
    to_xyz[v] = c
    from_xyz[c] = v
assert len(to_xyz) == 8, "正规基不是基"
R3 = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((0, 1), repeat=3):
        def act(c, perm=perm, signs=signs):
            return tuple(c[perm[i]] ^ signs[i] for i in range(3))
        if act((0, 0, 0)) != (0, 0, 0):
            continue  # 固定原点
        R3.append(tuple(from_xyz[act(to_xyz[x])] for x in PTS))
n3, orb3 = orbit_of_generators(R3)
frob_in_cube = frob in R3
say(f"R3 立方体：O_h 中固定 000 者 {len(R3)} 个（预期 6 = 坐标置换）；Frobenius 是其中一个：{frob_in_cube}")
say(f"   其中正规化 C 者 {n3} 个；生成元轨道 {orb3}")
fx = [to_xyz[mul(b, b)] for b in NB]
say(f"   Frobenius 在坐标上：β→{fx[0]}, β²→{fx[1]}, β⁴→{fx[2]}（即 x→y→z→x，绕体对角线 120°）")

# ── 钥匙臂：有序标架 ──
# 关系加「三轴各有名字」：只留固定每根坐标轴的元素
labeled = [p for p in R1 if all(p[b - 1] == b for b in NB)]
nk, orbk = orbit_of_generators(labeled)
say(f"钥匙臂：给三轴命名后剩 {len(labeled)} 个对称；生成元轨道 {orbk}")

# ── 判定 ──
def orbit_of_g(orbs):
    return next(o for o in orbs if 1 in o)

checks = [
    ("R1 关联不能解压 Z/3", orbit_of_g(orb1) == [1, 2, 4]),
    ("R2 域不能解压 Z/3", orbit_of_g(orb2) == [1, 2, 4]),
    ("R3 立方体不能解压 Z/3", orbit_of_g(orb3) == [1, 2, 4]),
    ("对照：R1 能分开 7A/7B（2 个轨道）", orb1 == [[1, 2, 4], [3, 5, 6]]),
    ("钥匙：命名三轴后轨道塌成 1", orbit_of_g(orbk) == [1]),
]
say()
for name, ok in checks:
    say(f"[{'PASS' if ok else 'FAIL'}] {name}")
say(f"钥匙大小：log2(3) = {math.log2(3):.4f} 位")
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
sys.exit(0 if all(ok for _, ok in checks) else 1)
