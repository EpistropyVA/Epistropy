# -*- coding: utf-8 -*-
"""探索件：分配律 == 乘法是加法的自同态？

预注册（跑之前写下，哪一格会 FAIL）：
 P1 F2^3 上固定单位 e 的双线性幺结合乘法，穷举 8^4=4096 张表（基 e,b1,b2），其中是域的恰 8 张 ⟹ 7 个 e 共 56。不是 8 ⟹ FAIL。
 P2 全部幺结合结构按同构类分组，每类计数（跨 7 个 e 的合计）= 168/|Aut类|（轨道-稳定子）。任一类不等 ⟹ FAIL。
 P3 56 = GL(3,2) 对一张固定 F8 乘法表的轨道大小，稳定子 3。两条算法（P1 穷举 / P3 群作用）独立。
 P4 循环群 Z/n (n<=30)：固定单位 e 的双可加乘法，穷举 c=m(1,1)，恰 1 张当且仅当 e 是生成元，否则 0；合计 phi(n)。
 P5 不要分配律时的对照：Z/4 载体上固定单位 e=1 的幺半群表（穷举 4^9），计数应 >1；要求对给定 + 分配后恰 1。
    若不加分配律也恰 1 ⟹ 分配律没有在砍 ⟹ 主张失败。
"""
import itertools
from math import gcd

# ---- F2^3：向量用 0..7 的 3 位整数，加法 xor ----
V = range(8)


def bilinear_table(e, b1, b2, prods):
    """基 (e,b1,b2)，e 为单位；prods = (b1b1,b1b2,b2b1,b2b2)。返回 8x8 表。"""
    basis = (e, b1, b2)
    # 坐标
    coord = {}
    for c in itertools.product((0, 1), repeat=3):
        x = 0
        for ci, bi in zip(c, basis):
            if ci:
                x ^= bi
        coord[x] = c
    assert len(coord) == 8
    bb = [[e, b1, b2], [b1, prods[0], prods[1]], [b2, prods[2], prods[3]]]
    t = [[0] * 8 for _ in V]
    for x in V:
        for y in V:
            r = 0
            for i in range(3):
                for j in range(3):
                    if coord[x][i] and coord[y][j]:
                        r ^= bb[i][j]
            t[x][y] = r
    return t


def is_assoc(t):
    return all(t[t[a][b]][c] == t[a][t[b][c]] for a in V for b in V for c in V)


def is_field(t):
    # 无零因子 ＋ 交换（有限结合无零因子 ⟹ 除环 ⟹ Wedderburn 域，这里直接查交换作自检）
    nzd = all(t[a][b] != 0 for a in range(1, 8) for b in range(1, 8))
    comm = all(t[a][b] == t[b][a] for a in V for b in V)
    return nzd, comm


def invariant(t):
    """同构类不变量：交换否 · 幂零元数 · 幂等元数 · 单位数 · 元素阶谱。"""
    comm = all(t[a][b] == t[b][a] for a in V for b in V)
    idem = sum(1 for a in V if t[a][a] == a)
    nil = 0
    for a in V:
        x = a
        for _ in range(8):
            x = t[x][a]
        if x == 0:
            nil += 1
    one = next(e for e in V if all(t[e][x] == x and t[x][e] == x for x in V))
    units = sum(1 for a in V if any(t[a][b] == one and t[b][a] == one for b in V))
    return (comm, idem, nil, units)


# 全部线性自同构（GL(3,2)）：列 = 三个基向量的像
def gl32():
    out = []
    for a, b, c in itertools.product(range(1, 8), repeat=3):
        if len({0, a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c}) == 8:
            m = [0] * 8
            for x in V:
                r = 0
                if x & 1:
                    r ^= a
                if x & 2:
                    r ^= b
                if x & 4:
                    r ^= c
                m[x] = r
            out.append(m)
    return out


GL = gl32()
assert len(GL) == 168


def act(g, t):
    inv = [0] * 8
    for x in V:
        inv[g[x]] = x
    return tuple(tuple(g[t[inv[a]][inv[b]]] for b in V) for a in V)


all_tables = {}  # 表（规范元组）→ e
for e in range(1, 8):
    # 取补基
    rest = [x for x in V if x not in (0, e)]
    b1 = rest[0]
    b2 = next(x for x in rest if x not in (b1, b1 ^ e))
    for prods in itertools.product(V, repeat=4):
        t = bilinear_table(e, b1, b2, prods)
        if is_assoc(t):
            all_tables[tuple(tuple(r) for r in t)] = e

print("幺结合乘法总数（7 个 e 合计）:", len(all_tables))
fields = [t for t in all_tables if is_field(t) == (True, True)]
print("P1 域表数:", len(fields), "（预注册 56）")
print("   无零因子但不交换的数:", sum(1 for t in all_tables if is_field(t) == (True, False)))

# 按 GL 轨道分类
seen = set()
classes = []
for t in all_tables:
    if t in seen:
        continue
    orb = {act(g, t) for g in GL}
    stab = sum(1 for g in GL if act(g, t) == t)
    assert orb <= set(all_tables), "轨道跑出穷举集 ⟹ 穷举不全"
    seen |= orb
    assert len(orb) * stab == 168
    classes.append((len(orb), stab, invariant(t)))
classes.sort()
print("P2 轨道（大小, 稳定子, (交换,幂等数,幂零数,单位数)）:")
for c in classes:
    print("   ", c)
print("   轨道和 =", sum(c[0] for c in classes), "应等于", len(all_tables))

f0 = fields[0]
orb0 = {act(g, f0) for g in GL}
stab0 = sum(1 for g in GL if act(g, f0) == f0)
print("P3 F8 表 GL 轨道:", len(orb0), "稳定子:", stab0, "· 轨道 == 穷举域集:", orb0 == set(fields))

# ---- P4 循环群 ----
ok = True
for n in range(2, 31):
    total = 0
    for e in range(n):
        cnt = 0
        for c in range(n):  # 双可加 ⟹ m(a,b)=abc
            if all((e * b * c) % n == b % n and (b * e * c) % n == b % n for b in range(n)):
                cnt += 1
        assert cnt == (1 if gcd(e, n) == 1 else 0), (n, e, cnt)
        total += cnt
    phi = sum(1 for k in range(1, n + 1) if gcd(k, n) == 1)
    assert total == phi
print("P4 Z/n n=2..30 通过：固定 e 恰 1 张当且仅当 e 是生成元，合计 phi(n)")

# ---- P5 对照：不要分配律 ----
n = 4
inner = [1, 2, 3, 0]  # 非单位元：e=1 时，其余元素 0,2,3
els = [0, 1, 2, 3]
others = [0, 2, 3]
cnt_monoid = cnt_dist = 0
for vals in itertools.product(els, repeat=9):
    t = {}
    it = iter(vals)
    for a in others:
        for b in others:
            t[(a, b)] = next(it)
    for x in els:
        t[(1, x)] = x
        t[(x, 1)] = x
    if all(t[(t[(a, b)], c)] == t[(a, t[(b, c)])] for a in els for b in els for c in els):
        cnt_monoid += 1
        if all(t[(a, (b + c) % 4)] == (t[(a, b)] + t[(a, c)]) % 4 and t[((b + c) % 4, a)] == (t[(b, a)] + t[(c, a)]) % 4 for a in els for b in els for c in els):
            cnt_dist += 1
print("P5 Z/4 载体 e=1：幺半群表", cnt_monoid, "· 其中对给定 + 分配的", cnt_dist, "（预注册 1）")
