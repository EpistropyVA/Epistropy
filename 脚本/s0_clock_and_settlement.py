# -*- coding: utf-8 -*-
"""载体定了之后的自由度：非单位轴的碰头表 ＝ 一台反馈钟。

对象：固定单位 e 的双线性乘法，加法群 F_q^r。r=2 时基 (e,y)，全表由 y*y = a e + b y 定，L_y 即友矩阵。
「钟的周期」＝ 单位在乘法下的阶，与框架级联的「周期」（im#n · 下一级）同名不同物，换算未证。

预注册（跑之前写下）：
 K1 r=2,q=2 四张表 (a,b)：(0,0) 幂零 · (0,1) 幂等 · (1,0) 周期 2 · (1,1) 周期 3 且为域。L_y 循环（可逆）⟺ a=1。
 K2 ÷ ⟺ x^2-bx-a 不可约。a=0 对一切 q 都无 ÷。b=0 仍有 ÷ ⟺ q 奇（q=2,3,5,7,11,13）。
 K3 F4：y 的轨道 e→y→e+y→e，加法碰头点 e+y 在第 2 拍。F8：两个本原多项式下，和为零的指数三元组恰 7 条，是一条的 Z/7 平移。
 K4 r=3,q=2 结合表 76 = 单钟（存在 b 使 e,b,b*b 成基）56 ＋ 双钟 20（交换 8 · 非交换 12）。
    双钟表里单位阶 <=2；周期>=3 ⟹ 单钟。÷ 的 8 张全部单钟、周期 7。
 K5 同一命题搬到 q=3：预期 FAIL（存在双钟而单位阶>=3），即「周期>=3 ⟹ 单钟」是 char 2 的。
 K6 F2^3 的 4096 张表在 Stab(e)（阶 24）下的轨道数：只报读数。
 K7 劈半型：r=2,q=2 的 (0,1) 表有 x≠y，x+y=e，xy=0，且 x↔y 是自同构 ⟹ 单位在 char 2 可被两个不同幂等元等权劈开，a+a=1 不是唯一的劈法。
 K8 4020 张非结合表：有多少张单个元素自碰就分叉（x(xx)≠(xx)x），多少张单元素全一致而两元素碰头才分叉。只报读数，后者 > 0 为 PASS。
"""
import itertools
import sys

results = []


def gate(name, ok, note=""):
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {note}")


# ---- r=2 ----
print("== r=2 ==")


def table2(q, a, b):
    def m(u, v):
        # (u0 e + u1 y)(v0 e + v1 y)，y*y = a e + b y
        c = u[1] * v[1]
        return ((u[0] * v[0] + c * a) % q, (u[0] * v[1] + u[1] * v[0] + c * b) % q)

    return m


def describe2(q, a, b):
    m = table2(q, a, b)
    els = list(itertools.product(range(q), repeat=2))
    one = (1, 0)
    y = (0, 1)
    seq, x = [y], y
    for _ in range(q * q + 2):
        x = m(x, y)
        seq.append(x)
    field = all(m(u, v) != (0, 0) for u in els for v in els if u != (0, 0) and v != (0, 0))
    per = next((k + 1 for k, s in enumerate(seq) if s == one), None)
    nil = (0, 0) in seq
    idem = m(y, y) == y
    return field, per, nil, idem


K1 = {}
for a, b in itertools.product(range(2), repeat=2):
    K1[(a, b)] = describe2(2, a, b)
    print(f"   q=2 y*y={a}e+{b}y  域={K1[(a, b)][0]} y 的周期={K1[(a, b)][1]} 幂零={K1[(a, b)][2]} 幂等={K1[(a, b)][3]}")
gate("K1 四格读数",
     K1[(0, 0)][2] and K1[(0, 1)][3] and K1[(1, 0)][1] == 2 and not K1[(1, 0)][0] and K1[(1, 1)][1] == 3 and K1[(1, 1)][0])
gate("K1 y 循环 ⟺ a=1", all((K1[k][1] is not None) == (k[0] == 1) for k in K1))

rows = {}
for q in (2, 3, 5, 7, 11, 13):
    fields = [(a, b) for a in range(q) for b in range(q) if describe2(q, a, b)[0]]
    rows[q] = (sum(1 for a, b in fields if a == 0), sum(1 for a, b in fields if b == 0), len(fields))
    print(f"   q={q:2d} 域表 {rows[q][2]} · 其中 a=0 {rows[q][0]} · b=0 {rows[q][1]}")
gate("K2 a=0 无 ÷（全部 q）", all(r[0] == 0 for r in rows.values()))
gate("K2 b=0 有 ÷ ⟺ q 奇", all((r[1] > 0) == (q != 2) for q, r in rows.items()))

m4 = table2(2, 1, 1)
orb, x = [(1, 0)], (0, 1)
while x != (1, 0):
    orb.append(x)
    x = m4(x, (0, 1))
print("   F4 轨道:", orb)
gate("K3 F4 碰头点 e+y 在第 2 拍", orb == [(1, 0), (0, 1), (1, 1)])

ok = True
for poly in (0b1011, 0b1101):
    pow_ = [1]
    for _ in range(6):
        v = pow_[-1] << 1
        if v & 8:
            v ^= poly
        pow_.append(v)
    assert len(set(pow_)) == 7
    tr = {frozenset((i, j, k)) for i in range(7) for j in range(7) for k in range(7)
          if len({i, j, k}) == 3 and pow_[i] ^ pow_[j] ^ pow_[k] == 0}
    base = next(iter(tr))
    shifts = {frozenset((t + s) % 7 for t in base) for s in range(7)}
    ok = ok and len(tr) == 7 and shifts == tr
    print(f"   F8 模 {bin(poly)}：三元组 {sorted(sorted(t) for t in tr)[:3]} ...")
gate("K3 F8 碰头表 7 条且为一条的 Z/7 平移", ok)

# ---- r=3 ----
print("== r=3 ==")


def tables3(q):
    """基 (e,b,c)，四个碰头格 bb,bc,cb,cc。生成 mul 函数。"""
    vecs = list(itertools.product(range(q), repeat=3))
    for bb, bc, cb, cc in itertools.product(vecs, repeat=4):
        yield (bb, bc, cb, cc)


def make_mul(entries, q):
    bb, bc, cb, cc = entries
    B = [[(1, 0, 0), (0, 1, 0), (0, 0, 1)], [(0, 1, 0), bb, bc], [(0, 0, 1), cb, cc]]

    def m(u, v):
        r = [0, 0, 0]
        for i in range(3):
            if u[i]:
                for j in range(3):
                    if v[j]:
                        c = u[i] * v[j]
                        t = B[i][j]
                        r[0] += c * t[0]
                        r[1] += c * t[1]
                        r[2] += c * t[2]
        return (r[0] % q, r[1] % q, r[2] % q)

    return m


E = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def is_assoc(m):
    return all(m(m(a, b), c) == m(a, m(b, c)) for a in E for b in E for c in E)


def is_comm(m):
    return all(m(a, b) == m(b, a) for a in E for b in E)


def rank3(vs, q):
    M = [list(v) for v in vs]
    r = 0
    for c in range(3):
        p = next((i for i in range(r, 3) if M[i][c] % q), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        iv = pow(M[r][c], -1, q)
        M[r] = [x * iv % q for x in M[r]]
        for i in range(3):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % q for x, y in zip(M[i], M[r])]
        r += 1
    return r


def analyse(q):
    els = list(itertools.product(range(q), repeat=3))
    e = (1, 0, 0)
    zero = (0, 0, 0)
    out = {"assoc": 0, "single": 0, "double_comm": 0, "double_noncomm": 0, "field": 0}
    orders = {"single": {}, "double_comm": {}, "double_noncomm": {}}
    for ent in tables3(q):
        m = make_mul(ent, q)
        if not is_assoc(m):
            continue
        out["assoc"] += 1
        single = any(rank3((e, b, m(b, b)), q) == 3 for b in els)
        comm = is_comm(m)
        key = "single" if single else ("double_comm" if comm else "double_noncomm")
        out[key] += 1
        mx = 1
        for u in els:
            if u == zero:
                continue
            x, k = u, 1
            seen = {u}
            while x != e:
                x = m(x, u)
                k += 1
                if x in seen:
                    k = None
                    break
                seen.add(x)
            if k and k > mx:
                mx = k
        orders[key][mx] = orders[key].get(mx, 0) + 1
        if all(m(a, b) != zero for a in els for b in els if a != zero and b != zero):
            out["field"] += 1
            orders.setdefault("field", {})
            orders["field"][mx] = orders["field"].get(mx, 0) + 1
    return out, orders


out2, ord2 = analyse(2)
print("   q=2:", out2, ord2)
gate("K4 76 = 56 ＋ 8 ＋ 12", (out2["assoc"], out2["single"], out2["double_comm"], out2["double_noncomm"]) == (76, 56, 8, 12))
gate("K4 双钟单位阶<=2", all(k <= 2 for key in ("double_comm", "double_noncomm") for k in ord2[key]))
gate("K4 ÷ 8 张全单钟周期 7", out2["field"] == 8 and ord2["field"] == {7: 8})

out3, ord3 = analyse(3)
print("   q=3:", out3, ord3)
gate("K5 预期 FAIL 成立：q=3 存在双钟且单位阶>=3",
     any(k >= 3 for key in ("double_comm", "double_noncomm") for k in ord3[key]))

# K6 gauge：Stab(e) 在 F2^3 表上的轨道
els = list(itertools.product(range(2), repeat=3))


def add(u, v):
    return tuple((a + b) % 2 for a, b in zip(u, v))


stab = []
for b1, c1 in itertools.product(els, repeat=2):
    if rank3((E[0], b1, c1), 2) == 3:
        stab.append((E[0], b1, c1))
print("   |Stab(e)| =", len(stab))
assert len(stab) == 24


def apply_g(g, v):
    r = (0, 0, 0)
    for i in range(3):
        if v[i]:
            r = add(r, g[i])
    return r


def fulltable(m):
    return tuple(m(a, b) for a in els for b in els)


idx = {}
tabs = []
for ent in tables3(2):
    t = fulltable(make_mul(ent, 2))
    idx[t] = len(tabs)
    tabs.append(t)
ginv = {}
for g in stab:
    img = {v: apply_g(g, v) for v in els}
    ginv[id(g)] = ({v: k for k, v in img.items()}, img)
pos = {v: i for i, v in enumerate(els)}
seen = set()
orbits = []
for t in tabs:
    if t in seen:
        continue
    orb = set()
    for g in stab:
        inv, img = ginv[id(g)]
        orb.add(tuple(img[t[pos[inv[a]] * 8 + pos[inv[b]]]] for a in els for b in els))
    assert orb <= set(idx)
    seen |= orb
    orbits.append(len(orb))
print(f"   F2^3 全部 4096 表的规范轨道数 {len(orbits)}（24 阶群）· 轨道大小分布",
      {s: orbits.count(s) for s in sorted(set(orbits))})
gate("K6 轨道和 = 4096", sum(orbits) == 4096)

# K7 劈半
m = table2(2, 0, 1)
x, y, one = (0, 1), (1, 1), (1, 0)
sw = {(0, 0): (0, 0), one: one, x: y, y: x}
is_aut = all(sw[m(u, v)] == m(sw[u], sw[v]) for u in sw for v in sw)
gate("K7 单位被两个不同幂等元等权劈开", x != y and m(x, x) == x and m(y, y) == y and m(x, y) == (0, 0)
     and ((x[0] + y[0]) % 2, (x[1] + y[1]) % 2) == one and is_aut)

# K8 非结合表的分叉点
self_fork = pair_only = 0
for ent in tables3(2):
    m = make_mul(ent, 2)
    if is_assoc(m):
        continue
    if any(m(u, m(u, u)) != m(m(u, u), u) for u in els):
        self_fork += 1
    else:
        pair_only += 1
print(f"   非结合 {self_fork + pair_only}：单元素自碰分叉 {self_fork} · 单元素全一致、两元素碰头才分叉 {pair_only}")
gate("K8 总数 4020 且存在只在两元素碰头才分叉的表", self_fork + pair_only == 4020 and pair_only > 0)

fails = [n for n, ok in results if not ok]
print(f"总计 PASS {len(results) - len(fails)} / {len(results)} · FAIL {len(fails)}")
for n in fails:
    print("  FAIL:", n)
sys.exit(1 if fails else 0)
