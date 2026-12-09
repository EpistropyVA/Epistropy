# 续：抽样加大看饱和；每类：|Aut⁺|、是否自镜像(reflexible)、Aut⁺ 是否互换两顶点、Aut⁺ 群型
import random, sys

darts = [(t, i) for t in range(8) for i in range(3)]
idx = {d: j for j, d in enumerate(darts)}
PHI = [idx[(t, (i+1) % 3)] for (t, i) in darts]
PHI_INV = [idx[(t, (i-1) % 3)] for (t, i) in darts]
def sig(alpha, phi, r):
    lab, order, q = {r: 0}, [r], 0
    while q < len(order):
        x = order[q]; q += 1
        for y in (phi[x], alpha[x]):
            if y not in lab: lab[y] = len(order); order.append(y)
    return tuple(lab[alpha[x]] for x in order) + tuple(lab[phi[x]] for x in order), order
def canon(alpha, phi=PHI): return min(sig(alpha, phi, r)[0] for r in range(24))
def vertices(alpha):
    sigma = [PHI[alpha[j]] for j in range(24)]
    seen, cyc = set(), []
    for j in range(24):
        if j in seen: continue
        c, x = [], j
        while x not in seen: seen.add(x); c.append(x); x = sigma[x]
        cyc.append(c)
    return cyc
def connected(alpha):
    comp, st = {0}, [0]
    while st:
        x = st.pop()
        for y in (alpha[x], PHI[x]):
            if y not in comp: comp.add(y); st.append(y)
    return len(comp) == 24
random.seed(1)
found = {}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000000
checkpoints = {N//4, N//2, 3*N//4, N}
for it in range(1, N+1):
    p = list(range(24)); random.shuffle(p)
    alpha = [0]*24
    for a, b in zip(p[::2], p[1::2]): alpha[a], alpha[b] = b, a
    cyc = vertices(alpha)
    if len(cyc) == 2 and len(cyc[0]) == 12 and connected(alpha):
        k = canon(alpha)
        if k not in found: found[k] = alpha
    if it in checkpoints: print(f'  抽样 {it}: 类数 {len(found)}')
def autos(alpha):
    s0, o0 = sig(alpha, PHI, 0)
    maps = []
    for r in range(24):
        s, o = sig(alpha, PHI, r)
        if s == s0: maps.append({o0[i]: o[i] for i in range(24)})
    return maps
def order_of(m):
    k, x = 1, dict(m)
    while any(x[d] != d for d in x):
        x = {d: m[x[d]] for d in x}; k += 1
    return k
rows = []
for key, alpha in found.items():
    A = autos(alpha)
    mirror_key = canon(alpha, PHI_INV)
    refl = (mirror_key == key) or False
    # 镜像图是否与本类同构：镜像图 = (alpha, φ⁻¹)；把它当作 (alpha', φ) 比较需重标号，直接比较典范串（两者都用 BFS 生成，phi 换成 phi⁻¹）
    cyc = vertices(alpha); v_of = {d: (0 if d in cyc[0] else 1) for d in range(24)}
    swaps = any(v_of[m[cyc[0][0]]] == 1 for m in A)
    orders = sorted(order_of(m) for m in A)
    rows.append((len(A), refl, swaps, orders))
rows.sort(reverse=True)
for r in rows[:8]: print(f'  |Aut⁺|={r[0]} 自镜像={r[1]} 互换两顶点={r[2]} 元素阶={r[3]}')
from collections import Counter
print('  总类数', len(rows), '· 自镜像类数', sum(r[1] for r in rows), '· |Aut⁺| 分布', dict(Counter(r[0] for r in rows)))

print('== D₄ 那一类细看')
best = max(found.values(), key=lambda a: len(autos(a)))
A = autos(best); cyc = vertices(best); v_of = {d: (0 if d in cyc[0] else 1) for d in range(24)}
edges = {frozenset((d, best[d])) for d in range(24)}
faces = [frozenset(idx[(t, i)] for i in range(3)) for t in range(8)]
def comp(m1, m2): return {d: m1[m2[d]] for d in m2}
ident = {d: d for d in range(24)}
center = [m for m in A if all(comp(m, n) == comp(n, m) for n in A)]
for m in A:
    o = order_of(m)
    sw = v_of[m[cyc[0][0]]] == 1
    fixV = sum(1 for c in cyc if m[c[0]] in c) if not sw else 0
    fixE = sum(1 for e in edges if frozenset(m[d] for d in e) == e)
    fixF = sum(1 for f in faces if frozenset(m[d] for d in f) == f)
    sq = comp(m, m); sq_central_nontriv = (sq != ident) and any(sq == c for c in center)
    print(f'  阶{o} 互换顶点={sw} 不动:顶点{fixV} 边中点{fixE} 面心{fixF}  居中心={m in center}  平方=中心非平凡元={sq_central_nontriv}')
