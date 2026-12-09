# k=3 的 Galois 镜像：8Ω=4πk 放到三种常曲率上读；光滑条件；8 个等边三角形粘成 2 顶点(各 12 度)亏格 2 的组合曲面存在吗
import sympy as sp, random, itertools
from collections import Counter
pi = sp.pi
print('== 一 · 谱：cosα=c/(1+c) 在球面(c=cosθ)、平直(c=1)、双曲(c=coshℓ)同式；Ω=3α−π；8Ω=4πk')
for k in range(-2, 5):
    al = (pi + k*pi/2)/3
    ca = sp.cos(al)
    c = sp.nsimplify(ca/(1-ca)) if ca != 1 else sp.oo
    geo = '球面' if (c != sp.oo and c < 1) else ('平直' if c == 1 else '双曲(coshℓ)')
    if ca == 1: geo = '理想三角(退化)'
    if al == pi: geo = '退化(α=π)'
    n = sp.Rational(2)*pi/al if al != 0 else sp.oo   # 光滑：每顶点 n 个角拼 2π
    smooth = n.is_integer if n != sp.oo else False
    conj = sp.nsimplify(c.subs(sp.sqrt(3), -sp.sqrt(3))) if c.has(sp.sqrt(3)) else '—'
    print(f'  k={k:>2} α={al}  cosα={ca}  c={c}  {geo}  光滑每顶点角数 n=2π/α={n} 光滑={smooth}  χ(仅光滑时)=2k={2*k}  √3共轭 c→{conj}')
# 镜像那一行核：c=3+2√3 代入 c/(1+c) 得 √3/2
c = 3+2*sp.sqrt(3); print('  核：(3+2√3)/(4+2√3) =', sp.radsimp(c/(1+c)), '· α=π/6 ⟹ Ω=−π/2 ⟹ k=−1')
print('== 二 · k=3 若要成分歧覆叠：顶点锥角 n·5π/6 = 2πe ⟹ n=12e/5 ⟹ e∈5ℤ；覆叠度 3 而 e≤3 ⟹ 无解')
print('   不要求覆叠、只要锥曲面：Σn=24，n=12 ⟹ V=2，χ=2−12+8=−2，亏格 2；锥角 10π；Gauss–Bonnet 面积 =2πχ+Σ(θ_i−2π)=', 2*pi*(-2)+2*(10*pi-2*pi), '= 8Ω=', 8*(3*sp.Rational(5,6)*pi-pi))
print('== 三 · 组合存在性：8 个定向三角形、24 个半边，配成 12 条边；要求连通 ＋ 恰 2 个顶点各 12 度')
darts = [(t, i) for t in range(8) for i in range(3)]
idx = {d: j for j, d in enumerate(darts)}
phi = [idx[(t, (i+1) % 3)] for (t, i) in darts]
def analyze(alpha):
    sigma = [phi[alpha[j]] for j in range(24)]
    seen, cyc = set(), []
    for j in range(24):
        if j in seen: continue
        c, x = [], j
        while x not in seen: seen.add(x); c.append(x); x = sigma[x]
        cyc.append(c)
    # 连通
    comp, stack = {0}, [0]
    while stack:
        x = stack.pop()
        for y in (alpha[x], phi[x]):
            if y not in comp: comp.add(y); stack.append(y)
    return sorted(len(c) for c in cyc), len(comp) == 24, sigma
def canon(alpha):
    # 有根标号的典范形（定向保持同构；从每个根 BFS 取最小串）
    best = None
    for r in range(24):
        lab, order, q = {r: 0}, [r], 0
        while q < len(order):
            x = order[q]; q += 1
            for y in (phi[x], alpha[x]):
                if y not in lab: lab[y] = len(order); order.append(y)
        s = tuple(lab[alpha[x]] for x in order) + tuple(lab[phi[x]] for x in order)
        best = s if best is None or s < best else best
    return best
random.seed(0)
found, hits, N = {}, 0, 400000
for _ in range(N):
    p = list(range(24)); random.shuffle(p)
    alpha = [0]*24
    for a, b in zip(p[::2], p[1::2]): alpha[a], alpha[b] = b, a
    deg, conn, _ = analyze(alpha)
    if conn and deg == [12, 12]:
        hits += 1
        k = canon(alpha)
        if k not in found: found[k] = alpha
print(f'   随机 {N} 次配对：命中 {hits}，定向同构类 {len(found)} 个（抽样下界，非穷举）')
def autos(alpha):
    # 定向保持自同构数 ＝ 与根 0 同构的根数（用典范串比对）
    n = 0
    for r in range(24):
        lab, order, q = {r: 0}, [r], 0
        while q < len(order):
            x = order[q]; q += 1
            for y in (phi[x], alpha[x]):
                if y not in lab: lab[y] = len(order); order.append(y)
        s = tuple(lab[alpha[x]] for x in order) + tuple(lab[phi[x]] for x in order)
        if r == 0: s0 = s
        n += (s == s0) if r else 1
    return n
def autos2(alpha):
    sigs = []
    for r in range(24):
        lab, order, q = {r: 0}, [r], 0
        while q < len(order):
            x = order[q]; q += 1
            for y in (phi[x], alpha[x]):
                if y not in lab: lab[y] = len(order); order.append(y)
        sigs.append(tuple(lab[alpha[x]] for x in order) + tuple(lab[phi[x]] for x in order))
    return sum(1 for s in sigs if s == sigs[0])
dist = Counter(autos2(a) for a in found.values())
print('   各类的定向自同构群阶分布：', dict(sorted(dist.items())))
best = max(found.values(), key=autos2)
deg, conn, sigma = analyze(best)
print('   最对称一类：|Aut⁺| =', autos2(best), '· 顶点度', deg)
# 两个顶点是否被某自同构互换：看 Aut 是否在两个顶点上传递
