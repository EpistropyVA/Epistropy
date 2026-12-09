"""界面 = 动作 + 动作的像？三层分辨率在一族小 2-复形上的读数。

族：一个 0-胞 · 两条 1-胞 a,b · 一个 2-胞沿循环约化词 w（|w| <= L）贴附。空词 = 平凡贴附（S1 v S1 v S2）。
等价：循环旋转 · 取逆 · 生成元重标号（a<->b，a->a^-1，b->b^-1，阶 8）—— 皆给同胚复形。

三层：
  动作    = w 本身（同伦层，pi_1 = <a,b | w>）；可算的代理 = |Hom(pi_1, S3)|、|Hom(pi_1, S4)|
  集合像  = im(phi) ∩ 1-骨架 = w 里出现的生成元集合（模重标号只剩大小 0/1/2）
  链像    = cellular d2 = 指数和向量 (e_a, e_b)（模重标号 = 排序后的绝对值）

预注册：
  P1  环面 abAB 与 Klein abaB：集合像同、链像异                      —— 否则 FAIL
  P2  环面 abAB 与空词：链像同、集合像异                              —— 否则 FAIL
  P3  两像都同而 Hom 计数异的类对 >= 1                                 —— 0 ⟹ 「动作多于两像」本尺度无据（FAIL 格）
  C1  证伪臂：交换目标 Z/6、(Z/2)^2 的 Hom 计数在同一链像内恒同       —— 否则管道错
  C2  集合像与链像互不决定：两方向各有 >= 1 例                        —— 否则「两个像」塌成一个
"""
from itertools import product, permutations
from collections import defaultdict

L = 8
LET = 'aAbB'
INV = {'a': 'A', 'A': 'a', 'b': 'B', 'B': 'b'}


def reduced_cyclic(w):
    if any(w[i] == INV[w[i + 1]] for i in range(len(w) - 1)):
        return False
    return not (len(w) >= 2 and w[0] == INV[w[-1]])


RELABELS = []
for swap in (False, True):
    for fa in (False, True):
        for fb in (False, True):
            m = {}
            for x, X in (('a', 'A'), ('b', 'B')):
                y = ('b' if x == 'a' else 'a') if swap else x
                flip = fa if x == 'a' else fb
                Y = INV[y]
                m[x], m[X] = (Y, y) if flip else (y, Y)
            RELABELS.append(m)


def canon(w):
    if not w:
        return ''
    cands = []
    for v in (w, ''.join(INV[c] for c in reversed(w))):
        for m in RELABELS:
            u = ''.join(m[c] for c in v)
            for i in range(len(u)):
                cands.append(u[i:] + u[:i])
    return min(cands)


classes = {''}
for n in range(1, L + 1):
    for t in product(LET, repeat=n):
        w = ''.join(t)
        if reduced_cyclic(w):
            classes.add(canon(w))
classes = sorted(classes, key=lambda s: (len(s), s))


def set_image(w):
    return len({c.lower() for c in w})


def chain_image(w):
    ea = w.count('a') - w.count('A')
    eb = w.count('b') - w.count('B')
    return tuple(sorted((abs(ea), abs(eb))))


# --- 置换群与交换群上的 Hom 计数 ---
def perm_group(n):
    return [tuple(p) for p in permutations(range(n))]


def pmul(p, q):  # p∘q
    return tuple(p[q[i]] for i in range(len(q)))


def pinv(p):
    r = [0] * len(p)
    for i, x in enumerate(p):
        r[x] = i
    return tuple(r)


def hom_count_perm(w, G):
    e = tuple(range(len(G[0])))
    cnt = 0
    for x in G:
        for y in G:
            env = {'a': x, 'A': pinv(x), 'b': y, 'B': pinv(y)}
            g = e
            for c in w:
                g = pmul(g, env[c])
            cnt += g == e
    return cnt


def hom_count_abelian(w, mods):
    # 目标 = ⊕ Z/m；同态由 a,b 的像定，满足 e_a*x + e_b*y = 0
    ea = w.count('a') - w.count('A')
    eb = w.count('b') - w.count('B')
    elems = list(product(*[range(m) for m in mods]))
    cnt = 0
    for x in elems:
        for y in elems:
            cnt += all((ea * xi + eb * yi) % m == 0 for xi, yi, m in zip(x, y, mods))
    return cnt


S3, S4 = perm_group(3), perm_group(4)
rows = []
for w in classes:
    rows.append(dict(w=w or '∅', s=set_image(w), d=chain_image(w),
                     h3=hom_count_perm(w, S3), h4=hom_count_perm(w, S4),
                     z6=hom_count_abelian(w, (6,)), v4=hom_count_abelian(w, (2, 2))))

res = []


def check(name, ok, detail=''):
    res.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


by = {r['w']: r for r in rows}
T, K, E = by[canon('abAB')], by[canon('abaB')], by['∅']
check('P1 环面/Klein 集合像同·链像异', T['s'] == K['s'] and T['d'] != K['d'], f"s={T['s']},{K['s']} d={T['d']},{K['d']}")
check('P2 环面/空词 链像同·集合像异', T['d'] == E['d'] and T['s'] != E['s'], f"d={T['d']},{E['d']} s={T['s']},{E['s']}")

fib = defaultdict(list)
for r in rows:
    fib[(r['s'], r['d'])].append(r)
split = [(k, v) for k, v in fib.items() if len({(r['h3'], r['h4']) for r in v}) > 1]
check('P3 两像同而动作可分的纤维 >=1', len(split) >= 1, f"纤维 {len(split)}/{len(fib)}")

bad = 0
byd = defaultdict(list)
for r in rows:
    byd[r['d']].append(r)
for d, v in byd.items():
    bad += len({(r['z6'], r['v4']) for r in v}) > 1
check('C1 证伪臂 交换目标在同一链像内恒同', bad == 0, f"违例链像 {bad}")

s_to_d = defaultdict(set)
d_to_s = defaultdict(set)
for r in rows:
    s_to_d[r['s']].add(r['d'])
    d_to_s[r['d']].add(r['s'])
check('C2 两像互不决定', any(len(v) > 1 for v in s_to_d.values()) and any(len(v) > 1 for v in d_to_s.values()))

print(f"\nL={L} · 类数 {len(rows)} · (集合像,链像) 纤维 {len(fib)} · 动作可分纤维 {len(split)}")
print('\n集合像 -> 链像个数:', {k: len(v) for k, v in sorted(s_to_d.items())})
print('链像个数（按集合像大小分）: 同一链像下集合像>1 的链像数 =', sum(len(v) > 1 for v in d_to_s.values()), '/', len(d_to_s))
print('\n两像同而动作可分的纤维（列每个纤维的 (S3,S4) 计数种类与示例词）:')
for (s, d), v in sorted(split, key=lambda kv: (kv[0][0], kv[0][1])):
    kinds = defaultdict(list)
    for r in v:
        kinds[(r['h3'], r['h4'])].append(r['w'])
    print(f"  s={s} d={d} 类{len(v)} ->", '; '.join(f"{k}:{ws[0]}(+{len(ws)-1})" for k, ws in sorted(kinds.items())))

# 两像同、Hom 也同的残余：动作是否仍可能不同（代理分辨率不足的上界）
resid = sum(len(v) - len({(r['h3'], r['h4']) for r in v}) for v in fib.values())
print(f"\n代理看不穿的类（同纤维同 Hom 计数，减去种类数）: {resid}  ⚠ 只是上界，等价判定未做（Whitehead/Nielsen 未实现）")
print(f"\n{sum(res)}/{len(res)} PASS")
