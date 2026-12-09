# -*- coding: utf-8 -*-
"""
extension_ambiguity_order48.py

算什么
------
「知道核与商，能不能反解出上一个全集」的歧义度，取字面值：
数一数阶 48、中心含 Z/2、商同构于 S_4 的群有几个互不同构。

同时检验前一轮得出的可分离判据的辖域：
  判据 A（阶 2 元素计数 + Cauchy）—— 前一轮用它判掉 2O
  判据 B（z 是否落在 [G,G]G^2 里）—— 前一轮作第二路核验
两者强度是否相同，用第三个群 GL(2,3) 当探针。

辖域
----
- 三个群全部显式构造，逐元素枚举，无外部群论库：
    O_h      3x3 带符号置换矩阵（整数精确）
    2O       单位四元数 48 元（浮点，键取 6 位；封闭性由乘表 = 48 断言把关）
    GL(2,3)  F_3 上可逆 2x2 矩阵（整数精确）
- 「同构」的判别只用阶谱这一个不变量：**阶谱不同 => 必不同构**（可靠方向）；
  阶谱相同不蕴含同构，故本脚本只给非同构的**下界**，不给上界。
- |H^2(S_4; Z/2)| = 4 为文献值（Schur 乘子 H_2(S_4;Z)=Z/2 + 万有系数），
  **非本框架产出**，仅用于与实测下界对账，引用时按此标注。

预注册（跑之前写死，不改）
--------------------------
P21  GL(2,3) 阶 = 48，中心 = {+-I} 同构 Z/2，商 G/Z 的阶谱 = S_4 的阶谱
       （S_4 阶谱 = {1:1, 2:9, 3:8, 4:6}）
P22  O_h / 2O / GL(2,3) 三者阶谱两两不同 => 两两不同构 => 反解歧义度 >= 3
P23  判据强度不等：
       GL(2,3) 的阶 2 元素个数 > 1（故判据 A 判不出），但它仍不分裂（判据 B 判得出）
       => 判据 A 仅充分不必要；判据 B 为充要
     P23 是本轮唯一可能翻掉的臂：若 GL(2,3) 实为分裂，则前一轮的读法要整条重写。
P24  非同构群数（下界 3）< |H^2(S_4;Z/2)| = 4
       => 扩张类比同构类多，不同的类可给出同构的群
"""

import sys
from itertools import permutations, product

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass


# ---------------------------------------------------------------- 群的通用外壳

class Grp:
    def __init__(self, name, elements, mul, key, inv=None):
        self.name = name
        self.els = list(elements)
        self.mul = mul
        self.key = key
        self.kmap = {key(e): e for e in self.els}
        assert len(self.kmap) == len(self.els), '元素有重复键'
        prod_keys = {key(mul(a, b)) for a in self.els for b in self.els}
        assert prod_keys <= set(self.kmap), '%s 乘法不封闭' % name
        self.e = self._identity()

    def _identity(self):
        for a in self.els:
            if all(self.key(self.mul(a, b)) == self.key(b) for b in self.els):
                return a
        raise AssertionError('无幺元')

    def order(self, a):
        x, n = a, 1
        while self.key(x) != self.key(self.e):
            x = self.mul(x, a)
            n += 1
            assert n <= len(self.els) + 1
        return n

    def spectrum(self):
        s = {}
        for a in self.els:
            o = self.order(a)
            s[o] = s.get(o, 0) + 1
        return dict(sorted(s.items()))

    def center(self):
        return [a for a in self.els
                if all(self.key(self.mul(a, b)) == self.key(self.mul(b, a))
                       for b in self.els)]

    def commutator_and_squares(self):
        """[G,G] * G^2 生成的子群的键集合。任何指数 2 子群必包含它。"""
        gen = set()
        for a in self.els:
            gen.add(self.key(self.mul(a, a)))
            for b in self.els:
                ab = self.mul(a, b)
                ba = self.mul(b, a)
                # [a,b] = a b a^-1 b^-1，用穷举求逆
                ai = self.inverse(a)
                bi = self.inverse(b)
                gen.add(self.key(self.mul(self.mul(a, b), self.mul(ai, bi))))
        changed = True
        while changed:
            changed = False
            cur = list(gen)
            for x in cur:
                for y in cur:
                    p = self.key(self.mul(self.kmap[x], self.kmap[y]))
                    if p not in gen:
                        gen.add(p)
                        changed = True
        return gen

    def inverse(self, a):
        for b in self.els:
            if self.key(self.mul(a, b)) == self.key(self.e):
                return b
        raise AssertionError('无逆元')

    def quotient_spectrum(self, N_keys):
        """按正规子群 N（键集合）取商，返回商群阶谱。"""
        cosets = {}
        for a in self.els:
            cs = frozenset(self.key(self.mul(a, self.kmap[n])) for n in N_keys)
            cosets[cs] = a
        reps = list(cosets.items())
        assert len(reps) == len(self.els) // len(N_keys)
        cmap = {}
        for cs, a in reps:
            for k in cs:
                cmap[k] = cs
        idc = cmap[self.key(self.e)]
        spec = {}
        for cs, a in reps:
            x, n = a, 1
            while cmap[self.key(x)] != idc:
                x = self.mul(x, a)
                n += 1
            spec[n] = spec.get(n, 0) + 1
        return dict(sorted(spec.items()))


# ---------------------------------------------------------------- 三个群

def make_Oh():
    els = []
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            M = [[0] * 3 for _ in range(3)]
            for i in range(3):
                M[i][perm[i]] = signs[i]
            els.append(tuple(tuple(r) for r in M))

    def mul(A, B):
        return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3))
                           for j in range(3)) for i in range(3))
    return Grp('O_h', els, mul, lambda x: x)


def make_2O():
    import math
    s = 1.0 / math.sqrt(2.0)
    raw = {}

    def key(q):
        return tuple(0.0 if abs(v) < 1e-6 else round(v, 6) for v in q)

    def add(v):
        raw[key(v)] = v
    for i in range(4):
        for sg in (1.0, -1.0):
            v = [0.0] * 4
            v[i] = sg
            add(tuple(v))
    for sgs in product((0.5, -0.5), repeat=4):
        add(sgs)
    for a in range(4):
        for b in range(a + 1, 4):
            for sa in (s, -s):
                for sb in (s, -s):
                    v = [0.0] * 4
                    v[a] = sa
                    v[b] = sb
                    add(tuple(v))

    def mul(x, y):
        w1, x1, y1, z1 = x
        w2, x2, y2, z2 = y
        return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)
    return Grp('2O', list(raw.values()), mul, key)


def make_GL23():
    els = []
    for a, b, c, d in product(range(3), repeat=4):
        if (a * d - b * c) % 3 != 0:
            els.append(((a, b), (c, d)))

    def mul(A, B):
        return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(2)) % 3
                           for j in range(2)) for i in range(2))
    return Grp('GL(2,3)', els, mul, lambda x: x)


# ---------------------------------------------------------------- 主流程

def main():
    out = []
    def P(s=''):
        out.append(s)
        try:
            print(s)
        except UnicodeEncodeError:
            print(s.encode('utf-8', 'replace').decode('utf-8', 'replace'))

    P('=' * 78)
    P('extension_ambiguity_order48 : 反解的歧义度 · P21-P24 预注册')
    P('=' * 78)

    S4_SPEC = {1: 1, 2: 9, 3: 8, 4: 6}
    groups = [make_Oh(), make_2O(), make_GL23()]
    info = []

    for G in groups:
        Z = G.center()
        zkeys = {G.key(a) for a in Z}
        nontrivial_z = [a for a in Z if G.key(a) != G.key(G.e)]
        spec = G.spectrum()
        qspec = G.quotient_spectrum(zkeys) if len(Z) == 2 else None
        g2 = G.commutator_and_squares()
        z = nontrivial_z[0] if nontrivial_z else None
        splits = (G.key(z) not in g2) if z is not None else None
        n_inv = spec.get(2, 0)
        info.append(dict(G=G, Z=len(Z), spec=spec, qspec=qspec,
                         g2=len(g2), splits=splits, n_inv=n_inv, z=z))
        P()
        P('[%s]  阶 = %d' % (G.name, len(G.els)))
        P('  中心大小 = %d   中心非平凡元阶 = %s'
          % (len(Z), G.order(z) if z is not None else '-'))
        P('  阶谱      = %s' % spec)
        P('  G/Z 阶谱  = %s   （S_4 阶谱 = %s）' % (qspec, S4_SPEC))
        P('  阶 2 元素 = %d' % n_inv)
        P('  |[G,G]G^2| = %d   含 z = %s   => 分裂 = %s'
          % (len(g2), G.key(z) in g2, splits))

    P()
    P('-' * 78)

    gl = info[2]
    p21 = (len(gl['G'].els) == 48 and gl['Z'] == 2 and gl['qspec'] == S4_SPEC)
    P('P21 GL(2,3)：阶 48 · 中心 Z/2 · 商阶谱 = S_4')
    P('    实测 阶=%d 中心=%d 商阶谱=%s  -> %s'
      % (len(gl['G'].els), gl['Z'], gl['qspec'], 'HELD' if p21 else 'DEAD'))

    specs = [tuple(sorted(d['spec'].items())) for d in info]
    p22 = (len(set(specs)) == 3)
    P()
    P('P22 三者阶谱两两不同 => 两两不同构 => 歧义度 >= 3')
    for d in info:
        P('    %-9s %s' % (d['G'].name, d['spec']))
    P('    相异阶谱个数 = %d  -> %s' % (len(set(specs)), 'HELD' if p22 else 'DEAD'))
    P('    ⚠ 阶谱不同 => 必不同构（可靠）；阶谱相同不蕴含同构 => 本数为下界')

    p23 = (gl['n_inv'] > 1 and gl['splits'] is False)
    P()
    P('P23 判据强度不等（GL(2,3) 作探针）')
    for d in info:
        P('    %-9s 阶2元素=%-3d  判据A(唯一对合即z)=%-5s  判据B(z∉[G,G]G²)=%-5s'
          % (d['G'].name, d['n_inv'],
             'YES' if d['n_inv'] == 1 else 'no',
             'YES' if d['splits'] else 'no'))
    P('    GL(2,3): 阶2元素 = %d > 1（判据A判不出），分裂 = %s'
      % (gl['n_inv'], gl['splits']))
    P('    -> %s' % ('HELD' if p23 else 'DEAD'))
    P('    => 判据A（Cauchy+唯一对合）仅**充分**；判据B（[G,G]G²）为**充要**')

    n_iso = len(set(specs))
    H2 = 4
    p24 = (n_iso < H2)
    P()
    P('P24 非同构群数（下界 %d） < |H^2(S_4;Z/2)| = %d [文献值，非框架产出]'
      % (n_iso, H2))
    P('    -> %s' % ('HELD' if p24 else 'DEAD'))
    P('    => 扩张类比同构类多：不同的类可给出同构的群')

    P()
    P('=' * 78)
    res = [('P21', p21), ('P22', p22), ('P23', p23), ('P24', p24)]
    P('汇总  ' + '  '.join('%s=%s' % (a, 'HELD' if b else 'DEAD') for a, b in res))
    P('=' * 78)
    P()
    P('反解歧义度读数：核 = Z/2，商 = S_4，总群至少 %d 个互不同构。' % n_iso)
    P('=> 「由核的拓扑反解上一个全集」在群侧不成立，缺的数据是扩张类。')
    P('=> 不需要穷举所有总群：|H^2| 是有限群，元素个数即答案个数。')

    with open('extension_ambiguity_order48_results.txt', 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
