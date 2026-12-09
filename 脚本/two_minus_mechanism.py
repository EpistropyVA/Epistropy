# -*- coding: utf-8 -*-
"""
two_minus_mechanism.py

算什么
------
S0串联:1074 把 2^n - 2 读作「每元素独立选边**减去两个常数**」，是定义性表述。
本脚本测另一读法：那两个不是被排除的，是被 delta 杀掉的——它们住在 ker delta 里。
若成立，「减 2」有机制（连通性），且该机制预言不连通时读数变为 2^n - 2^c。

同时分离两条主张：
  (a) 常值被排除  —— 有没有机制？
  (b) 分支选择有倾向 —— 同一个机制给不给得出？
(a) 与 (b) 是两笔账，本脚本要求各自出读数，不合并。

辖域
----
- 对象为图（1 维单纯复形），C^0 = F_2 上顶点函数，C^1 = 边函数，
  (delta f)(uv) = f(u) + f(v)  (F_2)。
- 「切割」定义为 delta f 的支撑集（真正被切断的边集）。
- 全部为 F_2 上的精确枚举，n <= 8 时 2^n <= 256，穷举无近似。
- 不做：把结论搬到 Fano 的线结构（超图）上；本脚本只用图。
  Fano 侧用其共线图 K_7，仅为对上 §1074 表中 n=7 那格的 126，不作 Fano 结构主张。

预注册（跑之前写死，不改）
--------------------------
P16  连通图上 |ker delta| = 2，且恒等于 |H^0| = |F_2|
P17  c 个连通分支的图上 |ker delta| = 2^c，
       故非平凡赋值数 = 2^n - 2^c ——「减 2」是 c=1 的特例，不是常数 2
P18  每个可实现的切割被恰 2^c 个不同的 0-上链实现（im delta 的纤维大小恒定）
P19  K_7（Fano 共线图，n=7）的非平凡赋值数 = 126，对上 §1074 表 n=7 那格
P20  倾向检验：delta 机制下，2^n 个赋值全部等权实现，
       每个切割的重数恒为 2^c（方差 0）
       => 该机制解释「减 2」，但**不产生任何倾向**
     P20 是本轮的负结果臂：预期它 HELD，而 HELD 意味着
     「分支选择有倾向」这条主张 **不能** 由 delta 单独支撑，须另加机制。
"""

import sys
from itertools import product

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass


def components(n, edges):
    """连通分支个数（并查集）。"""
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for u, v in edges:
        a, b = find(u), find(v)
        if a != b:
            par[a] = b
    return len({find(i) for i in range(n)})


def analyse(name, n, edges):
    """穷举 C^0 = F_2^n，算 ker delta、切割重数分布。"""
    c = components(n, edges)
    ker = []
    cut_mult = {}
    for f in product((0, 1), repeat=n):
        cut = tuple(1 if f[u] != f[v] else 0 for u, v in edges)
        if not any(cut):
            ker.append(f)
        cut_mult[cut] = cut_mult.get(cut, 0) + 1
    mults = sorted(set(cut_mult.values()))
    return {
        'name': name, 'n': n, 'm': len(edges), 'c': c,
        'ker': ker, 'ker_size': len(ker),
        'n_cuts': len(cut_mult),
        'nontrivial': 2 ** n - len(ker),
        'mult_set': mults,
        'im_size': len(cut_mult),
    }


# ---------------------------------------------------------------- 对象

def cube_graph():
    """Q3：顶点为 {0,1}^3，相邻 = 恰一位不同。"""
    verts = list(product((0, 1), repeat=3))
    idx = {v: i for i, v in enumerate(verts)}
    edges = []
    for v in verts:
        for b in range(3):
            w = list(v)
            w[b] ^= 1
            w = tuple(w)
            if idx[v] < idx[w]:
                edges.append((idx[v], idx[w]))
    return 8, edges


def complete_graph(k):
    return k, [(i, j) for i in range(k) for j in range(i + 1, k)]


def disjoint_triangles(t):
    edges = []
    for s in range(t):
        b = 3 * s
        edges += [(b, b + 1), (b + 1, b + 2), (b, b + 2)]
    return 3 * t, edges


def path_plus_isolated(npath, niso):
    edges = [(i, i + 1) for i in range(npath - 1)]
    return npath + niso, edges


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
    P('two_minus_mechanism : 2^n - 2 的「减 2」有没有机制 · P16-P20 预注册')
    P('=' * 78)

    objs = [
        ('Q3 立方体图 (连通)', ) + cube_graph(),
        ('K_7 = Fano 共线图 (连通)', ) + complete_graph(7),
        ('两个不交三角形 (c=2)', ) + disjoint_triangles(2),
        ('三角形 x 1 + 孤立点 x 3 (c=4)', ) + (6, [(0, 1), (1, 2), (0, 2)]),
        ('路径 P5 + 孤立点 x 2 (c=3)', ) + path_plus_isolated(5, 2),
    ]

    rows = []
    for name, n, edges in objs:
        r = analyse(name, n, edges)
        rows.append(r)
        P()
        P('[%s]' % name)
        P('  n=%d 顶点  m=%d 边  连通分支 c=%d' % (r['n'], r['m'], r['c']))
        P('  |ker delta| = %d      2^c = %d' % (r['ker_size'], 2 ** r['c']))
        P('  非平凡赋值数 = 2^n - |ker| = %d - %d = %d'
          % (2 ** r['n'], r['ker_size'], r['nontrivial']))
        P('  可实现切割数 |im delta| = %d' % r['im_size'])
        P('  每个切割的实现重数集合 = %s' % r['mult_set'])

    P()
    P('-' * 78)

    conn = [r for r in rows if r['c'] == 1]
    p16 = all(r['ker_size'] == 2 for r in conn)
    P('P16 连通图上 |ker delta| = 2  -> %s' % ('HELD' if p16 else 'DEAD'))
    P('    实测 %s' % {r['name']: r['ker_size'] for r in conn})
    P('    ker 的两个元素恒为全 0 与全 1（即两个常值映射）: %s'
      % all(set(r['ker']) == {tuple([0] * r['n']), tuple([1] * r['n'])}
            for r in conn))

    p17 = all(r['ker_size'] == 2 ** r['c'] for r in rows)
    P()
    P('P17 |ker delta| = 2^c，非平凡赋值数 = 2^n - 2^c  -> %s'
      % ('HELD' if p17 else 'DEAD'))
    for r in rows:
        P('    c=%d  |ker|=%-3d  2^c=%-3d  2^n-2^c=%-4d  实测非平凡=%-4d  %s'
          % (r['c'], r['ker_size'], 2 ** r['c'],
             2 ** r['n'] - 2 ** r['c'], r['nontrivial'],
             'ok' if r['nontrivial'] == 2 ** r['n'] - 2 ** r['c'] else 'MISMATCH'))
    P('    => 「减 2」不是常数 2，是 |H^0| = 2^c。c=1 才给 2')

    p18 = all(r['mult_set'] == [2 ** r['c']] for r in rows)
    P()
    P('P18 每个切割被恰 2^c 个 0-上链实现（纤维大小恒定）  -> %s'
      % ('HELD' if p18 else 'DEAD'))
    for r in rows:
        P('    %-32s 重数集合 = %s   2^c = %d'
          % (r['name'], r['mult_set'], 2 ** r['c']))

    k7 = [r for r in rows if r['n'] == 7 and r['c'] == 1][0]
    p19 = (k7['nontrivial'] == 126)
    P()
    P('P19 K_7 非平凡赋值数 = 126（对上 S0串联:1076 表 n=7 那格）')
    P('    实测 = %d   -> %s' % (k7['nontrivial'], 'HELD' if p19 else 'DEAD'))

    p20 = all(len(r['mult_set']) == 1 for r in rows)
    P()
    P('P20 [负结果臂] delta 机制下重数方差为 0 => 不产生任何倾向')
    P('    每个对象的重数集合是否单元素: %s'
      % {r['c']: (len(r['mult_set']) == 1) for r in rows})
    P('    -> %s' % ('HELD' if p20 else 'DEAD'))

    P()
    P('=' * 78)
    res = [('P16', p16), ('P17', p17), ('P18', p18), ('P19', p19), ('P20', p20)]
    P('汇总  ' + '  '.join('%s=%s' % (a, 'HELD' if b else 'DEAD') for a, b in res))
    P('=' * 78)
    P()
    P('两笔账分别的读数：')
    P('  (a) 常值被排除：**有机制**。那两个不是被人为剔除的，是 ker delta 的全部元素，')
    P('      而 |ker delta| = |H^0| = 2^c。连通性给出「2」这个数。')
    P('  (b) 分支选择有倾向：**该机制不给**。2^n 个赋值等权，每个切割重数恒等，方差 0。')
    P('      要「倾向」必须另加一个加权来源，delta 自身是中立的。')

    with open('two_minus_mechanism_results.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
