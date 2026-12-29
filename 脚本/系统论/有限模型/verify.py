"""复核三族四元集的标记计数。输入已知，逐项复验，非盲测。

检验失败条件：标记全枚举或整数转移矩阵有任一格与报告不合，
或给 C 的中间七格加入六阶差分后，所称的核算条件能检出它。
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb
from pathlib import Path
import sys

_scripts = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_scripts))
from experiment import Experiment

reported = {
    'A': (5, 10, 4, '00011', {4:20, 6:10, 10:2}),
    'B': (12, 24, 4, '011001101001',
          {4:6, 6:72, 8:276, 10:1068, 12:1346, 14:912, 16:330, 18:60, 20:24, 24:2}),
    'C': (16, 32, 0, '0110100110010110',
          {0:2, 4:32, 6:64, 8:424, 10:1728, 12:6688, 14:13568, 16:20524,
           18:13568, 20:6688, 22:1728, 24:424, 26:64, 28:32, 32:2})
}


def facets(name):
    for s in combinations(range(dict(A=5, B=7, C=8)[name]), 4):
        if name == 'B' and not (s[1] < 3 <= s[2] and (s[3]-s[2]) % 2):
            continue
        if name == 'C' and len({v//2 for v in s}) != 4:
            continue
        yield s


def adjacency(sets):
    index = defaultdict(list)
    for i, s in enumerate(sets):
        for f in combinations(s, 3):
            index[f].append(i)
    assert all(len(pair) == 2 for pair in index.values())
    return sorted(tuple(pair) for pair in index.values())


def score(bits, pairs):
    return sum(bits[i] == bits[j] for i,j in pairs)


def transfer(name):
    # A 按 1 的个数分组。B、C 分别把三角形、四边形切成四层，首尾相接。
    if name == 'A':
        hist = Counter()
        for j in range(6):
            hist[comb(j,2) + comb(5-j,2)] += comb(5,j)
        return hist
    width = 3 if name == 'B' else 4
    # 取大于全部标记数的进制。迹多项式的每个系数都是一个数位，不进位。
    base = (1 << (4*width)) + 1
    states = list(product((0,1), repeat=width))
    def term(u,v):
        intra = sum(a == b for a,b in zip(u, u[1:]+u[:1]))
        inter = sum(a == b for a,b in zip(u,v))
        return base**(intra+inter)
    t = [[term(u,v) for v in states] for u in states]
    t2 = [[sum(x*y for x,y in zip(row,col)) for col in zip(*t)] for row in t]
    trace = sum(a*b for row,col in zip(t2,zip(*t2)) for a,b in zip(row,col))
    hist = {}
    k = 0
    while trace:
        trace, d = divmod(trace, base)
        if d:
            hist[k] = d
        k += 1
    return hist


def moments(h, center):
    return [sum((k-center)**r*v for k,v in h.items()) for r in range(6)]


_here = Path(__file__).resolve().parent
_inputs = (Path() if Path.cwd() == _here else _here) / "inputs"


def main():
    with Experiment(__file__, goal='逐项核三族计数和低阶矩的判别力',
                    method='逐三元子集分组后全枚举，另算组合和或迹多项式，变异 C',
                    scope='题页 A、B、C 的所有带标号二值标记，互补分计',
                    inputs=[_inputs / 'problem.txt']) as e:
        for k, what in [('graph','邻接图结构和规模'), ('hist','报告整表等于全枚举'),
                        ('trace','组合和或转移矩阵给出同一整表'), ('opt','最小值和指定串'),
                        ('mom','一二四阶矩公式')]:
            e.register(k, what, keys=list(reported))
        e.register('order', '把 B 三行都误按字典序交替，得到 10')
        e.register('mutant', 'C 有不同的非负整表保持对称、前五阶矩和两端')
        for name, (n0, m0, minimum, label, report) in reported.items():
            sets = list(facets(name))
            pairs = adjacency(sets)
            n, m = len(sets), len(pairs)
            def linked(i,j):
                if name == 'A':
                    return True
                if name == 'B':
                    r,s = divmod(i,4)
                    t,u = divmod(j,4)
                    return (r == t and (s^u) in (1,2)) or (r != t and s == u)
                return (i^j).bit_count() == 1
            e.observe('graph', (n,m) == (n0,m0) and pairs ==
                      [(i,j) for i,j in combinations(range(n),2) if linked(i,j)],
                      key=name, evidence=dict(n=n, m=m, sets=sets, pairs=pairs))
            h = Counter()
            first = {}
            for bits in product('01',repeat=n):
                k = score(bits,pairs)
                h[k] += 1
                first.setdefault(k,bits)
            h = dict(sorted(h.items()))
            e.observe('hist', h == report and sum(h.values()) == 2**n,
                      key=name, evidence=dict(actual=h, reported=report, total=sum(h.values())))
            independent = dict(sorted(transfer(name).items()))
            e.observe('trace', h == independent, key=name, evidence=independent)
            opt = ''.join(first[min(h)])
            e.observe('opt', min(h) == score(label,pairs) == minimum and len(label) == n,
                      key=name, evidence=dict(reported=label, first=opt, minimum=min(h), count=h[min(h)]))
            nbr = [set() for _ in sets]
            for i,j in pairs:
                nbr[i].add(j)
                nbr[j].add(i)
            cycles = sum(comb(len(a & b),2) for a,b in combinations(nbr,2))//2
            mu = moments(h,m//2)
            e.observe('mom', mu[1] == 0 and 4*mu[2] == m*2**n and
                      16*mu[4] == (m+6*comb(m,2)+24*cycles)*2**n,
                      key=name, evidence=dict(center=m//2, sums=mu, squares=cycles))
            print(name, n, m, sum(h.values()), h, 'first', opt, 'reported score', score(label,pairs),
                  'squares', cycles, 'moment sums', mu)
            if name == 'B':
                wrong = '010101011010'
                e.observe('order', score(wrong,pairs) == 10, evidence={wrong:score(wrong,pairs)})
            if name == 'C':
                alt = h.copy()
                for j in range(7):
                    alt[10+2*j] += 2*(-1)**j*comb(6,j)
                ok = alt != h and all(v > 0 and v%2 == 0 and v == alt[32-k] for k,v in alt.items())
                ok &= all(h[k] == alt[k] for k in h if abs(k-16) >= 8)
                e.observe('mutant', ok and moments(alt,16) == mu,
                          evidence=dict(changed=alt, sums=moments(alt,16)))
                print('mutant', alt, 'moment sums', moments(alt,16))
    return e.exit_code


if __name__ == '__main__':
    sys.exit(main())
