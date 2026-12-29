"""单位立方体的四角取段、固定问单与两种答法。已知预期，独立复算。

python -X utf8 -B 脚本/系统论/replay_face_queries.py
加 --a 脚本/系统论/inputs/A.json 可另核旧件外层点号和实路。
只读该件的 cells。无外件时用标准立方体与例路，不作实物验收。

六对依 AB AC AD BC BD CD 排。行向量分别给 4D 或 2h 的十二个系数，
前六列乘差一价 u，后六列乘差二价 w。验表时存两倍价格，全用整数。
先找有理反例排除整批问单，再对余下的极小问单逐个验秩。
连续正值唯一性的理由是同一 w 的两题之差绝对值小于四（比较 2h），
故若都是奇整数 h，须有相同的差一项和。仅有差一项的题亦定和为二。
将实解偏离目标解的每个 w 分别模四平移，遂满足所选行的齐次方程。
满秩给 u=1 及 w≡4 (mod 4)，再用 0<w≤4。距离直接验三角。
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations, pairwise, permutations, product
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Experiment

V = range(8)
K = range(4)
ODD = (7, 1, 2, 4)
PAIRS = tuple(combinations(K, 2))
BITS = (1, 2, 4)
FOUR = (1, 2, 4, 7)
EXAMPLE = (0, 1, 3, 2, 6, 4, 5, 7)
TARGET = (2,) * 6 + (8,) * 6


def word(seq):
    return "".join(map(str, seq))


def odd_site(a):
    return ODD.index(a if a in ODD else 7 ^ a)


def counts(path):
    z = [0] * 4
    for a, b in pairwise(path):
        bit = a ^ b
        if bit not in BITS:
            raise ValueError("段中有非棱步")
        for i, o in enumerate(ODD):
            z[i] += (o & bit) == (b & bit)
    return tuple(z)


def row(z, omit=None):
    diff = [abs(z[i]-z[j]) if omit not in (i, j) else 0 for i, j in PAIRS]
    return tuple(int(d == t) for t in (1, 2) for d in diff)


def dot(a, b):
    return sum(i*j for i, j in zip(a, b, strict=True))


def route_a(file):
    cells = [tuple(sorted(t)) for t in json.loads(file.read_text(encoding="utf-8"))["cells"]]
    freq = Counter(f for t in cells for f in combinations(t, 3))
    skin = defaultdict(set)
    for f, n in freq.items():
        if n == 1:
            for i in f:
                skin[i].update(set(f) - {i})
    corners = {i for i in skin if len(skin[i]) == 6}
    hubs = set(skin) - corners
    earlier = {}
    for a in corners:
        incident = [t for t in cells if a in t]
        inner = Counter(x for t in incident for x in t if x not in skin)
        twin, = [x for x, n in inner.items() if n == 6]
        earlier[a] = {x for t in incident if twin in t for x in t if x in corners and x != a}
    order, left = [], set(corners)
    while left:
        v, = [a for a in left if not earlier[a] & left]
        left.remove(v)
        order.append(v)
    # 用首三访和外皮角邻接找全部相容标号，要求只有一个。
    names, = [p for p in permutations(order) if (p[0], p[1], p[3]) == tuple(order[:3])
              and all((p[j] in skin[p[i]]) == ((i ^ j) in BITS) for i, j in combinations(V, 2))]
    route = tuple(names.index(a) for a in order)
    faces = {h: frozenset(names.index(a) for a in skin[h] & corners) for h in hubs}
    return route, faces, dict(cells=len(cells), names=names, route=word(route),
                              faces={str(h): sorted(faces[h]) for h in sorted(hubs)})


def geometry(e, file):
    if file:
        route, faces, evidence = route_a(file)
        e.observe("A", route == EXAMPLE and evidence["cells"] == 136 and len(faces) == 6
                  and faces[2280081] == {0, 1, 4, 5} and faces[4310385] == {2, 3, 6, 7},
                  evidence=evidence)
    else:
        route = EXAMPLE
        faces = {i: frozenset(a for a in V if a & bit == val)
                 for i, (bit, val) in enumerate((s, v) for s in BITS for v in (0, s))}
    def hub(a, c):
        h, = [h for h, f in faces.items() if {a, c} <= f]
        return h
    queries = {}
    for b in V:
        k = odd_site(b ^ 7)
        # 在角与面心的关联图上，问 b 和问 b^7 各留下哪些份内号？
        slots = {q: hub(b, b ^ q) for q in (3, 5, 6)}
        def kept(a):
            return sorted([i for i in FOUR if b ^ i != a]
                          + [q for q, h in slots.items() if a not in faces[h]])
        e.observe("Q", kept(b) == list(FOUR) and kept(b ^ 7) == list(range(1, 7)),
                  key=b, evidence=[kept(b), kept(b ^ 7)])
        for x, y in combinations(BITS, 2):
            q = x ^ y
            pair, ids, records = [], [], []
            for i, j in ((x, y), (7 ^ q, 7)):
                a, c = b ^ i, b ^ j
                l, r = sorted((route.index(a), route.index(c)))
                seg = route[l:r+1]
                z = counts(seg)
                ij = tuple(sorted((odd_site(a), odd_site(c))))
                h = row(z, k)
                queries.setdefault((k, ij), set()).add(h)
                pair.append(h)
                ids.append(hub(a, c))
                records.append([word((i, j)), [a, c], word(seg), z, h])
            w = tuple(int(p == tuple(sorted((odd_site(b ^ x), odd_site(b ^ y))))) for p in PAIRS)
            delta = tuple(a-c for a, c in zip(*pair))
            mids = ids[0] == slots[q] and faces[ids[0]].isdisjoint(faces[ids[1]])
            e.observe("EDGE", mids and delta == (0,)*6 + w and sum(pair[1][6:]) == 0,
                      key=(b, q), evidence={"本份问位": slots[q], "两实面心": ids,
                                            "份内、实角、段、次数、系数": records})
    rows = [next(iter(queries[k, p])) for k in K for p in PAIRS]
    e.observe("TYPES", len(queries) == 24 and all(len(s) == 1 for s in queries.values()),
              evidence={"删杆、端杆对": len(queries), "不同系数行": len(set(rows))})
    return rows


def readings(path, k):
    z = counts(path)
    linear = [abs(z[i]-z[j]) for i, j in PAIRS]
    keep = [d for p, d in zip(PAIRS, linear) if k not in p]
    # 用 2h₂, 4D₂, 2h₄, 4D₄ 避免整除掩盖非整数。
    return (sum(keep), sum(linear), sum(d*d for d in keep), sum(d*d for d in linear))


def paths(e, rows):
    kinds = Counter()
    covered, lost, global_only = set(), defaultdict(set), defaultdict(set)
    paths_seen = segments = items = bad = qcount = qodd = qbad = 0
    for path in permutations(V):
        if any(a ^ c not in BITS for a, c in pairwise(path)):
            continue
        paths_seen += 1
        for i, a in enumerate(path):
            for j in range(i, 8):
                c, seg = path[j], path[i:j+1]
                segments += 1
                lam = int((a in ODD) != (c in ODD))
                member = int(a ^ c in range(1, 7))
                z = counts(seg)
                bad += lam != (j-i) % 2 or any(2*v != j-i+(a^o).bit_count()-(c^o).bit_count()
                                                 for o, v in zip(ODD, z))
                for k in K:
                    items += 1
                    covered.add((a, c, k))
                    h, d, hh, dd = readings(seg, k)
                    kinds[h, lam, member, hh, dd, d] += 1
                    lost[h, d].add(member)
                    global_only[d, lam].add(hh)
                    reconstructed = (h + 2*(h == 4)*(1+lam), d + (d == 6)*(2+4*lam))
                    bad += (reconstructed != (hh, dd) or hh % 4 != 2*member or
                            dd != 4*(a^c).bit_count())
        for b in V:
            k = odd_site(b ^ 7)
            for i, j in combinations(FOUR, 2):
                a, c = b ^ i, b ^ j
                l, r = sorted((path.index(a), path.index(c)))
                seg = path[l:r+1]
                ij = PAIRS.index(tuple(sorted((odd_site(a), odd_site(c)))))
                bad += row(counts(seg), k) != rows[6*k+ij]
                qcount += 1
                qodd += (r-l) % 2
                qbad += readings(seg, k)[0] % 4 != 2
    e.observe("HALF", (paths_seen, segments, items, len(covered), len(kinds), bad)
              == (144, 5184, 20736, 256, 6, 0),
              evidence={"路、段、项、端对删位、不符": [paths_seen, segments, items, len(covered), bad],
                        "2h₂ λ 成员 2h₄ 4D₄ 4D₂ 次数": [[*k, n] for k,n in sorted(kinds.items())]})
    e.observe("ODD", qodd > 0, evidence={"1247题": qcount, "奇步": qodd})
    e.observe("RAW", qbad == 0, evidence={"1247题": qcount, "h₂原奇偶错误": qbad})
    e.observe("DROP", all(len(vals) == 1 for vals in lost.values()),
              evidence={"2h₂,4D₂": [k for k, v in lost.items() if len(v) > 1] or "无歧义"})
    e.observe("GLOBAL", all(len(vals) == 1 for vals in global_only.values()),
              evidence={"4D₂,λ": [k for k, v in global_only.items() if len(v) > 1] or "无歧义"})
    loops = [counts((a, a^i, a)) for a, i in product(V, BITS)]
    e.observe("LOOP", set(loops) == {(1,)*4}, evidence={"折返": len(loops), "取值": sorted(set(loops))})


def global_rows():
    result = {}
    for a, c in product(V, repeat=2):
        path = [a]
        for bit in BITS:
            if (a ^ c) & bit:
                path.append(path[-1] ^ bit)
        result[a, c] = row(counts(path))
    return result


def metric(table, g):
    d = {ac: dot(r, table) for ac, r in g.items()}  # 8D
    return (min(table) > 0 and all(d[a,c] == d[c,a] and (d[a,c] == 0) == (a == c)
            and (a^c not in BITS or d[a,c] == 8) for a,c in d)
            and all(d[a,c] <= d[a,b]+d[b,c] for a,b,c in product(V, repeat=3)))


def passed(rows, table):
    return sum(1 << i for i, r in enumerate(rows) if dot(r, table) % 8 == 4)


def witnesses(rows, axes):
    # 每一问至多含一个 w。逐 w 选出所有不可扩大的通过集，再合并六项。
    # 这些试探价无需穷尽连续域，只须给每个被排除的问单一张实际反表。
    for i in range(6):
        yield TARGET[:6+i] + (4,) + TARGET[7+i:]
    for u in product((1, 2, 3), repeat=6):
        if u == TARGET[:6] or any(dot(a[:6], u) != 8 for a in axes):
            continue
        options = []
        for i in range(6):
            masks = {}
            group = [r for r in rows if r[6+i]]
            for w in range(1, 9):
                m = sum(1 << j for j, r in enumerate(group) if (dot(r[:6], u)+w) % 8 == 4)
                masks[m] = w
            options.append([w for m, w in masks.items()
                            if not any(n != m and m & n == m for n in masks)])
        for ws in product(*options):
            yield u + ws


def subsets(mask):
    # 二进制整数的第 s 位代表编号为 s 的固定问单。置位所有 s ⊆ mask。
    num = 1
    while mask:
        bit = mask & -mask
        num |= num << bit
        mask ^= bit
    return num


def indices(bits):
    for i, n in enumerate(bits.to_bytes((bits.bit_length()+7)//8, "little")):
        while n:
            yield 8*i+(n & -n).bit_length()-1
            n &= n-1


def rank(matrix):
    basis = {}
    for v in matrix:
        for j in range(len(v)):
            if v[j] == 0:
                continue
            if j not in basis:
                basis[j] = v
                break
            pivot = basis[j]
            v = tuple(pivot[j]*a-v[j]*b for a, b in zip(v, pivot))
    return len(basis)


def audit(e, rows):
    g = global_rows()
    axes = sorted({g[0, i] for i in BITS})
    full = (1 << 24) - 1
    e.observe("UNIT", len(axes) == 3 and rank(axes) == 3 and metric(TARGET, g)
              and passed(rows, TARGET) == full,
              evidence={"三轴": axes, "目标表通过集": passed(rows, TARGET)})
    bridges = []
    for a, b in PAIRS:
        i = PAIRS.index((a,b))
        table = TARGET[:6+i] + (4,) + TARGET[7+i:]
        mask = passed(rows, table)
        bridges.append([a,b, [6 - ((mask >> (6*k)) & 63).bit_count() for k in K]])
    e.observe("TWO", any(f[a]+f[b] > 0 for a,b,f in bridges),
              evidence={"两删杆及各桥拒绝数": bridges})
    ranks = [rank(axes + [r for j,r in enumerate(rows) if j//6 != k]) for k in K]
    e.observe("THREE", all(f == [int(k not in (a,b)) for k in K] for a,b,f in bridges)
              and ranks == [12]*4, evidence={"略去各整桥后的总秩": ranks})
    alt = {}
    for table in witnesses(rows, axes):
        if table == TARGET or not metric(table, g):
            raise ValueError(("反表不合前提", table))
        alt[passed(rows, table)] = table
    refuted = 0
    for m in alt:
        refuted |= subsets(m)
    survived = subsets(full) ^ refuted
    reducible = 0
    for j in range(24):
        bit = 1 << j
        reducible |= (survived & subsets(full ^ bit)) << bit
    # 只要有一题删后仍存活，则大问单可缩小。以下逐套核余下的极小问单。
    sizes = Counter()
    for m in indices(survived & ~reducible):
        mat = axes + [r for j,r in enumerate(rows) if m & (1 << j)]
        sizes[m.bit_count(), rank(mat)] += 1
    wmasks = [sum(1 << j for j, r in enumerate(rows) if r[6+i]) for i in range(6)]
    largest = max(alt, key=int.bit_count)
    largest_covered = max((m for m in alt if all(m&w for w in wmasks)), key=int.bit_count)
    e.observe("NINE", sizes == {(9,12): 16000} and largest.bit_count() == 22
              and largest_covered.bit_count() == 15,
              evidence={"问单总数": 1 << 24, "反表通过集种数": len(alt),
                        "反例排除": refuted.bit_count(), "余下": survived.bit_count(),
                        "极小问单的题数、总秩、套数": [[*k,n] for k,n in sorted(sizes.items())],
                        "最大失败及覆盖后最大失败的题数、掩码、两倍价":
                        [[m.bit_count(), m, alt[m]] for m in (largest, largest_covered)]})
    outputs = set()
    for w in product((4, 8), repeat=6):
        table = TARGET[:6] + w
        if not metric(table, g):
            raise ValueError(("混合表距离失效", table))
        # 只验 1247 内的端对。h=2 改交 3，D=3/2 改交 2。
        outputs.add((tuple(12 if (h := dot(r, table)) == 8 else h for r in rows),
                     tuple(16 if (d := dot(g[a,c], table)) == 12 else d
                           for a,c in g if (a^c).bit_count() == 2)))
    e.observe("OUTPUT", len(outputs) == 64,
              evidence={"64张表交出的成品种数": len(outputs)})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path)
    file = parser.parse_args().a
    with Experiment(__file__, goal="核对面心、实段、奇整数问单与半格解码",
                    scope="单位立方体，所有有向自避满路及前向段，四删位，24种固定题的所有子集。"
                          + ("另取 A 外层。" if file else "仅标准立方体。"),
                    method="到达面登记，逐对求系数。以有理反表排除子集，其余极小问单整系数消元。"
                           "比较答题前后的数值。已知预期。",
                    inputs=[file] if file else []) as e:
        if file:
            e.register("A", "A 件由胞表认回 01326457 和问位 5 所涉两面心")
        e.register("Q", "角面关联图按缺席角与桥角取出 1247 和 123456", keys=V)
        e.register("EDGE", "共问位、实面相对，2h 相减只余一个 w，含桥行无 w",
                   keys=product(V, (3, 5, 6)))
        e.register("TYPES", "按删杆和两端杆归并后有 24 个题型，系数逐型不变")
        e.register("HALF", "144 路全段的次数及两种读数还原相符，1247 题系数与例路相符")
        e.register("ODD", "1247 内有奇步段", expect=False)
        e.register("RAW", "h₂ 原奇偶在 1247 内均答对", expect=False)
        e.register("DROP", "h₂ 与线性全局距离足以答全端对成员", expect=False)
        e.register("GLOBAL", "线性全局距离和步奇偶可还原局部平方读数", expect=False)
        e.register("LOOP", "单棱折返在四处各写一笔")
        e.register("UNIT", "轴约束秩三，目标表为单位棱距离，全部原 h 题通过")
        e.register("TWO", "至少一组两整桥可检出本两杆间单改差二价为二", expect=False)
        e.register("THREE", "其余两桥各检出一题，任取三整桥连轴约束满秩")
        e.register("NINE", "反表未排除的极小问单均为九题且满秩，16000套，反例最大22题、覆盖后15题")
        e.register("OUTPUT", "64 张混合表在 1247 内修正后仍能逐表辨认", expect=False)
        rows = geometry(e, file)
        paths(e, rows)
        audit(e, rows)
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
