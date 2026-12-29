"""Run with python -X utf8 -B 脚本/系统论/check_lift.py

Binary chains for m = 3 and 9. At C0 the low two bits are the poles, then
the equator in index order. At C1 the low m bits form row 0, then row 1.
At C2 bit j represents the face between j and j+1 mod m. F shifts by +1.
The input defines the maps on bases. No field multiplication is tested.
"""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Experiment


LAYERS = (3, 9)
DEGREES = range(-1, 4)
POLES = (0, 1)


def dim(m, q):
    return {-1: 1, 0: m + 2, 1: 2*m, 2: m, 3: 1}.get(q, 0)


def basis(n):
    return (1 << j for j in range(n))


def parity(x):
    return x.bit_count() & 1


def mask(m):
    return (1 << m) - 1


def rotate(m, x):
    return ((x << 1) & mask(m)) | (x >> (m-1))


def d(m, q, x):
    if q == 0:
        return parity(x)
    if q == 1:
        u, v = x & mask(m), x >> m
        return parity(u) | (parity(v) << 1) | ((u ^ v) << 2)
    if q == 2:
        row = x ^ rotate(m, x)
        return row | (row << m)
    if q == 3:
        return x * mask(m)
    return 0


def F(m, q, x):
    if q == 0:
        return rotate(2, x & 3) | (rotate(m, x >> 2) << 2)
    if q == 1:
        return rotate(m, x >> m) | (rotate(m, x & mask(m)) << m)
    if q == 2:
        return rotate(m, x)
    return x


def columns(q, x, src, dst, f):
    if q == 0:
        return (x & 3) | (f(x >> 2) << 2)
    if q == 1:
        return f(x & mask(src)) | (f(x >> src) << dst)
    if q == 2:
        return f(x)
    return x


def i(q, x):
    return columns(q, x, 3, 9, lambda b: b | (b << 3) | (b << 6))


def r(q, x):
    return columns(q, x, 9, 3, lambda b: (b ^ (b >> 3) ^ (b >> 6)) & 7)


def h(m, p, q, x):
    if q == -1:
        return (x * mask(m)) << 2
    if q == 0:
        a, b = x & 3, x >> 2
        fill = (a & 1)*mask(m) | ((a >> 1)*mask(m) << m)
        return fill ^ ((b ^ (parity(b)*mask(m))) << (m*p))
    if q == 1:
        # Integrate on the row opposite P, starting with z[m-1] = 0.
        row = (x >> (m*(1-p))) & mask(m)
        row ^= parity(row)*mask(m)
        z = 0
        bit = 0
        for j in range(m):
            bit ^= (row >> j) & 1
            z |= bit << j
        return z ^ (parity(z)*mask(m))
    if q == 2:
        return parity(x)
    return 0


def rank(images):
    pivots = {}
    for x in images:
        while x:
            j = x.bit_length()
            if j not in pivots:
                pivots[j] = x
                break
            x ^= pivots[j]
    return len(pivots)


def plan(e):
    e.register("chain", "d²=0，增广列正合，全体边之和的边界恰为两极", keys=LAYERS)
    e.register("maps", "F、i、r 为链映射，i、r 与 F 交换，ri=I", keys=DEGREES)
    e.register("ir", "ir 在大层边链上恒等", expect=False)
    e.register("fiber", "联合像秩 12，每对可达的 (r₁x,d₁x) 有 64 条边链")
    e.register("even", "h₁ 给出唯一偶面解", keys=product(LAYERS, POLES))
    e.register("contract", "dh+hd=I 且 h²=0", keys=product(LAYERS, POLES, DEGREES))
    e.register("tower", "同一 P 下 h 与 i、r 交换", keys=product(POLES, DEGREES))
    e.register("moving", "Fh_P=h_(1-P)F", keys=product(LAYERS, POLES, DEGREES))
    e.register("fixed", "固定 P 满足 Fh_P=h_PF", keys=product(LAYERS, POLES, (-1, 2, 3)))
    e.register("fixed_fail", "固定 P 满足 Fh_P=h_PF", keys=product(LAYERS, POLES, (0, 1)),
               expect=False)
    e.register("obstruction", "B₀+B₁ 有 F^m 固定的边链原像", keys=LAYERS, expect=False)
    e.register("mutant", "将 r 换作截取前三列仍同时满足 ri=I 和 d₁r₁=r₀d₁", expect=False)
    e.register("short", "每对赤道点有两条最短路，在赤道偶子空间上同时取最短路的线性选择恰为共极的两种",
               keys=LAYERS)
    e.register("mixed", "指定一对经极 1、其余经极 0 的逐对最短选择能线性延拓", keys=LAYERS,
               expect=False)


def difference(n, left, right):
    """Check two linear maps on the whole basis. Witnesses use the bit order above."""
    defects = []
    first = None
    for x in basis(n):
        a, b = left(x), right(x)
        if a != b:
            defects.append(a ^ b)
            if first is None:
                first = dict(input=x, left=a, right=b)
    return dict(basis=n, failed=len(defects), rank=rank(defects), first=first)


def check_layer(e, m):
    ranks = [rank(d(m, q, x) for x in basis(dim(m, q))) for q in range(-1, 5)]
    homology = [dim(m, q) - ranks[q+1] - ranks[q+2] for q in DEGREES]
    double = [sum(bool(d(m, q-1, d(m, q, x))) for x in basis(dim(m, q))) for q in (1, 2, 3)]
    poles = d(m, 1, mask(2*m))
    e.observe("chain", not any(double + homology) and poles == 3, key=m,
              evidence=dict(rank_d0_to_d3=ranks[1:-1], dim_H_minus1_to_3=homology,
                            d_squared_failures=double, all_edges_boundary=poles))

    # Solve the even lift by directly listing boundaries, independently of prefix integration.
    even = {}
    count = 0
    for z in range(1 << m):
        if not parity(z):
            count += 1
            even[d(m, 2, z)] = z
    for p in POLES:
        failures = 0
        for x in range(1 << (2*m)):
            target = x ^ h(m, p, 0, d(m, 1, x))
            failures += even.get(target) != h(m, p, 1, x)
        e.observe("even", count == len(even) and failures == 0, key=(m, p),
                  evidence=dict(even_faces=count, images=len(even), edges=1 << (2*m), failed=failures))

    # An F-equivariant h0 would take this fixed 0-cycle to an F^m-fixed preimage.
    def power(q, x):
        for _ in range(m):
            x = F(m, q, x)
        return x

    cycle = (1 << 2) | (1 << 3)
    if power(0, cycle) != cycle or d(m, 0, cycle):
        raise ValueError("invalid fixed cycle")
    fixed = Counter(d(m, 1, x) for x in range(1 << (2*m)) if power(1, x) == x)
    e.observe("obstruction", fixed[cycle] > 0, key=m,
              evidence=dict(cycle=cycle, edges=1 << (2*m), fixed_boundaries=sorted(fixed.items()),
                            fixed_lifts=fixed[cycle]))


def check_maps(e):
    for q in DEGREES:
        report = {}
        for m in LAYERS:
            report[f"dF=Fd_{m}"] = difference(dim(m, q),
                lambda x: d(m, q, F(m, q, x)), lambda x: F(m, q-1, d(m, q, x)))
        for g, a, b in ((i, 3, 9), (r, 9, 3)):
            report[f"d{g.__name__}={g.__name__}d"] = difference(dim(a, q),
                lambda x: d(b, q, g(q, x)), lambda x: g(q-1, d(a, q, x)))
            report[f"F{g.__name__}={g.__name__}F"] = difference(dim(a, q),
                lambda x: F(b, q, g(q, x)), lambda x: g(q, F(a, q, x)))
        report["ri=I"] = difference(dim(3, q), lambda x: r(q, i(q, x)), lambda x: x)
        e.observe("maps", all(v["failed"] == 0 for v in report.values()), key=q, evidence=report)
    ir = difference(18, lambda x: i(1, r(1, x)), lambda x: x)
    e.observe("ir", ir["failed"] == 0, evidence=ir)

    def cut(q, x):
        return columns(q, x, 9, 3, lambda b: b & 7)

    split = difference(6, lambda x: cut(1, i(1, x)), lambda x: x)
    chain = difference(18, lambda x: d(3, 1, cut(1, x)), lambda x: cut(0, d(9, 1, x)))
    e.observe("mutant", split["failed"] == chain["failed"] == 0,
              evidence=dict(ri=split, d1=chain))


def check_fibers(e):
    def obs(x):
        return r(1, x), d(9, 1, x)

    c = Counter(obs(x) for x in range(1 << 18))
    counts = Counter(c.values())
    joint = rank(a | (b << 6) for a, b in map(obs, basis(18)))
    # Independently list targets satisfying d₁(a) = r₀(b) and d₀(b) = 0.
    allowed = {(a, b) for a in range(64) for b in range(2048)
               if d(3, 1, a) == r(0, b) and d(9, 0, b) == 0}
    total = mask(18)
    delta = (1 | (1 << 3)) * (1 | (1 << 9))
    pair = [obs(total), obs(total ^ delta)]
    ok = (joint == 12 and counts == {64: 4096} and allowed == c.keys()
          and pair == [(63, 3), (63, 3)] and total != total ^ delta)
    e.observe("fiber", ok, evidence=dict(edges=c.total(), rank=joint, free=18-joint,
              sizes=sorted(counts.items()), compatible=len(allowed),
              difference=len(allowed ^ c.keys()), edges_pair=[total, total ^ delta], obs=pair))


def check_h(e):
    for m, p, q in product(LAYERS, POLES, DEGREES):
        key = (m, p, q)
        n = dim(m, q)
        hom = difference(n, lambda x: d(m, q+1, h(m, p, q, x)) ^ h(m, p, q-1, d(m, q, x)),
                         lambda x: x)
        square = difference(n, lambda x: h(m, p, q+1, h(m, p, q, x)), lambda x: 0)
        e.observe("contract", hom["failed"] == square["failed"] == 0, key=key,
                  evidence=dict(identity=hom, square=square))
        for dest, name in ((1-p, "moving"), (p, "fixed_fail" if q in (0, 1) else "fixed")):
            test = difference(n, lambda x: F(m, q+1, h(m, p, q, x)),
                              lambda x: h(m, dest, q, F(m, q, x)))
            e.observe(name, test["failed"] == 0, key=key, evidence=test)
    for p, q in product(POLES, DEGREES):
        report = {}
        for g, a, b in ((i, 3, 9), (r, 9, 3)):
            report[g.__name__] = difference(dim(a, q),
                lambda x: g(q+1, h(a, p, q, x)), lambda x: h(b, p, q, g(q, x)))
        e.observe("tower", all(v["failed"] == 0 for v in report.values()), key=(p, q), evidence=report)


def check_shortest(e, m):
    # List every chain of weight <= 2. No formula for the shortest lifts is assumed.
    pairs = list(combinations(range(m), 2))
    paths = {}
    edges = tuple(basis(2*m))
    for weight in range(3):
        for chosen in combinations(edges, weight):
            x = sum(chosen)
            paths.setdefault(d(m, 1, x), []).append(x)
    lifts = {(a, b): paths[((1 << a) | (1 << b)) << 2] for a, b in pairs}
    sizes = Counter(tuple(x.bit_count() for x in xs) for xs in lifts.values())

    # y_ab = y_0a + y_0b, where y_00 = 0. The y_0j, j>0, form a basis.
    accepted = []
    errors = Counter()
    for ys in product(*(lifts[0, j] for j in range(1, m))):
        images = (0, *ys)
        bad = sum((images[a] ^ images[b]) not in lifts[a, b] for a, b in pairs)
        errors[bad] += 1
        if bad == 0:
            accepted.append(ys)
    common = {tuple(((1 << j) | 1) << (p*m) for j in range(1, m)) for p in POLES}
    ok = (sizes == {(2, 2): len(pairs)} and errors.total() == 1 << (m-1)
          and len(accepted) == 2 and set(accepted) == common)
    e.observe("short", ok, key=m, evidence=dict(pairs=len(pairs), lengths=sorted(sizes.items()),
              candidates=errors.total(), failures_per_candidate=sorted(errors.items()),
              passed=len(accepted), basis_images=accepted))

    mixed = {(a, b): ((1 << a) | (1 << b)) << (m if (a, b) == (0, 1) else 0)
             for a, b in pairs}
    if any(x not in lifts[pair] for pair, x in mixed.items()):
        raise ValueError("the mixed control is not a valid two-edge selection")
    defect = mixed[0, 1] ^ mixed[0, 2] ^ mixed[1, 2]
    e.observe("mixed", defect == 0, key=m, evidence=dict(checked_pairs=len(mixed),
              triangle_01_02_12=[mixed[0, 1], mixed[0, 2], mixed[1, 2]], xor=defect))


def main():
    with Experiment(__file__, goal="核给定增广复形的升降、联合读数与收缩",
                    scope="二进制模型 m=3,9。次数 -1..3。最短路只取赤道点对。",
                    method="映射逐基核。穷举偶面和边链核 h₁、固定原像及大层联合纤维。"
                           "枚举至多两棱的边链，再从赤道偶子空间的星形基穷举线性最短路选择。"
                           "C₀ 低两位为两极，其余是赤道。C₁ 低 m 位为行 0。"
                           "键按 m,P,q 顺序省略不适用项。expect=false 保留反例。") as e:
        plan(e)
        for m in LAYERS:
            check_layer(e, m)
            check_shortest(e, m)
        check_maps(e)
        check_fibers(e)
        check_h(e)
    return e.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
