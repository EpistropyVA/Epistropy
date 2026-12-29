"""同批新顶与实际链接。运行 python -X utf8 -B batch_links.py。

手证在前，非盲复算。检查全体五个固定顶点上的单纯复形（含全部单点），
旧顶分别取前 1、2、3 个。直接对诱导子批的增广边界消元，另对旧底相对
共同链接的商链消元。预测两判据逐件相同，且各有 6894 个标号复形。
固定 T₇，孤立双顶留 H₂²、H₃，三新顶路径可过但六种顺序只有四种步步过。
反预测：每对可过就能合过；逐旧面连通就能合过；仅留三骨架能读出实际验收。
二支首到协议预测 16384 种终态，三骨架相同且 β₃=49，补四胞后全过，
面选择边差每像两个原像，另存预先指定面的首到者可辨全。必须逐字相等。
无随机、无外部数据。空面用掩码 0，空族和仅含空面的复形分开。
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiment import Experiment


def parts(mask):
    while mask:
        i = mask & -mask
        yield i
        mask ^= i


def subsets(mask):
    t = mask
    while t:
        yield t
        t = (t - 1) & mask
    yield 0


def close(facets):
    return frozenset(s for f in facets for s in subsets(f))


def rank(cols):
    pivots = {}
    for x in cols:
        while x:
            i = x.bit_length()
            if i not in pivots:
                pivots[i] = x
                break
            x ^= pivots[i]
    return len(pivots)


def boundary(s, rows):
    return sum(1 << (s ^ i) for i in parts(s) if (s ^ i) in rows)


@lru_cache(maxsize=12000)
def betti(cells):
    # 输入为包含空面的增广复形，或基于实际基元差的相对链。
    # 按重数列出非零次数。边界行用单形掩码作位号。
    groups = Counter(s.bit_count() for s in cells)
    ranks = {k: rank(boundary(s, cells) for s in cells if s.bit_count() == k)
             for k in groups}
    return tuple(k - 1 for k in sorted(groups)
                 for _ in range(groups[k] - ranks[k] - ranks.get(k + 1, 0)))


def induced(cells, support):
    return frozenset(s for s in cells if not (s & ~support))


def complexes5():
    def extend(cells, size):
        if size > 5:
            yield cells
            return
        allowed = [s for s in range(1, 32) if s.bit_count() == size
                   and all((s ^ i) in cells for i in parts(s))]
        for selected in range(1 << len(allowed)):
            yield from extend(cells | frozenset(allowed[i.bit_length() - 1]
                                                 for i in parts(selected)), size + 1)
    yield from extend(frozenset({0, 1, 2, 4, 8, 16}), 2)


def test_small(e):
    tiny = list(complexes5())
    for k in (1, 2, 3):
        old = (1 << k) - 1
        groups = list(subsets(31 ^ old))[:-1]
        counts, errors = Counter(), []
        for cells in tiny:
            base = induced(cells, old)
            direct, via_links = [], []
            for g in groups:
                direct.append(not betti(induced(cells, old | g)))
                quotient = frozenset(t for t in base if (t | g) not in cells)
                via_links.append(not betti(quotient))
            counts[(all(direct), all(via_links))] += 1
            if all(direct) != all(via_links):
                errors.append(sorted(cells))
        detail = {"逐批与链接": {str(i): n for i, n in counts.items()},
                  "总数": len(tiny), "首个不符": errors[:1]}
        e.observe("small", len(tiny) == len(set(tiny)) == 6894 and not errors,
                  key=k, evidence=detail)


def orbit(seed):
    return tuple(sum(1 << ((u + j) % 7) for u in seed) for j in range(7))


F = orbit((0, 1, 3)) + orbit((0, 2, 3))
K = close(F)
E = sorted(s for s in K if s.bit_count() == 2)
P, Q, R = (1 << i for i in (7, 8, 9))
NEW = P | Q | R


def join(facets):
    return close(t | s for t in F for s in facets)


def three(cells):
    return frozenset(s for s in cells if s.bit_count() <= 4)


def test_examples(e):
    w = P | Q
    single, two, full = join([P]), join([P, Q]), join([w])
    bare = two | {w}
    path = join([w, Q | R])
    cycle = join([w, Q | R, P | R])
    solid = join([NEW])
    for name, x, expected in (
        ("T", K, (1, 1, 2)), ("one", single, ()), ("two", two, (2, 2, 3)),
        ("bare", bare, (1, 2, 2, 3)), ("tree", path, ()),
        ("cycle", cycle, (3, 3, 4)), ("simplex", solid, ()),
        ("joined", full, ()), ("stored", three(full), (3,) * 14),
    ):
        h = betti(x)
        e.observe("cases", h == expected, key=name,
                  evidence={"非零次数": h, "f含空面": sorted(Counter(s.bit_count() - 1 for s in x).items())})
    for j, tau in enumerate(F):
        missing = full - {w | tau}
        e.observe("lost", three(full) == three(missing) and betti(full) == betti(missing),
                  key=j, evidence={"缺四胞": w | tau, "同三骨架": three(full) == three(missing),
                                   "全": betti(full), "缺": betti(missing)})
    def histories(target):
        good = []
        for order in permutations((P, Q, R)):
            support = 127
            for v in order:
                support |= v
                if betti(induced(target, support)):
                    break
            else:
                good.append("".join({P: "p", Q: "q", R: "r"}[v] for v in order))
        return good
    orders = {label: histories(obj) for label, obj in (
        ("树", path), ("圈", cycle), ("单形", solid))}
    e.observe("order", list(map(len, orders.values())) == [4, 0, 6], evidence=orders)
    pairs = [betti(induced(cycle, 127 | a | b)) for a, b in combinations((P, Q, R), 2)]
    e.observe("pair", not any(pairs) and not betti(cycle),
              evidence={"各对": pairs, "合批": betti(cycle)})


def decode(signal, start, neighbors):
    known = {F[0]: start}
    queue = [F[0]]
    for f in queue:
        for g, edge in neighbors[f]:
            if g not in known:
                known[g] = known[f] ^ ((signal >> edge) & 1)
                queue.append(g)
    return sum(known[t] << i for i, t in enumerate(F))


def test_histories(e):
    # 生成端只读旧面上的局部先后。候选 Y 仅作证明与三骨架查询。
    base3 = three(join([NEW]))
    fixed = {tau | Q | R for tau in F} | {edge | NEW for edge in E}
    fixed_closure = close(fixed)
    choices = [(t | P | R, t | P | Q) for t in F]
    edge_delta = [sum(1 << (t ^ i) for i in parts(t)) for t in F]
    neighbors = {t: [(u, t & u) for u in F if (t & u).bit_count() == 2] for t in F}
    low_h = betti(base3)
    cols = {s: boundary(s, base3) for s in fixed.union(*map(set, choices))}
    sizes = Counter()
    seen, ranks, errors = set(), Counter(), []
    # 与先到字的重建规则对照，查全部 2^10 个候选单形。
    # low_bits 为所有低维肯定项，按掩码编号存放。
    low_bits = sum(1 << s for s in base3 | fixed)
    fixed_bits = sum(1 << s for s in fixed_closure)
    face_bits = {s: sum(1 << t for t in subsets(s)) for row in choices for s in row}
    for z in range(1 << 14):
        first = [(z >> j) & 1 for j in range(14)]
        signal = 0
        top = set(fixed)
        eager, lazy = fixed_bits, low_bits
        for j, flag in enumerate(first):
            actual = F[j] | P | (Q if flag else R)
            top.add(actual)
            eager |= face_bits[actual]
            lazy |= 1 << choices[j][flag]
            if flag:
                signal ^= edge_delta[j]
        r = rank(cols[x] for x in top)
        ranks[r] += 1
        seen.add(lazy)
        sizes[signal] += 1
        recovered = decode(signal, first[0], neighbors)
        if eager != lazy or r != 49 or len(top) != 49 or recovered != z:
            errors.append([z, r, recovered, eager ^ lazy])
    e.observe("schedule", len(seen) == 16384 and low_h == (3,) * 49 and not errors,
              evidence={"共同三骨架H3": low_h.count(3), "完整复形数": len(seen),
                        "四维边界秩分布": dict(ranks), "错误数": len(errors), "例": errors[:1]})
    e.observe("provenance", Counter(sizes.values()) == {2: 8192} and not errors,
              evidence={"边差原像大小及重数": dict(Counter(sizes.values())),
                        "固定面补读后错误数含展开校验": len(errors)})
    for j, origin in enumerate((F[:7], F[7:])):
        sig = Counter(t ^ i for t in origin for i in parts(t))
        e.observe("twins", len(sig) == 21 and set(sig.values()) == {1},
                  key=j, evidence={"含013": F[0] in origin, "面数": len(origin),
                                   "每棱次数分布": dict(Counter(sig.values()))})
    # 去掉一个不参与任何旧面图的四胞，不改三骨架与旧面图。
    top = fixed | {a for a, _ in choices}
    x = close(top)
    cut = x - {E[0] | NEW}
    graphs = [sum((f | v | w) in cut for v, w in combinations((P, Q, R), 2)) for f in F]
    e.observe("connected", not betti(cut),
              evidence={"各图边数": graphs, "同三骨架": three(cut) == three(x),
                        "撤去": E[0] | NEW, "原": betti(x), "后": betti(cut)})
    e.observe("mutation", betti(cut) == (3,) and set(graphs) == {2} and not betti(x)
              and three(cut) == three(x), evidence={"余量次数": betti(cut)})


def main():
    with Experiment(__file__, goal="同批添顶的逐批判据、终态与来源读回",
                    scope="五点全复形，固定七点环面三新顶，十四处二选一",
                    method="模二增广边界消元、相对商链、原面登记先后与逐位恢复") as e:
        e.register("small", "全部非空子批正合等价于全部共同旧链接在旧底中同调同构",
                   keys=[1, 2, 3])
        e.register("cases", "按所列九个复形分别预报全部非零约化同调次数",
                   keys=["T", "one", "two", "bare", "tree", "cycle", "simplex", "joined", "stored"])
        e.register("lost", "撤任一最高四胞留同一三骨架，仍与原合格者同同调",
                   keys=range(14), expect=False)
        e.register("order", "三顶按序的合格前缀路数分别为四、零、六")
        e.register("pair", "环形接合的各对与整批都过检", expect=False)
        e.register("schedule", "逐面先到两支全部合格且三骨架相同，逐单形恢复，终态互异")
        e.register("provenance", "8192 个边差值各有两个原像，首面一位恢复全部字")
        e.register("twins", "两套七面各使每棱都被选一次", keys=[0, 1])
        e.register("connected", "每张旧面图连通就算合格，删一跨三顶四胞仍过", expect=False)
        e.register("mutation", "删一跨三顶四胞只余 H3 一维，旧面图仍均为树")
        test_small(e)
        test_examples(e)
        test_histories(e)
    return e.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
