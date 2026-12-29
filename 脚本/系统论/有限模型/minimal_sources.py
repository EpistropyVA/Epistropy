"""T₇ 三顶的最小合格接合。运行 python -X utf8 -B minimal_sources.py。
独立于 batch_links 的构造，顶点编号 0..6 与 p,q,r。已知预期，非盲。
全验 2^14 字的下闭包，四单形数 28+边差重，增广正合，
16383 个三骨架，唯一双解 013 的七平移及补字，均用 49。
反测给常字添加整颗 01pr（含子面），旧棱两三条读数失效，改查完整边界。
额外低维层按缺失三角面与相对边界列分型，全字对账。独立用树的叶删除序列
计数各型可行低维添加数，校验手证的树计数式。所有结论限旧底诱导、标号保留。
"""
from collections import Counter
from itertools import combinations, product
from math import comb
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiment import Experiment

p, q, r = "pqr"
old = "0123456"
verts = old + "pqr"
words = ["".join(c) for d in range(6) for c in combinations(verts, d)]
address = {s: 1 << i for i, s in enumerate(words)}


def facets(s):
    return [s[:i]+s[i+1:] for i in range(len(s))]


def closure(s):
    return sum(address["".join(t)] for k in range(len(s)+1) for t in combinations(s, k))


cols = {s: sum(address[t] for t in facets(s)) for s in words}
down = {s: closure(s) for s in words}
T = ["".join(sorted(str((int(i)+k) % 7) for i in base))
     for base in ("013", "023") for k in range(7)]
E = ["".join(t) for t in combinations(old, 2)]
f_indices = {e: [j for j, face in enumerate(T) if e in facets(face)] for e in E}
at_vertex = {v: [i for i, f in enumerate(T) if v in f] for v in old}
possible = [s for s in words if len(s) <= 4 and
            any(set(s).intersection(old) <= set(f) for f in T)]
universe = sum(address[s] for s in possible)
bybit = {address[s]: s for s in words}


def nonzero(bits):
    while bits:
        i = bits & -bits
        yield bybit[i]
        bits ^= i


def homology(cells):
    # 全增广链群取直和，dim H̃ 总和 = 列数 - 2 rank ∂。
    piv = {}
    for s in nonzero(cells):
        col = cols[s]
        while col:
            k = col.bit_length()
            if k not in piv:
                piv[k] = col
                break
            col ^= piv[k]
    return cells.bit_count() - 2*len(piv)


def base(word):
    facebit = [(word >> i) & 1 for i in range(14)]
    diff = [e for e, (i, j) in f_indices.items() if facebit[i] != facebit[j]]
    result = 0
    for f, b in zip(T, facebit):
        result |= down[f+"qr"] | down[f+("pq" if b else "pr")]
    for e in diff:
        result |= down[e+"pqr"]
    return result, diff


def decode(sk, corrected):
    flags = []
    source = None
    for e, pair in f_indices.items():
        if corrected:
            d = int(cols[e+"pqr"] & sk == cols[e+"pqr"])
        else:
            d = int(all(sk & address[e+u] for u in ("pq", "pr", "qr")))
        flags.append(d)
        if d == 0 and source is None:
            i = pair[0]
            test = cols[T[i]+"pq"] if corrected else address[e+"pq"]
            source = i, int(test & sk == test)
    known = dict([source] if source is not None else [(0, 0)])
    while len(known) < 14:
        n = len(known)
        for flag, (i, j) in zip(flags, f_indices.values()):
            if i in known:
                known[j] = known[i] ^ flag
            elif j in known:
                known[i] = known[j] ^ flag
        assert len(known) > n
    z = sum(known[j] << j for j in known)
    return flags, ([z] if source is not None else sorted([z, z ^ 16383]))


def structure(sk, w):
    # 从实际缺失单形读相对边界列，以每个非零列的支撑分型。
    omitted = universe ^ sk
    tri = set()
    rel = Counter()
    edges = []
    for s in nonzero(omitted):
        if len(s) == 3:
            tri.add(s)
        if len(s) == 2:
            edges.append(s)
        if len(s) == 4:
            b = cols[s] & omitted
            if b:
                rel[b] += 1
    same = [v for v, idx in at_vertex.items() if len({(w >> i) & 1 for i in idx}) == 1]
    m = len(same)
    expected = Counter(address[a] | address[b] for a, b in combinations(tri, 2))
    if m < 7:
        expected.update({address[a]: 8-m for a in tri})
        valid = not edges and len(tri) == m
    else:
        valid = len(edges) == 1 and len(tri) == 8 and all(set(edges[0]) <= set(f) for f in tri)
    return m, valid and rel == expected


def weighted_trees(n, weight):
    # 根号为 0，根关联每条边有 weight 种选择。
    if n < 2:
        return 1
    return sum(weight**(1+code.count(0)) for code in product(range(n), repeat=n-2))


def variants(m):
    if m == 7:
        direct = 1 + sum(comb(8, j)*weighted_trees(j, 1) for j in range(1, 9))
        formula = 9 + sum(comb(8, j)*j**(j-2) for j in range(2, 9))
    else:
        direct = sum(comb(m, j)*weighted_trees(j+1, 8-m) for j in range(m+1))
        formula = 1 + sum(comb(m, j)*(8-m)*(8-m+j)**(j-1) for j in range(1, m+1))
    return direct, formula


def main():
    with Experiment(__file__, goal="检验最少四胞与实选的读回", scope="T₇ 三顶，固定 qr 的 16384 个字及允许增加的低维列型",
                    method="逐字生成下闭包，增广边界列消元，三骨架分组与解码，相对列计数") as e:
        e.register("base", "每个最小下闭包约化同调全零且有 28+|Dz| 个四单形")
        e.register("decode", "两种解码均恢复，唯两套七面同读，对应49个四单形")
        e.register("shadows", "三骨架数16383，恰有一个双解")
        e.register("extra", "每个实选的可选低维非零列均为预期的图关联列")
        e.register("trees", "按树编码加权求和与闭式逐型一致")
        e.register("raw", "给全一字加01pr及其子面，按图边数仍读出零边差", expect=False)
        e.register("fix", "变异后仍正合，完整边界测试读回原字")
        buckets, types, cost = {}, Counter(), Counter()
        errors = {"base": [], "decode": [], "extra": []}
        for w in range(16384):
            x, diff = base(w)
            sk = x & universe
            buckets.setdefault(sk, []).append(w)
            ntop = (x ^ sk).bit_count()
            cost[ntop] += 1
            if ntop != 28+len(diff) or homology(x):
                errors["base"].append(w)
            good = sorted([127, 16256]) if w in (127, 16256) else [w]
            for refined in (False, True):
                flags, result = decode(sk, refined)
                if result != good or [a for a, b in zip(E, flags) if b] != diff or (len(good)>1 and ntop!=49):
                    errors["decode"].append([w, refined])
            m, ok = structure(sk, w)
            types[m] += 1
            if not ok:
                errors["extra"].append(w)
        e.observe("base", not errors["base"], evidence={"四胞数分布": dict(sorted(cost.items())),
                  "首错": errors["base"][:1]})
        e.observe("decode", not errors["decode"], evidence={"字数":sum(cost.values()), "错误数": len(errors["decode"]),
                  "首错": errors["decode"][:1]})
        collisions = [x for x in buckets.values() if len(x)>1]
        e.observe("shadows", len(buckets)==16383 and collisions == [[127, 16256]],
                  evidence={"骨架数":len(buckets), "双解":collisions[:2]})
        e.observe("extra", not errors["extra"], evidence={"同色星顶数分布":dict(types),
                  "错误数":len(errors["extra"]), "首错":errors["extra"][:1]})
        counts = {m:variants(m) for m in types}
        e.observe("trees", all(a == b for a,b in counts.values()),
                  evidence={"逐型计数与闭式":counts, "可行扩充总数":sum(types[m]*a for m,(a,_) in counts.items())})
        t, _ = base(16383)
        t2 = t | down["01pr"]
        sk = t2 & universe
        old, _ = decode(sk, False)
        new, w = decode(sk, True)
        e.observe("raw", not any(old), evidence={"多出单形":sorted(nonzero(t ^ t2)),
                  "误报棱":[a for a,b in zip(E,old) if b]})
        e.observe("fix", w == [16383] and not any(new) and homology(t2)==0,
                  evidence={"约化同调总维":homology(t2), "解":w, "判变化数":sum(new)})
    return e.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
