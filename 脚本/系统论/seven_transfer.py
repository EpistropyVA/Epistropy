"""七点握手环面上的单向校验与逐期回读。运行 python -X utf8 seven_transfer.py。

见过旧秩、八腿及六个配对和加一位的解法。另验直接读取 A 的前四面和
B 的前三面。按 01 的八腿路线经仿射换标生成各列，不用循环核公式。
七面计数取实测投影的不同像数，再与检线式及组合计数对照。复核 B₂ 换 B₃ 的反例。
以各期单棱脉冲重建一至四期的整段观测矩阵，逐种权限核其零空间维数。
"""
from collections import Counter, defaultdict
from functools import reduce
from itertools import combinations, product
from math import comb
from operator import xor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Experiment


V = range(7)
Q = (1, 2, 4)
EDGES = list(combinations(V, 2))
FACES = [set((i+j) % 7 for j in base) for base in ((0, 1, 3), (0, 2, 3)) for i in V]
LEGS = [(side, y, x) for side in (1, -1) for y in V for x in V if (side*(y-x)) % 7 in Q]
EIGHT = [(side, y, x) for side, y, pair in
         [(1, 0, (3, 5)), (1, 1, (0, 4)), (-1, 0, (1, 2)), (-1, 2, (3, 4))] for x in pair]
SEVEN = (0, 1, 2, 3, 7, 8, 9)


def bit(i, j):
    return 1 << EDGES.index(tuple(sorted((i, j))))


def mask(positions):
    return sum(1 << i for i in positions)


def column(i, j):
    a, b = (i, j) if (j-i) % 7 in Q else (j, i)

    def change(k):
        return (a + (b-a)*k) % 7

    p = mask(k for k, f in enumerate(FACES) if {a, b} <= f)
    assert {FACES[k].difference((a, b)).pop() for k in range(14) if p >> k & 1} == {
        change(3), change(5)}
    walk = [(1, 2, 0, 5), (-1, 4, 5, 1), (-1, 6, 1, 3), (1, 4, 3, 0)]
    visits = [LEGS.index((side, change(y), change(x))) for side, y, u, v in walk for x in (u, v)]
    assert len(set(visits)) == 8
    return p, mask(visits)


def all_sums(cols):
    out = [(0, 0)]
    for p, l in cols:
        out += [(a ^ p, b ^ l) for a, b in out]
    return out


def check_local(e, closed):
    h = (1, 2, 4, 3, 6, 7, 5)
    assert sorted(h) == list(range(1, 8)) and all(reduce(xor, map(h.__getitem__, f)) == 0
                                                 for f in FACES[:7])

    def read(i, s):
        return reduce(xor, (h[j] for j in V if i != j and s & bit(i, j)), 0) & 3

    sources = defaultdict(list)
    for x in range(128):
        b = sum(bit(i, j) for i, j in EDGES if ((x >> i) ^ (x >> j)) & 1)
        sources[b].append(x)
    zstar = sum(bit(0, i) for i in range(1, 7))
    cases = defaultdict(set)
    bad = []
    for s in closed:
        diff = read(0, s) ^ read(1, s)
        r = int(bool(s & bit(1, 2))) ^ int(bool(s & bit(0, 2))) ^ int(bool(s & bit(0, 1)))
        v = int(bool(s & bit(1, 4))) ^ int(bool(s & bit(0, 4))) ^ int(bool(s & bit(0, 1)))
        cases[s & zstar].add(diff)
        if (not diff) != (s in sources) or diff != r + 2*v:
            bad.append(s)

    def valid_lift(b, xx):
        y = mask(i for i in V if i and b & bit(0, i))
        return len(xx) == 2 and set(xx) == {y, y ^ 127}

    ok = all(valid_lift(b, xx) for b, xx in sources.items())
    e.observe("stars", len(closed) == 256 and len(cases) == 64 and
              all(len(d) == 4 for d in cases.values()) and not bad and ok and len(sources) == 64,
              evidence=dict(closed=len(closed), representatives=len(sources), lifts=ok,
                            differences=sorted(Counter(map(len, cases.values())).items()), bad=bad[:4]))
    e.observe("one", any(all((s in sources) == (((read(0, s) ^ read(1, s)) & m) == 0)
                             for s in closed) for m in (1, 2)),
              evidence=[sum(bool((read(0, s) ^ read(1, s)) & m) for s in closed) for m in (1, 2)])
    # 两端独立选择同一类局部输入。按实际闭字查每一格能否拼出、判决是否唯一。
    stars = [u*(bit(0, 2) | bit(0, 6)) ^ v*bit(0, 4) for u, v in product(range(2), repeat=2)]
    others = [u*(bit(1, 2) | bit(1, 6)) ^ v*bit(1, 4) for u, v in product(range(2), repeat=2)]
    one_star = sum(bit(1, i) for i in V if i != 1)
    table = [[sorted(s in sources for s in closed if s & zstar == a and s & one_star == b)
              for b in others] for a in stars]
    e.observe("cross", all(t == [i == j] for i, row in enumerate(table) for j, t in enumerate(row)),
              evidence=table)


def works(indices, lines):
    triple = indices if len(indices) == 3 else set(V) - indices
    return len(triple) == 3 and triple not in lines


def nullity(columns):
    basis = {}
    for x in columns:
        while x:
            k = x.bit_length()
            if k not in basis:
                basis[k] = x
                break
            x ^= basis[k]
    return len(columns) - len(basis)


def check_periods(e, cols, short, n):
    # 输入基向量为第 t 期一条棱发令。每一列都按实际版本的可见地址拼接。
    views = defaultdict(list)
    for t in range(n):
        for p, l in cols:
            z = legs = eight = saved = 0
            for k in range(n):
                if k >= t:
                    z |= p << (14*k)
                    if k < n-1:
                        saved |= (p & mask(SEVEN)) << (14*k)
                if k == t:
                    legs |= l << (42*k)
                    eight |= (l & short) << (42*k)
            final = z >> (14*(n-1))
            views["末态"].append(final)
            views["末态及合腿"].append(final | (l << 14))
            views["末态及逐期腿"].append(final | (legs << 14))
            views["末态及逐期八腿"].append(final | (eight << 14))
            views["逐期面"].append(z)
            views["逐期面及逐期八腿"].append(z | (eight << (14*n)))
            views["末态及逐期腿及中间七面"].append(final | (legs << 14) | (saved << (14+42*n)))
    observed = {name: nullity(v) for name, v in views.items()}
    target = {"末态": 21*n-13, "末态及合腿": 21*(n-1), "末态及逐期腿": 7*(n-1),
              "末态及逐期八腿": 13*(n-1), "逐期面": 8*n, "逐期面及逐期八腿": 0,
              "末态及逐期腿及中间七面": 0}
    e.observe("versions", observed == target, key=n, evidence=observed)


def check_transfer(e):
    cols = [column(*edge) for edge in EDGES]
    short = mask(LEGS.index(t) for t in EIGHT)
    closed, invisible = [], {}
    low, high = all_sums(cols[:10]), all_sums(cols[10:])
    for j, (p, l) in enumerate(high):
        for i, (q, k) in enumerate(low):
            if p == q:
                closed.append((j << 10) | i)
            if l == k:
                invisible[(j << 10) | i] = p ^ q
    check_local(e, closed)
    nshort = sum(not ((low[s & 1023][1] ^ high[s >> 10][1]) & short) for s in closed)
    e.observe("joint", len(invisible) == len(set(invisible.values())) == 128 and nshort == 1,
              evidence=dict(kerL=len(invisible), P_on_kerL=len(set(invisible.values())),
                            joint_eight_kernel=nshort))
    star = sum(bit(0, i) for i in range(1, 7))
    ps, ls = low[star & 1023]
    pt, lt = high[star >> 10]
    e.observe("late", ps == pt and ls == lt,
              evidence=dict(z=ps ^ pt, weight=(ls ^ lt).bit_count()))
    e.observe("full", invisible.get((1 << 21)-1) == (1 << 14)-1,
              evidence=dict(all_pulse_face_mask=invisible.get((1 << 21)-1, -1)))
    off = [(0, 1), (1, 2), (2, 4), (5, 0), (1, 5), (2, 6), (3, 0), (4, 1)]
    seed = ((1 << 21)-1) ^ sum(bit(*edge) for edge in off)
    e.observe("seed", invisible.get(seed) == mask((0, 2, 3, 10, 11, 13)),
              evidence=dict(excluded=off, source=seed, image=invisible.get(seed, -1)))

    def distinct(selection):
        choice = mask(selection)
        return len({p & choice for p in invisible.values()})

    e.observe("direct", distinct(SEVEN) == 128, evidence=dict(indices=SEVEN, size=distinct(SEVEN)))
    paired = {(p & 1, (p ^ (p >> 7)) & 63) for p in invisible.values()}
    e.observe("paired", len(paired) == 128, evidence=dict(size=len(paired)))
    six = Counter(distinct(x) for x in combinations(range(14), 6))
    e.observe("six", max(six) == 128, evidence=dict(histogram=sorted(six.items())))
    codes = [{0}, {0}]
    for n, f in enumerate(FACES):
        c = codes[n // 7]
        c.update({u ^ mask(f) for u in c})
    predicted = {a + (b << 7) for a, b in product(codes[1], codes[0])
                 if (a.bit_count() + b.bit_count()) % 2 == 0}
    e.observe("image", set(invisible.values()) == predicted,
              evidence=dict(images=len(predicted), families=[sorted(c) for c in codes]))
    counts, bad = Counter(), []
    for x in combinations(range(14), 7):
        a = {i for i in x if i < 7}
        b = {i-7 for i in x if i >= 7}
        size = distinct(x)
        counts[len(a), size] += 1
        if (size == 128) != (works(a, FACES[7:]) and works(b, FACES[:7])):
            bad.append(x)
    # 实测只看各选法的投影像数。预测只用两族各七条线及选取数。
    actual_total = sum(counts.values())
    actual_usable = sum(n for (_, size), n in counts.items() if size == len(invisible))
    predicted_total = comb(14, 7)
    predicted_usable = 2 * (comb(7, 3)-7)**2
    e.observe("split", not bad and actual_total == predicted_total and actual_usable == predicted_usable,
              evidence=dict(actual_total=actual_total, actual_usable=actual_usable,
                            predicted_total=predicted_total, predicted_usable=predicted_usable,
                            by_A_count_and_image_size=sorted(counts.items()), bad=bad[:4]))
    # 保持 P 不变，只移去 L 的限制。列支撑的所有异或给出可达面增量。
    all_faces = {0}
    for p, _ in cols:
        all_faces.update({x ^ p for x in all_faces})
    families = (range(7), range(7, 14))
    restricted = [distinct(f) for f in families]
    unrestricted = [len({x & mask(f) for x in all_faces}) for f in families]
    e.observe("family", restricted == [16, 16] and unrestricted == [128, 128],
              evidence=dict(on_P_ker_L=restricted, on_im_P=unrestricted))
    wrong = (*SEVEN[:-1], 10)
    missed = [(s, p) for s, p in invisible.items() if s and not p & mask(wrong)]
    witness = [([f"{i}{j}" for i, j in EDGES if s & bit(i, j)],
                [k for k in range(14) if p >> k & 1]) for s, p in missed]
    e.observe("wrongline", distinct(wrong) == len(invisible),
              evidence=dict(selection=wrong, size=distinct(wrong), missed=witness))
    e.observe("lost_pair", len(missed) == 1 and missed[0][1] == mask((9, 11, 12, 13))
              and bool(missed[0][1] & mask(SEVEN)), evidence=dict(missed=witness))
    for n in range(1, 5):
        check_periods(e, cols, short, n)


def main():
    with Experiment(__file__, goal="核两点单向读数与七址逐期逆读的单步条件",
                    scope="模七 013、023 两套平移，全部 2^21 棱字，128 顶点字，六面及七面子集，N=1..4",
                    method="先走 01 并仿射换标，分两半作直积逐字测核，枚举顶点字及面投影，整段列消元") as e:
        e.register("stars", "闭字按点 0 的六棱分 64 组，每组四类；截两位与直接两棱判别相同，解互补")
        e.register("one", "上述两位只取任一位即有一种可判全体闭字", expect=False)
        e.register("cross", "两处各四个星输入可交叉，16 格各一闭字且恰对角相容")
        e.register("joint", "全腿核 128 字且 P 在其上单射，指定八腿与 P 联合核只有零")
        e.register("late", "点 0 旁六棱同发与静止的面和实腿读数均相同", expect=False)
        e.register("full", "全棱发令在全腿核内且逐面全翻")
        e.register("seed", "指定八棱的补字在全腿核内，两族面支撑为 023 和 346")
        e.register("direct", "直接取 A 前四、B 前三，区分全腿核内 128 字")
        e.register("paired", "六个同平移号的面和及 A₀ 区分全腿核内 128 字")
        e.register("six", "十四面中存在六个原面位区分全腿核内 128 字", expect=False)
        e.register("image", "P(ker L) 恰为 A 取 023 线码、B 取 013 线码的同奇偶字对")
        e.register("split", "七面投影单射恰须 4+3，四址的补与三址各非对族线，总数和可用数符合组合式")
        e.register("family", "仅取一族在 P(ker L) 上有十六种读数，在全部可达面增量上有一百二十八种")
        e.register("wrongline", "B₂ 改取 B₃ 后仍可分清全腿核内各字", expect=False)
        e.register("lost_pair", "换面后唯一与零同读的非零指令只翻 B₂,B₄,B₅,B₆，原七面可辨")
        e.register("versions", "七种读权的整段核维数符合逐期推导", keys=range(1, 5))
        check_transfer(e)
    return e.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
