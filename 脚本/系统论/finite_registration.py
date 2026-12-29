"""五个有限系统的登记复算。运行 python -X utf8 脚本/系统论/finite_registration.py

已知预期，非盲。仅用下列定义重建有限对象，不读取旧脚本或结果。
模二向量用整数位集，八面体的轴端数保留整数重数。
"""
from collections import Counter, defaultdict
from functools import reduce
from itertools import combinations, pairwise, permutations, product
from operator import xor
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from experiment import Experiment


def rank(vectors):
    """𝔽₂ 消元。"""
    pivots = {}
    for v in vectors:
        while v:
            k = v.bit_length()
            if k not in pivots:
                pivots[k] = v
                break
            v ^= pivots[k]
    return len(pivots)


def sums(columns):
    """按选取字的数值顺序返回全部子集和，保留重数。"""
    out = [0]
    for col in columns:
        out += [s ^ col for s in out]
    return out


def mask(items, index):
    return reduce(xor, (1 << index[x] for x in items), 0)


def parity(word):
    return word.bit_count() % 2


def fano(e):
    # 000 缺席。三个位的次序从高到低，重量二者取两基点的弦中点。
    def point(b, x):
        return tuple((1 - 2 * bool(b & i)) *
                     (int(not (x & i)) if x.bit_count() == 2 else 1 - 2 * bool(x & i))
                     for i in (4, 2, 1))

    lines = [(x, y, z) for x, y, z in combinations(range(1, 8), 3) if x ^ y ^ z == 0]
    copies = [{tuple(sorted(point(b, x) for x in line)) for line in lines} for b in range(8)]
    faces = sorted(set.union(*copies))
    vertices = set().union(*faces)
    edges = sorted({edge for f in faces for edge in combinations(f, 2)})
    # 共线三点仍给出三条抽象边。用中点等式统计这里的退化面。
    flat = sum(all(a + c == 2*b for a, b, c in zip(*f)) for f in faces)
    face_id = {f: i for i, f in enumerate(faces)}
    edge_id = {d: i for i, d in enumerate(edges)}
    copies_as_words = [mask(c, face_id) for c in copies]  # B 的列
    boundary = [mask(combinations(f, 2), edge_id) for f in faces]
    rows = [mask((f for f in faces if set(d).issubset(f)), face_id) for d in edges]
    counts = [len(vertices), len(edges), len(faces), flat]
    ranks = [rank(boundary), rank(rows)]
    e.observe("F", counts == [14, 72, 32, 12] and ranks == [31, 31] and
              all(len(c) == 7 for c in copies),
              evidence={"点棱面及其中退化面": counts, "各份面数": list(map(len, copies)),
                        "边界列秩与行秩": ranks})
    gram = [[parity(c & d) for d in copies_as_words] for c in copies_as_words]
    e.observe("G", all(v == (i == j) for i, row in enumerate(gram) for j, v in enumerate(row)),
              evidence={"BᵀB": gram})

    # 独立枚举整份选取。先合成面链，再逐面求边界，不从秩推出像数。
    chains = sums(copies_as_words)
    images = [reduce(xor, (d for j, d in enumerate(boundary) if (z >> j) & 1), 0)
              for z in chains]
    fibres = Counter(Counter(images).values())
    e.observe("C", len(set(chains)) == 256 and fibres == {2: 128},
              evidence={"面链数": len(set(chains)), "边界数": len(set(images)),
                        "原像大小→边界数": {str(k): v for k, v in fibres.items()}})
    for b, c in enumerate(copies_as_words):
        r = rank(rows + [c])
        n = len({(d, parity(c & z)) for d, z in zip(images, chains)})
        e.observe("L", r == 32 and n == 256, key=b,
                  evidence={"追加一行后的秩": r, "整份选取可辨数": n})
    for label, v in [("全体面", (1 << len(faces)) - 1), ("各份之和", reduce(xor, copies_as_words))]:
        r = rank(rows + [v])
        n = len({(d, parity(v & z)) for d, z in zip(images, chains)})
        e.observe("T", r == 31 and n == 128, key=label,
                  evidence={"行重": v.bit_count(), "增广秩": r, "整份选取可辨数": n})


def templates():
    # 四标号各占一位，0 位为 A。枚举全体偶字中的无序三元组，检验张成。
    even = {x for x in range(16) if not parity(x)}
    return [b for b in combinations(sorted(even), 3) if set(sums(b)) == even]


def overlap_edges(points, axes, common):
    # 两根轴自由，第三根固定。逐个角作起点构造方脸，核其顶点集。
    for p in points:
        for a, b in combinations(axes, 2):
            if {p, p ^ a, p ^ b, p ^ a ^ b} == common:
                return {(x, y) for x, y in combinations(sorted(common), 2) if x ^ y in axes}
    return set()


def windows(e):
    bases = templates()
    left = {x for x in range(16) if parity(x)}
    right = {x << 1 for x in left}
    common = left & right
    out = {b: overlap_edges(left, b, common) for b in bases}
    inc = {b: overlap_edges(right, [x << 1 for x in b], common) for b in bases}
    pairs = {(a, b) for a, b in product(bases, repeat=2) if len(out[a]) == 4 and out[a] == inc[b]}
    same = sorted(a for a, b in pairs if a == b)
    e.observe("W", (len(left), len(common), len(bases), len(pairs)) == (8, 4, 28, 48)
              and same == [(3, 6, 12)],
              evidence={"窗点": sorted(left), "公共点": sorted(common), "标架数": len(bases),
                        "有序对总数": len(bases)**2, "兼容对": len(pairs),
                        "自相容模板（A、B、C、D 各占 1、2、4、8）": same})
    # 平移保持兼容关系。仅剪去含不兼容相邻对的前缀，遍历全部合法串。
    paths = [(a,) for a in bases]
    for _ in range(4):
        paths = [p + (b,) for p in paths for b in bases if (p[-1], b) in pairs]
    choices = [sorted({p[i] for p in paths}) for i in range(5)]
    sizes = list(map(len, choices))
    e.observe("W5", len(paths) == 64 and sizes == [8, 2, 1, 2, 8],
              evidence={"五窗串数": len(paths), "各位候选数": sizes, "各位模板": choices})


def orbit(simplex):
    return {tuple(sorted((x + i) % 7 for x in simplex)) for i in range(7)}


def torus(e):
    old = orbit((0, 1, 3)) | orbit((0, 2, 3))
    new = orbit((0, 1, 2)) | {(0, 1, 4)}
    cells = sorted(orbit((0, 1, 2, 3)))
    ids = {f: i for i, f in enumerate(sorted(old | new))}
    columns = [mask(combinations(t, 3), ids) for t in cells]
    new_bits = [1 << ids[f] for f in sorted(new)]
    projection = reduce(xor, new_bits)
    restricted = [d & projection for d in columns]
    dims = [len(old), len(new), len(ids), len(cells)]
    ranks = [rank(columns), rank(restricted), rank(columns + new_bits)]
    e.observe("D", dims == [14, 8, 22, 7] and ranks == [7, 6, 15],
              evidence={"旧面、新面、全址、体": dims, "全址、投到新面、全址加自由字之秩": ranks})
    # 独立记录全选与空选在投影中的碰撞。
    full = sums(columns)
    projs = [v & projection for v in full]
    e.observe("P", len(set(projs)) == len(projs),
              evidence={"投影像数": len(set(projs)), "体选取数": len(projs),
                        "空选、全选投影": [projs[0], projs[-1]], "全选在全址的面数": full[-1].bit_count()})
    reads = Counter(d ^ z for d, z in product(full, sums(new_bits)))
    e.observe("J", len(reads) == 32768 and max(reads.values()) == 1,
              evidence={"组合数": sum(reads.values()), "全址像数": len(reads), "最大原像": max(reads.values())})


def scans(e):
    # 先遍历八角排列，按起、终点分组。下一轮只依赖上一轮的终点。
    ends = [Counter() for _ in range(8)]
    for route in permutations(range(8)):
        if all((x ^ y).bit_count() == 1 for x, y in pairwise(route)):
            ends[route[0]][route[-1]] += 1
    for start, row in enumerate(ends):
        e.observe("Q", sum(row.values()) == 18 and {start ^ v for v in row} == {1, 2, 4, 7},
                  key=start, evidence={"终点→满路数": {str(v): n for v, n in row.items()}})
    # 0 起步，其余七点各作一次轮末。每条终点序只计一次。
    histories = [(0,) + p for p in permutations(range(1, 8))
                 if all(y in ends[x] for x, y in pairwise((0,) + p))]
    deltas = {x ^ y for h in histories for x, y in pairwise(h)}
    e.observe("Q7", len(histories) == 144 and deltas == {1, 2, 4, 7},
              evidence={"七轮终点序数": len(histories), "逐轮起终异或的值域": sorted(deltas)})


def octahedron(e):
    # 面 x 取第 i 轴的第 xᵢ 端。先按地址重量的奇偶各计六个整数，再逐端合并。
    totals = defaultdict(list)
    splits = set()
    for z in range(256):
        counts = [[0]*6 for _ in range(2)]
        selected = [x for x in range(8) if (z >> x) & 1]
        for x in selected:
            for i in range(3):
                counts[parity(x)][2*i + ((x >> i) & 1)] += 1
        totals[tuple(map(sum, zip(*counts)))].append(selected)
        splits.add(tuple(map(tuple, counts)))
    witness = next(((v, zs[:2]) for v, zs in totals.items() if len(zs) > 1), None)
    e.observe("O", len(totals) == 153 and len(splits) == 256,
              evidence={"选取数": sum(map(len, totals.values())), "合计像数": len(totals),
                        "分计像数": len(splits), "相同合计与两种面集": witness})


def main():
    with Experiment(__file__, goal="复算五种有限登记，已知预期，非盲",
                    scope="W³ 仅刚性 FANO，连续五个四标号窗，指定七点扩张，Q₃ 七轮终点序，八面体二值选面",
                    method="逐点构造，𝔽₂ 位消元与子集和枚举，标架兼容搜索，排列全扫，轴端整数计数") as e:
        e.register("F", "八份各七面，去重后 14 点 72 棱 32 面（含 12 退化面），模二边界秩 31")
        e.register("G", "面×份归属矩阵满足 BᵀB=I（模二）")
        e.register("C", "整份选取给 256 条面链，128 种边界各有两个原像")
        e.register("L", "增添任一份的面奇偶后秩 32，整份选取全辨", keys=range(8))
        e.register("T", "增添总奇偶后秩仍为 31，整份选取只辨 128 种", keys=["全体面", "各份之和"])
        e.register("W", "每窗 8 点，公共 4 点。28² 对中 48 对兼容，同模板仅 AB、BC、CD")
        e.register("W5", "只要求相邻窗兼容时有 64 串，各位候选数为 8、2、1、2、8")
        e.register("D", "十四旧面、八新面、七体。体边界全址秩 7，投到新面秩 6，全址加自由新面秩 15")
        e.register("P", "只看新增面上的体边界就能辨别所有体选取", expect=False)
        e.register("J", "体边界与自由新面字在全址相加后 32768 对全辨")
        e.register("Q", "每个起点有 18 条满路，起终异或取值 1、2、4、7", keys=range(8))
        e.register("Q7", "0 起七轮共有 144 条终点序，逐轮起终异或取值 1、2、4、7")
        e.register("O", "256 个面集的六轴端整数合计有 153 种，按地址奇偶分计有 256 种")
        fano(e)
        windows(e)
        torus(e)
        scans(e)
        octahedron(e)
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
