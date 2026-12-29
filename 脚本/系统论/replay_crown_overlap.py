"""六圈补角、两胞交叠、固定公共面的换端。运行 python -B -X utf8 脚本/系统论/replay_crown_overlap.py

预期已知，按局部定义重算。标号 i 的三坐标按位权 1、2、4 读，故 1=100。
W³ 坐标只读刚性 FANO。
换端只核坐标，不测签发、调度和跨期身份。
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Experiment


def add(*vs):
    return tuple(map(sum, zip(*vs)))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def mul(t, a):
    return tuple(t * x for x in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def edge(a, b):
    return tuple(sorted((a, b)))


def show(v):
    return ",".join(map(str, v))


def digits(ids):
    return "".join(map(str, ids))


V = [tuple(int(bool(i & j)) for j in (1, 2, 4)) for i in range(8)]
D = [mul(s, V[j]) for s in (-1, 1) for j in (1, 2, 4)]
SIGNS = list(product((-1, 1), repeat=3))
FACES = {axis + str(b): [i for i, v in enumerate(V) if v[j] == b]
         for j, axis in enumerate("xyz") for b in range(2)}


def complete(r):
    return [sub(add(r[i-1], r[(i+1) % 6]), r[i]) for i in range(6)]


def alternating(m):
    return len(set(m[::2])) == len(set(m[1::2])) == 1


def loops(e):
    # 独立从无限格原点走，再与单位立方体的有序无重复六元组相交核。
    words = Counter()
    for d in product(D, repeat=6):
        if add(*d) != V[0] or any(dot(d[i-1], d[i]) for i in range(6)):
            continue
        r = [V[0]]
        for step in d[:-1]:
            r.append(add(r[-1], step))
        if len(set(r)) == 6:
            lo = tuple(map(min, zip(*r)))
            words[tuple(sub(x, lo) for x in r)] += 1

    direct = {r for r in permutations(V, 6)
              if all(sub(r[i], r[i-1]) in D for i in range(6))}
    # 最小顶点起步，首邻小于末邻。保留轴及正负方向，不商立方体对称。
    reps = sorted(r for r in direct if r[0] == min(r) and r[1] < r[-1])
    e.observe("L", words == Counter(direct) and len(direct) == 192 and len(reps) == 16,
              evidence={"格中起点固定的步串": sum(words.values()), "Q3有起点有方向": len(direct),
                        "去起点方向": len(reps), "归一超出Q3": sum(any(x not in V for x in r) for r in words)})
    records = {}
    correct = True
    kept = 0
    for r in reps:
        m = complete(r)
        a, b = set(V) - set(r)
        opposite = add(a, b) == V[7]
        ok = alternating(m)
        kept += ok
        correct &= (ok == opposite) and (not ok or set(m) == {a, b})
        records[digits(map(V.index, r))] = digits(map(V.index, m))
    e.observe("C", correct and kept == 4, evidence={"隔一恒同": kept, "环→第四角": records})
    box = [tuple(a*b for a, b in zip(V[i], (1, 2, 3))) for i in (1, 3, 2, 6, 4, 5)]
    steps = [sub(x, box[i-1]) for i, x in enumerate(box)]
    valid = alternating(complete(box)) and all(dot(x, steps[i-1]) == 0 for i, x in enumerate(steps))
    lengths = [dot(x, x) for x in steps]
    e.observe("B", not valid or len(set(lengths)) == 1,
              evidence={"直角且交替": valid, "步长平方": lengths, "第四角": complete(box)})


def fano(center, c):
    # 各份从三个基标号出发。两基的异或标号坐在二者弦中点，7 在缺席点对径。
    points, edges, faces = set(), set(), set()
    for sigma in SIGNS:
        pos = {i: tuple(-s if b else s for s, b in zip(sigma, V[i])) for i in (1, 2, 4, 7)}
        for i, j in combinations((1, 2, 4), 2):
            pos[i ^ j] = mul(F(1, 2), add(pos[i], pos[j]))
        # 将交叠胞各轴同乘 c，旧心成为 000，偏移心成为 111。
        pos = {i: tuple(x*s for x, s in zip(add(center, v), c)) for i, v in pos.items()}
        points.update(pos.values())
        for i, j in combinations(pos, 2):
            tri = tuple(sorted((pos[i], pos[j], pos[i ^ j])))
            faces.add(tri)
            edges.update(combinations(tri, 2))
    return points, edges, faces


def clip(line):
    """按三条坐标不等式裁闭段。空交、孤点不保留。"""
    a, b = line
    d = sub(b, a)
    lo, hi = F(0), F(1)
    for x, dx in zip(a, d):
        if dx:
            l, h = sorted((F(-x, dx), F(1-x, dx)))
            lo, hi = max(lo, l), min(hi, h)
        elif not 0 <= x <= 1:
            return None
    if lo < hi:
        return edge(add(a, mul(lo, d)), add(a, mul(hi, d)))


def crossing(line1, line2):
    """投到任一不平行坐标面，求两线内部相交，回代第三坐标排除异面。"""
    a, b = line1
    c, d = line2
    u, v, w = sub(b, a), sub(c, d), sub(c, a)
    for i, j in combinations(range(3), 2):
        det = u[i]*v[j] - u[j]*v[i]
        if det:
            t = F(w[i]*v[j] - w[j]*v[i], det)
            s = F(u[i]*w[j] - u[j]*w[i], det)
            p = add(a, mul(t, u))
            if 0 < t < 1 and 0 < s < 1 and p == add(c, mul(s, sub(d, c))):
                return p
            return None


def induced(e, center, c, key):
    points, edges, faces = fano(center, c)
    inner = points.intersection(V)
    diagonals = {l for l in edges if set(l) <= inner}
    triangles = {digits(sorted(map(V.index, t))) for t in faces if set(t) <= inner}
    ids = digits(sorted(map(V.index, inner)))
    want = ("1247", {"124"}) if center == V[0] else ("0356", {"356"})
    counts = list(map(len, (points, edges, faces)))
    e.observe("I", counts == [14, 72, 32] and (ids, triangles) == want and len(diagonals) == 6,
              key=key, evidence={"整胞点棱面": counts, "交内点": ids, "诱导面": sorted(triangles),
                                 "诱导棱": sorted(digits(sorted(map(V.index, l))) for l in diagonals)})
    extra = set()
    wall = set()
    for line in edges - diagonals:
        part = clip(line)
        if part:
            if all(0 < x < 2 for x in add(*part)):
                extra.add(part)
            else:
                wall.add(part)
    e.observe("X", not extra, key=key,
              evidence={"外来棱在开胞有段": len(extra),
                        "开胞段的闭包": [[show(a), show(b)] for a, b in sorted(extra)],
                        "外来贴壳段": len(wall), "贴壳均重叠诱导棱": wall <= diagonals})
    return diagonals, extra


def overlap(e, c):
    old, ext0 = induced(e, V[0], c, (c, "旧"))
    new, ext1 = induced(e, c, c, (c, "偏移"))
    hits = Counter(p for l, m in combinations(sorted(ext0 | ext1), 2) if (p := crossing(l, m)))
    e.observe("Y", len(ext0) == len(ext1) == 6 and sorted(hits.values()) == [1]*6 + [3]*2,
              key=c, evidence={"整份外来棱开胞交点→棱对数": {show(p): n for p, n in hits.items()}})
    centers, edges, triangles = set(), set(), set()
    for name, face in FACES.items():
        pts = {V[i] for i in face}
        pair = [{l for l in lines if set(l) <= pts} for lines in (old, new)]
        a, b = [next(iter(s)) if len(s) == 1 else None for s in pair]
        p = crossing(a, b) if a and b else None
        e.observe("D", bool(p and add(*a) == add(*b) == mul(2, p) and set(a+b) == pts),
                  key=(c, name), evidence={"对角数": list(map(len, pair)), "内交点": show(p) if p else None})
        if p:
            centers.add(p)
            border = {edge(x, y) for x, y in combinations(pts, 2) if sub(x, y) in D}
            net = border | {edge(p, x) for x in a+b}
            edges.update(net)
            triangles.update(t for t in combinations(sorted(pts | {p}), 3)
                             if set(combinations(t, 2)) <= net)
    usage = Counter(l for t in triangles for l in combinations(t, 2))
    counts = [len(set(V) | centers), len(edges), len(triangles)]
    e.observe("S", counts == [14, 36, 24] and usage == Counter({l: 2 for l in edges}),
              key=c, evidence={"完整壳点棱面": counts, "每棱三角数": sorted(Counter(usage.values()).items())})


def rank(rows):
    basis = {}
    for row in rows:
        v = tuple(map(F, row))
        for j, x in enumerate(v):
            if not v[j]:
                continue
            if j not in basis:
                basis[j] = mul(1 / v[j], v)
                break
            v = sub(v, mul(v[j], basis[j]))
    return len(basis)


def entry(e):
    # 问每个坐标变量是否受迫。行向量列序 0..7，面按相对两角相加列式。
    eqs = {name: tuple(0 if i not in face else (-1)**i.bit_count() for i in range(8))
           for name, face in FACES.items()}
    target = (2, -1, -1, 0, -1, 0, 0, 1)
    good = []
    for k in range(7):
        for chosen in combinations(eqs, k):
            rows = [eqs[x] for x in chosen]
            if rank(rows) == rank(rows + [target]):
                good.append(chosen)
    least = min(map(len, good), default=None)
    minimal = [s for s in good if len(s) == least]
    e.observe("M", least == 3 and len(minimal) == 3 and ("x0", "y0", "z1") in minimal,
              evidence={"充分子集": good, "按面数计充分组数": sorted(Counter(map(len, good)).items())})
    # 变异只改远端，取 p=222，近端三面原样。
    mutant = V[:-1] + [mul(2, V[7])]
    def residual(row):
        return add(*(mul(t, x) for t, x in zip(row, mutant)))
    intact = [face for face, row in eqs.items() if residual(row) == V[0]]
    e.observe("T", not all(x in intact for x in ("x0", "y0", "z0")) or residual(target) == V[0],
              evidence={"变异远端": mutant[7], "满足面": intact, "入口残差": residual(target)})
    for endpoint in (0, 7):
        given = [tuple(int(i == j) for i in range(8)) for j in (1, 2, 4, endpoint)]
        rows = list(eqs.values())
        ranks = [rank(rows), rank(rows + [target]), rank(rows + given)]
        e.observe("A", ranks == [4, 4, 8], key=endpoint,
                  evidence={"六面秩、加入入口式的秩、给三单角及一端后的秩": ranks})


def update(e):
    # 同一公共面。先由实选四顶算重心，再验换端与近侧候选。
    a, b, c = (V[i] for i in (1, 2, 4))
    p, q = V[7], V[0]
    n = add(a, b, c)
    v = mul(F(1, 4), add(a, b, c, p))
    near = mul(F(1, 2), sub(n, q))
    e.observe("U", v == near and add(q, mul(2, v)) == n,
              evidence={"远侧": show(v), "近侧": show(near), "下期入口左项": show(add(q, mul(2, v)))})
    generators = [sub(x, v) for x in (a, b, c)]
    gram = [[dot(x, y) for y in generators] for x in generators]
    e.observe("G", all(gram[i][j] == 0 for i, j in combinations(range(3), 2)),
              evidence={"固定三角面从新近点起的Gram阵": [show(row) for row in gram]})
    corners = {add(v, *s) for k in range(4) for s in combinations(generators, k)}
    e.observe("R", set(V) <= corners,
              evidence={"按平行六面体补齐后旧角仍为角": sorted(V.index(x) for x in corners.intersection(V)),
                        "新增角": sorted(show(x) for x in corners.difference(V))})
    parent = (p, a, b, c)
    children = [(v, *t) for t in combinations(parent, 3)]
    in_use = {q, a, b, c}.union(*children)
    e.observe("K", set(parent) | {q} <= in_use and len(in_use) == 6,
              evidence={"实剖四子与留用体仍在用的旧点": sorted(V.index(x) for x in in_use.intersection(V))})


def main():
    with Experiment(__file__, goal="由局部复核六圈、交叠两胞与三维入口",
                    scope="三维单位SC有向标架；八个刚性平移；完整交叠壳；六面全部子集；固定T首步",
                    method="枚举六步与六点，逐份生成FANO，精确裁线求交，按行秩判蕴含，首步核坐标") as e:
        sides = list(product(SIGNS, ("旧", "偏移")))
        e.register("L", "格内与Q3六圈相同，192个带起点有向圈，去起点方向16个")
        e.register("C", "隔一补角恒同恰好删去对径两点，余4圈")
        e.register("B", "直角和隔一补角恒同已迫步长相同", expect=False)
        e.register("I", "交叠顶点诱导各六棱一面，旧1247与124，偏移0356与356", keys=sides)
        e.register("D", "逐脸两侧各一对角，内交且互相平分", keys=product(SIGNS, FACES))
        e.register("S", "补全六脸边界，两实段都保留且交点共名，最小壳14点36棱24面", keys=SIGNS)
        e.register("X", "整胞其余实棱不进入交叠开胞", keys=sides, expect=False)
        e.register("Y", "每侧6条外来段，两侧合计开胞中6个二重交点与2个三重交点", keys=SIGNS)
        e.register("M", "六面平分式中最少三面推出入口，最短取法3组")
        e.register("T", "近端三面也足以推出入口", expect=False)
        e.register("A", "六面蕴含入口，给三单角及任一端后坐标唯一", keys=(0, 7))
        e.register("U", "远侧重心与近侧候选一致，换端保入口")
        e.register("G", "固定T换端后重补三轴仍正交", expect=False)
        e.register("R", "固定T换端后重补八角仍含全部旧角", expect=False)
        e.register("K", "实际剖分保留两个根体的全部旧顶")
        loops(e)
        for c in SIGNS:
            overlap(e, c)
        entry(e)
        update(e)
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
