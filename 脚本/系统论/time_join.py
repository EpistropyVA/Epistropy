"""有限前缀 T_n * R_m。p_t 编作 t=1..n，b_j 编作 -j，0<=j<m。

在仓库根运行 python -X utf8 -B 脚本/系统论/time_join.py
完整历史为无标签的关联结构加一条指定的赤道棱和一个入口。
选路另用经线子图，链取模二。三种遗忘操作各列，外壳不保留末端编号。
"""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Experiment


def ring(m):
    return [frozenset((-j, -((j+1) % m))) for j in range(m)]


def closure(facets):
    return {frozenset(s) for f in facets for k in range(len(f)+1)
            for s in combinations(f, k)}


def slab(m, s, t):
    # s=t 时退为一个盘。m=3 时也不加入赤道三角形。
    return closure(e | {s, t} for e in ring(m))


def grow(m):
    x = slab(m, 1, 1)
    yield x
    for t in range(1, 8):
        x = x | slab(m, t, t+1)
        yield x


def join(path, equator):
    # 由两因子的各阶单形直接生成，可接收任意顶点名。
    points = set().union(*equator)
    a = [frozenset()] + [frozenset([v]) for v in path]
    a += [frozenset(pair) for pair in zip(path, path[1:])]
    b = [frozenset()] + [frozenset([v]) for v in points] + list(equator)
    return {s | t for s, t in product(a, b)}


def rename(x, mapping):
    return {frozenset(mapping.get(v, v) for v in f) for f in x}


def counts(x):
    sizes = Counter(map(len, x))
    return [sizes[k] for k in range(1, 5)]


def facets_of(f):
    return [f - {v} for v in sorted(f)]


def boundary(chain):
    return {f for f, c in Counter(g for s in chain for g in facets_of(s)).items() if c % 2}


def exterior(x):
    d = max(map(len, x))
    inc = Counter(g for f in x if len(f) == d for g in facets_of(f))
    return closure(g for g, c in inc.items() if c == 1), Counter(inc.values())


def rank_z(cols):
    # 先用已有列消元。每个新主元都是 ±1，所得阶数即一个幺模子式的阶数。
    # 不能取得单位主元时中止，不能只凭有理秩断言整数正合。
    basis = {}
    for source in cols:
        col = source.copy()
        for pivot, vector in basis.items():
            a = col.get(pivot, 0)
            if a:
                for i, b in vector.items():
                    col[i] = col.get(i, 0) - a*b
        if any(col.values()):
            p = next((i for i, a in col.items() if abs(a) == 1), None)
            if p is None:
                raise ArithmeticError("本次消元未取得单位主元")
            basis[p] = {i: a*col[p] for i, a in col.items() if a}
    return len(basis)


def rank_mod2(rows, cells):
    # 直接从包含关系重建列，用位运算独立求模二秩。
    basis = {}
    for f in cells:
        c = sum(1 << i for i, g in enumerate(rows) if g < f)
        while c:
            p = c.bit_length()
            if p not in basis:
                basis[p] = c
                break
            c ^= basis[p]
    return len(basis)


def homology(x):
    levels = [sorted((s for s in x if len(s) == k), key=sorted) for k in range(5)]
    ranks, previous = [], {}
    for rows, cells in zip(levels, levels[1:]):
        d = {f: {g: (-1)**i for i, g in enumerate(facets_of(f))} for f in cells}
        for col in d.values():
            twice = Counter()
            for g, a in col.items():
                for h, b in previous.get(g, {}).items():
                    twice[h] += a*b
            if any(twice.values()):
                raise ArithmeticError("增广边界平方非零")
        r = rank_z(d.values())
        if r != rank_mod2(rows, cells):
            raise ArithmeticError("模二秩与整数单位主元数不符")
        ranks.append(r)
        previous = d
    left, right = [0]+ranks, ranks+[0]
    return ranks, [len(level)-a-b for level, a, b in zip(levels, left, right)]


def link(x, edge):
    return {f-edge for f in x if edge <= f}


def paths(lk):
    # 无方向、无时间标签，分别尝试所有可作入口的顶点。
    verts = set().union(*lk)
    if not verts or max(map(len, lk)) > 2:
        return {}
    adj = {v: set() for v in verts}
    for f in lk:
        if len(f) == 2:
            s, t = f
            adj[s].add(t)
            adj[t].add(s)
    if any(len(a) > 2 for a in adj.values()):
        return {}
    ans = {}
    for v in verts:
        if len(adj[v]) > 1:
            continue
        seq = [v]
        while len(nxt := adj[seq[-1]] - set(seq)) == 1:
            seq.append(next(iter(nxt)))
        if len(seq) == len(verts):
            ans[v] = seq
    return ans


def recover(e, x, m, n, past):
    # 打乱正负号与编号。解码器只看链接，取回顶点序后再核对全体前缀。
    labels = {v: (v*13+7) % 19 for v in range(1-m, n+1)}
    masked = rename(x, labels)
    history = [rename(y, labels) for y in past]
    true = [labels[t] for t in range(1, n+1)]
    expected = {true[0]: true, true[-1]: true[::-1]}
    for j, edge in enumerate(ring(m)):
        lk = link(masked, frozenset(labels[v] for v in edge))
        decoded = paths(lk)
        seq = decoded.get(labels[1], [])
        eq = {f for f in masked if len(f) == 2 and f.isdisjoint(seq)}
        wrong = [k for k, target in enumerate(history, 1) if join(seq[:k], eq) != target]
        e.observe("link", decoded == expected and not wrong, key=(m, n, j),
                  evidence={"入口数": len(decoded), "链接 f": counts(lk)[:2], "错层": wrong})


def check_prefix(e, m, n, x, past):
    # f 多项式（含空面）为 (1+n z+(n-1)z²)(1+m z+m z²)。
    prediction = [n+m, n-1+m+n*m, (2*n-1)*m, (n-1)*m]
    ranks, h = homology(x)
    e.observe("chain", counts(x) == prediction and h == [0]*5, key=(m, n),
              evidence={"f": counts(x), "增广秩 d0..d3": ranks, "H(-1..3)": h})
    shell, inc = exterior(x)
    target = closure(ring(m)) if n == 1 else slab(m, 1, 1) | slab(m, n, n)
    want = {1: m, 2: m} if n == 1 else {1: 2*m, 2: (2*n-3)*m}
    e.observe("shell", shell == target and inc == want, key=(m, n),
              evidence={"外界 f": counts(shell), "按关联数计余维一单形": sorted(inc.items())})
    recover(e, x, m, n, past)
    if n == 1:
        return
    triangles = {f for f in shell if len(f) == 3}
    pieces = [{f for f in triangles if edge <= f} for edge in ring(m)]
    meridians = [boundary(pair) for pair in pieces]
    ok = all(len(pair) == 2 for pair in pieces) and set.union(*pieces) == triangles
    ok &= all(quad == route(1, edge) ^ route(n, edge)
              for quad, edge in zip(meridians, ring(m)))
    e.observe("coarse", ok, key=(m, n),
              evidence={"外界三角形": len(triangles), "合并后四边面": sum(len(z) == 4 for z in meridians)})
    recent = slab(m, n-1, n)
    disk = slab(m, n-1, n-1)
    intersection = past[-2] & recent
    prev = slab(m, max(1, n-2), n-1)
    ok = all(y < x for y in past[:-1]) and intersection == disk == prev & recent
    e.observe("glue", ok, key=(m, n),
              evidence={"旧前缀数": n-1, "新块与旧史交 f": counts(intersection)})
    only_ends = rename(shell, {n: 2})
    e.observe("forget", only_ends == exterior(past[1])[0], key=(m, n),
              evidence={"末端统一称 2 后与两层壳的对称差": len(only_ends ^ exterior(past[1])[0])})


def route(t, edge):
    return {frozenset((t, v)) for v in edge}


def wall(t, edge):
    return {edge | {t}, edge | {t+1}}


def check_routes(e, m, x):
    eq = ring(m)
    for j, f in enumerate(eq):
        for a, b in combinations(range(1, 9), 2):
            w, union = set(), set()
            for t in range(a, b):
                w ^= wall(t, f)
                union |= wall(t, f)
            s, z = route(a, f), route(b, f)
            d = boundary(w)
            ok = union <= x and d == s ^ z and len(d) == 4
            ok &= boundary(s) == boundary(z) == {frozenset([v]) for v in f}
            e.observe("wall", ok, key=(m, j, a, b), evidence=[len(w), len(d)])
            if b-a > 1:
                # 首轮误用并集，此处保留该误算，避免回归。
                e.observe("union", boundary(union) == s ^ z, key=(m, j, a, b),
                          evidence={"误用并集后边界棱数": len(boundary(union))})
            for step in (-1, 1):
                aligned = set()
                for t in range(a, b):
                    delta = step*(t-a)
                    projected = wall(t, eq[(j+delta) % m])
                    inverse = {-i: -((i-delta) % m) for i in range(m)}
                    aligned ^= rename(projected, inverse)
                e.observe("align", boundary(aligned) == s ^ z, key=(m, j, a, b, step),
                          evidence={"对齐后首末之外的残棱数": len(boundary(aligned) ^ s ^ z)})
        for step, t in product((-1, 1), range(1, 8)):
            shift = {-i: -((i+step) % m) for i in range(m)} | {t: t+1}
            nxt = eq[(j+step) % m]
            s = rename(route(t, f), shift)
            ok = s == route(t+1, nxt) and s <= x
            e.observe("shift", ok, key=(m, j, t, step), evidence=[j, (j+step) % m])
            if t < 7:
                d = boundary(wall(t, f) ^ wall(t+1, nxt))
                middle = d ^ route(t, f) ^ route(t+2, nxt)
                e.observe("drift", len(middle) == 2, key=(m, j, t, step),
                          evidence={"未对齐的残棱数": len(middle)})


def controls(e, m, past):
    x = past[5]
    eq = ring(m)
    cycle = x | slab(m, 6, 1)
    ranks, h = homology(cycle)
    shell, inc = exterior(cycle)
    ok = h == [0, 0, 0, 0, 1] and not shell and set(inc) == {2}
    ok &= all(not paths(link(cycle, edge)) for edge in eq)
    e.observe("cycle", ok, key=m, evidence={"增广秩": ranks, "H(-1..3)": h})
    # 只删一个顶维单形，保留其全部真面。其余赤道棱的链接会漏报。
    for t, j in product(range(1, 6), range(m)):
        broken = x - {eq[j] | {t, t+1}}
        _, h = homology(broken)
        rejects = [i for i, edge in enumerate(eq) if not paths(link(broken, edge))]
        e.observe("hole", rejects == [j] and h == [0, 0, 0, 1, 0], key=(m, t, j),
                  evidence={"失效链接": rejects, "H(-1..3)": h})
    for n in range(3, 9):
        for t in range(2, n):
            gap = {f for f in past[n-1] if t not in f}
            _, h = homology(gap)
            linked = [link(gap, edge) for edge in eq]
            bad = sum(not paths(lk) for lk in linked)
            # 顶点删除后的诱导子复形，两条路径分支，可含孤点。
            components = [counts(lk)[0] - counts(lk)[1] for lk in linked]
            ok = h == [0, 0, 0, 1, 0] and bad == m and set(components) == {2}
            rewired = gap | slab(m, t-1, t+1)
            compressed = rename(rewired, {v: v-1 for v in range(t+1, n+1)})
            diff = len(compressed ^ past[n-2])
            e.observe("gap", ok and diff == 0, key=(m, n, t),
                      evidence={"断链数": bad, "H(-1..3)": h, "重接重编号后对称差": diff})


def main():
    ms = (3, 9)
    sizes = list(product(ms, range(1, 9)))
    grown = [(m, n) for m, n in sizes if n > 1]
    turns = [(m, j, t, step) for m in ms for j in range(m)
             for t, step in product(range(1, 8), (-1, 1))]
    with Experiment(__file__, goal="在指定单纯联接上检验时序回读、接合与经线选路",
                    scope="m=3,9，n=1..8。时点从1起。闭圈和删四面体取 n=6。",
                    method="生成元取面闭包，整数单位主元和模二关联矩阵，链接遍历，模二链相加") as e:
        e.register("cycle", "时间改成六边圈，外界空，链接非路径，约化同调仅 H3 为秩一", keys=ms)
        e.register("hole", "只删一四面体，恰一赤道棱链接失效，约化同调仅 H2 为秩一",
                   keys=[(m, t, j) for m in ms for t in range(1, 6) for j in range(m)])
        e.register("gap", "删任一内点后链接两段，约化 H2 秩一，重接后等于短一层",
                   keys=[(m, n, t) for m, n in sizes for t in range(2, n)])
        e.register("chain", "胞数与联接计数相符，增广链在整数及模二上正合", keys=sizes)
        e.register("shell", "初盘界为赤道，后续外界为首末盘，余维一关联数符合预期", keys=sizes)
        e.register("coarse", "外界按赤道棱配对，合并后得 m 个四边面", keys=grown)
        e.register("glue", "全保留早先前缀，新块与旧史、相邻两块交于同一盘", keys=grown)
        e.register("forget", "只留外界且末端编号抹去，同 m 的外界与 n=2 相同", keys=grown)
        e.register("link", "每条赤道棱的链接得路径，入口定朝向，由剩余顶点间的棱恢复赤道和全部前缀",
                   keys=[(m, n, j) for m, n in sizes for j in range(m)])
        intervals = [(m, j, a, b) for m in ms for j in range(m)
                     for a, b in combinations(range(1, 9), 2)]
        e.register("wall", "固定扇区，任意步段所选三角形之和的模二边界只留首末经线路",
                   keys=intervals)
        e.register("union", "多步时普通并集仍只留首末经线路（首轮错例复验）",
                   keys=[k for k in intervals if k[3]-k[2] > 1], expect=False)
        e.register("align", "扇区逐步旋转，逐项逆旋回首扇区后模二边界只留首末经线路",
                   keys=[(*k, step) for k in intervals for step in (-1, 1)])
        e.register("shift", "经线选路与时点加一、赤道同步平移正负一相容", keys=turns)
        e.register("drift", "未对齐扇区直接累加连续两步，中层留两棱",
                   keys=[k for k in turns if k[2] < 7])
        for m in ms:
            past = list(grow(m))
            controls(e, m, past)
            for n, x in enumerate(past, 1):
                check_prefix(e, m, n, x, past[:n])
            check_routes(e, m, past[-1])
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
