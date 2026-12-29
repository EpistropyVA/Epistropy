"""一个五四面体剖分的四路交付。用 python -X utf8 脚本/系统论/frame_delivery.py。
首剖后四子体逐面传框至闭包，另验三棱换号。前四轮由坐标求活动父体，
逐轮穷举分批，逐批检查几何与模二历史链。删、重、错派作反例。
只验这一剖分与这些有限实例。首剖共用与逐棱换号已有推导，非盲测。
"""
from collections import Counter, deque
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Experiment


def opposite(face, cell):
    vertex, = cell - face
    return vertex


def side(pos, face, vertex):
    a, b, c = (pos[i] for i in sorted(face))
    u, v, w = [tuple(y-x for x, y in zip(a, z)) for z in (b, c, pos[vertex])]
    return sum(u[i]*(v[i-2]*w[i-1]-v[i-1]*w[i-2]) for i in range(3))


def frame_walk(pos, cells, start):
    # 到达胞、四个位置的去向。最后一步的起点另存，允许重访。
    source = (start, tuple(sorted(cells[start])))
    todo = deque([source])
    reached = {source}
    incoming = {i: set() for i in cells if i != start}
    sides = set()
    while todo:
        i, old = todo.popleft()
        for j in cells.keys() - {i}:
            face = cells[i] & cells[j]
            x, y = (opposite(face, cells[k]) for k in (i, j))
            if side(pos, face, x) * side(pos, face, y) < 0:
                sides.add((i, j))
            new = tuple(y if t == x else t for t in old)
            if j == start:
                incoming[i].add(new)
            if (j, new) not in reached:
                reached.add((j, new))
                todo.append((j, new))
    fixed, = set.intersection(*map(set, cells.values()))
    expected = {order for order in permutations(cells[start])
                if order[source[1].index(fixed)] == fixed}
    return (len(sides) == 12 and len(reached) == 24 and
            all(orders == expected for orders in incoming.values())), [
                len(sides), len(reached), sorted(map(len, incoming.values()))]


def sign_test():
    # 对任意局部棱号，直接从每个有向面向其三个棱读出边界系数。
    edges = list(combinations(range(3), 2))
    rows = list(product((-1, 1), repeat=3))
    def incidence(h):
        face = (0, 1, 2) if prod(h) == 1 else (0, 2, 1)
        walk = set(zip(face, face[1:] + face[:1]))
        directed = [edge if s == 1 else edge[::-1] for edge, s in zip(edges, h)]
        return [1 if edge in walk else -1 for edge in directed]
    ok = 0
    for h, g in product(rows, repeat=2):
        tau = [x*y for x, y in zip(h, g)]
        ok += [x*t for x, t in zip(incidence(h), tau)] == [x*prod(tau) for x in incidence(g)]
    return ok, len({tuple(incidence(h)) for h in rows if prod(h) == 1})


def boundary(s):
    return {s - {v} for v in s}


def kernel(cells):
    # 模二最高次边界列消元，列消至零者计入核。
    pivots = {}
    for s in cells:
        col = boundary(s)
        while col:
            lead = max(col, key=sorted)
            if lead not in pivots:
                pivots[lead] = col
                break
            col ^= pivots[lead]
    return len(cells)-len(pivots)


def batches(remaining):
    if not remaining:
        yield ()
    for k in range(1, len(remaining)+1):
        for head in combinations(remaining, k):
            for tail in batches(remaining-set(head)):
                yield (head,) + tail


def requests(pos, active, faces):
    parents = []
    for f in faces:
        pair = [s for s in active if f < s]
        u, v = [side(pos, f, opposite(f, s)) for s in pair]
        if u*v >= 0 or max(abs(u), abs(v)) != 2*min(abs(u), abs(v)):
            raise ValueError("两侧不符远近条件")
        parents.append(pair[int(abs(v) > abs(u))])
    return parents


def replay(pos, old, parents, steps, plan):
    x, r, y = old
    for group in plan:
        for s in group:
            if s not in x:
                raise ValueError("重复或已退役")
            packet = steps[s]
            children = boundary(packet)-{s}
            x = x-{s} | children
            r = r | children
            y = y | {packet}
        # 每个工作批次独立核对体积、三圈与四链核。
        vol = sum(abs(side(pos, f-{min(f)}, min(f))) for f in x)
        if (vol != 6 or kernel(x) or kernel(r) != len(y) or kernel(y)
                or set().union(*(boundary(t) for t in y)) - r):
            raise ValueError("局部合验失败")
    return (x, r, y), all(s not in x for s in parents)


def main():
    with Experiment(__file__, goal="交付的框号、父体、批史能否用较短的记录替代",
                    scope="单位立方体，首剖四子体，三棱独立换号，同步四路前四轮的逐轮分批",
                    method="传框闭包，坐标行列式，按非空首批递归，模二边界列消元") as e:
        e.register("frame", "起框固定后每条末跨均有六种返回框，十二条有向接口都异侧", keys=range(4))
        e.register("chain", "两边三棱号任取，转号后删顶相容")
        e.register("face", "面号唯一决定三棱上的边界系数", expect=False)
        e.register("round", "初始同父异顶，第三轮异父同顶，各轮分批同终态且计数合式", keys=range(1, 5))
        e.register("omit", "第二轮少剖一个仍能由几何和链验收推出四路齐备", expect=False)
        e.register("repeat", "首轮按路剖四次均命中现役父体", expect=False)
        e.register("wrong", "第三轮按对顶合并仍能逐路正确派发", expect=False)
        ok, count = sign_test()
        e.observe("chain", ok == 64, evidence=ok)
        e.observe("face", count == 1, evidence={"正面号所容边界": count})

        pos = {i: tuple(Q((i >> j) & 1) for j in range(3)) for i in range(8)}
        center = frozenset(i for i in pos if i.bit_count() % 2)
        faces = [center-{i} for i in sorted(center)]
        x = {center} | {frozenset([i]+[i ^ d for d in (1, 2, 4)]) for i in pos.keys()-center}
        state = x, x, set()
        for n in range(1, 5):
            parents = requests(pos, state[0], faces)
            tips = [opposite(f, s) for f, s in zip(faces, parents)]
            steps = {}
            for s in sorted(set(parents), key=sorted):
                z = len(pos)
                pos[z] = tuple(sum(u)/4 for u in zip(*(pos[i] for i in s)))
                steps[s] = s | {z}
            if n == 1:
                packet, = steps.values()
                cells = {i: packet-{v} for i, v in enumerate(sorted(center))}
                for i in cells:
                    good, counts = frame_walk(pos, cells, i)
                    e.observe("frame", good, key=i, evidence=counts)
                try:
                    replay(pos, state, parents, steps, (parents,))
                    repeated = True
                except ValueError as err:
                    if str(err) != "重复或已退役":
                        raise
                    repeated = False
                e.observe("repeat", repeated, evidence=[sorted(s) for s in parents])
            if n == 2:
                partial, full = replay(pos, state, parents, steps, (parents[:3],))
                e.observe("omit", full, evidence={"已替换": len(partial[2])-len(state[2]),
                          "未剖": [sorted(s) for s in partial[0] & set(parents)]})
            if n == 3:
                by_tip = dict(zip(tips, parents))
                e.observe("wrong", all(f < by_tip[t] for f, t in zip(faces, tips)),
                          evidence={"对顶": tips, "父体": [sorted(s) for s in parents]})
            hist = Counter()
            outputs = set()
            for plan in batches(set(steps)):
                new, full = replay(pos, state, parents, steps, plan)
                if not full:
                    raise ValueError("四路缺交")
                hist[len(plan)] += 1
                outputs.add(tuple(map(frozenset, new)))
            state, = outputs
            actual = [len(steps), len(set(tips)), len(state[2])]
            expected = [1 if n == 1 else 4, 1 if n == 3 else 4, 4*n-3]
            dist = [hist[k] for k in range(1, 5)]
            e.observe("round", actual == expected and dist == ([1,0,0,0] if n == 1 else [1,14,36,24]),
                      key=n, evidence={"本轮父体、对顶、累计实际替换": actual,
                      "按批数分档": dist, "终态种数": len(outputs)})
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
