"""局部交验与旧证复用。已知旧读数复算，不作盲测。Python 3.11+，NumPy。

仓库根运行 python -X utf8 -B 脚本/系统论/replay_local_history.py
加 --samples 则另比样本 A、A3 的全部具名无向胞。无此选项仍作
同一组合模型的重建与变异试验。只取旧数据，不调用旧验算程序。
"""
import argparse
from collections import Counter
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from experiment import Experiment


def rank2(m):
    """模二行消元。"""
    a = m % 2
    r = 0
    for j in range(a.shape[1]):
        rows = np.flatnonzero(a[r:, j]) + r
        if len(rows):
            a[[r, rows[0]]] = a[[rows[0], r]]
            a[rows[1:]] ^= a[r]
            r += 1
    return r


def incidence(lo, hi):
    a = np.array([[set(x) <= set(y) for y in hi] for x in lo], dtype=int)
    return a.reshape((len(lo), len(hi)))


def bits(n):
    return np.array(list(product(range(2), repeat=n)), dtype=int)


def square(e):
    # 四点按周界编号。两层各保留全方形。直接由胞的顶点包含关系列出边界。
    K = [(x,) for x in range(4)] + [(x, (x+1) % 4) for x in range(4)] + [(0, 1, 2, 3)]
    freq = Counter()
    minima, count = Counter(), 0
    for take in bits(9):
        L = [c for c, keep in zip(K, take) if keep]
        if any(set(x) <= set(y) and x not in L for y in L for x in K):
            continue
        passed = []
        for c in K:
            base = [x for x in K if set(x) <= set(c)]
            cells = [tuple(v+t for v in x) for x in base for t in (0, 4)]
            cells += [x + tuple(v+4 for v in x) for x in base if x in L]
            group = [[x for x in cells if len(x) == 2**j] for j in range(4)]
            ranks = [1] + [rank2(incidence(lo, hi)) for lo, hi in zip(group, group[1:])] + [0]
            beta = [len(g)-ranks[j]-ranks[j+1] for j, g in enumerate(group)]
            count += 1
            passed.append(not any(beta))
            if set(base)-set(L) == {c}:
                assert beta == [int(2**j == len(c)) for j in range(4)]
                minima[len(c)] += 1
        freq[len(L), passed[-1], all(passed)] += 1
    totals = [sum(freq.values()), sum(n for (_, p, _), n in freq.items() if p),
              sum(n for (_, _, p), n in freq.items() if p)]
    e.observe("SQUARE", totals == [48, 17, 1] and count == 432 and set(minima) == {1, 2, 4},
              evidence=dict(totals=totals, slices=count, minimal_missing_by_vertices=dict(minima),
                            size_whole_local_count=[[*k, v] for k, v in sorted(freq.items())]))
    e.observe("WHOLE", totals[1] == totals[2], evidence={"漏接且整体通过": totals[1]-totals[2]})


RIM = (1, 3, 2, 6, 4, 5)


def ring(vs):
    return [tuple(sorted(x)) for x in zip(vs, vs[1:]+vs[:1])]


def disks(e):
    # 按实收胞列关联矩阵。前六列为旧盘，后六列为新盘。
    edges = ring(RIM)
    faces = [(p, *t) for p in (0, 7) for t in edges]
    spokes = [tuple(sorted((p, x))) for p in (0, 7) for x in RIM]
    d = incidence(edges+spokes, faces)
    j = np.array([1]*6 + [0]*12)
    d1 = incidence([(x,) for x in range(8)], edges+spokes)
    assert not np.any(d1 @ d % 2) and rank2(d1) == 7 and rank2(d) == 11
    words = bits(6)
    first = np.column_stack((1-words, words))
    left, right = (first @ d.T) % 2, ((1-first) @ d.T) % 2
    assert np.array_equal(left, right) and not np.any((left @ d1.T) % 2)
    good = words[np.all(left == j, axis=1)]
    n = [len(words), len(good), int((good[:, -1] == 0).sum())]
    witness = [t for t, v in zip(edges+spokes, left[1] ^ j) if v]
    profile = Counter((left ^ j).sum(axis=1).tolist())
    e.observe("DISKS", n == [64, 2, 1] and profile == {0:2, 4:30, 8:30, 12:2}
              and good.tolist() == [[0]*6, [1]*6],
              evidence={"指派计数": n, "多余棱数到指派数": dict(profile)})
    e.observe("CLOSED", len(good) == len(words), evidence={"000007 的多余棱": witness})
    # 折去极点名。六条旧径与六条新径逐一同影。
    folded = np.column_stack((left[:, :6], left[:, 6:12] ^ left[:, 12:]))
    passed = int(np.all(folded == j[:12], axis=1).sum())
    e.observe("FOLD", passed == len(good), evidence={"折后过": passed, "原界过": len(good)})

    # 先搜全壳上的二链，再限到旧盘，与固定新侧下 D²=0 的解比较。
    full = bits(12)
    fill = full[np.all(full @ d.T % 2 == j, axis=1)]
    old = fill[np.all(fill[:, 6:] == 0, axis=1)]
    joined = np.column_stack((words, np.ones_like(words)))
    ok = joined[np.all(joined @ d.T % 2 == 0, axis=1)]
    qd = d[12:, 6:]
    quotient_ok = int(np.all(joined[:, 6:] @ qd.T % 2 == 0, axis=1).sum())
    e.observe("OLD", len(fill) == 2 and len(old) == 1 and ok.tolist() == [[1]*12],
              evidence={"全壳填 J": fill.tolist(), "旧盘填 J": old.tolist(), "三胞合法实界": ok.tolist()})
    e.observe("LIFT", quotient_ok == len(ok),
              evidence={"只验商中三胞的二次界": quotient_ok, "验实际二次界": len(ok),
                        "只交新盘余下的棱": [x for x, b in zip(edges+spokes, joined[0] @ d.T % 2) if b]})


def glue(e):
    # 取两条定端弧，以实端点消去核验。单棱取其长度为 1 的弧。
    old = ring(RIM)
    edge_d = incidence([(x,) for x in RIM], old)
    by_pair = {}
    for u, v in combinations(RIM, 2):
        lo, hi = RIM.index(u), RIM.index(v)
        part = np.array([int(lo <= i < hi) for i in range(6)])
        arcs = np.array([part, 1-part])
        assert np.all((arcs @ edge_d.T) % 2 == [int(x in (u, v)) for x in RIM])
        by_pair[tuple(sorted((u, v)))] = arcs
    loose, accepted, rel = 0, [], Counter()
    for pi in permutations(RIM):
        options = np.array([by_pair[x] for x in ring(pi)])
        spoke_ends = incidence([(x,) for x in RIM], ring(pi)).T
        closes = np.all(options @ edge_d.T % 2 == spoke_ends[:, None, :], axis=2)
        if np.all(np.any(closes, axis=1)):
            loose += 1
        if not np.all(np.any(closes & (options.sum(axis=2) == 1), axis=1)):
            continue
        accepted.append(pi)
        # 从实收盘取边界，去旧行和旧列。
        new_edges = [(x, 7) for x in RIM]
        new_faces = [(*x, 7) for x in ring(pi)]
        d1 = incidence([(7,)], new_edges)
        d2 = incidence(new_edges, new_faces)
        assert not np.any(d1 @ d2 % 2)
        for k in range(3):
            d3 = np.ones((len(new_faces), k), dtype=int)
            assert not np.any(d2 @ d3 % 2)
            r, s, t = map(rank2, (d1, d2, d3))
            rel[k, r, s, t, 1-r, 6-r-s, 6-s-t, k-t] += 1
    fixed = [p for p in accepted if {p[0], p[-1]} == {1, 5}]
    ordered = [p for p in fixed if p[0] == 1]
    e.observe("GLUE", [loose, len(accepted), len(fixed), len(ordered)] == [720, 12, 2, 1],
              evidence=dict(any_chain=loose, single=accepted, fixed=fixed, ordered=ordered))
    e.observe("REL", rel == {(0,1,5,0,0,0,1,0):12, (1,1,5,1,0,0,0,0):12,
                             (2,1,5,1,0,0,0,1):12},
              evidence={"三胞数、三秩、四级同调、双射数": [[*k, v] for k,v in sorted(rel.items())]})


def closure(top):
    return {x for n in range(len(top)+1) for x in combinations(sorted(top), n)}


def boundary(basis):
    # 含空面。定向按顶号递增，以整数矩阵核实负号。
    at = {s:i for i,s in enumerate(basis)}
    d = np.zeros((len(at), len(at)), dtype=int)
    for col, x in enumerate(basis):
        for i in range(len(x)):
            d[at[x[:i]+x[i+1:]], col] = (-1)**i
    assert not np.any(d @ d)
    return d


def cone(basis, p):
    at = {s:i for i,s in enumerate(basis)}
    h = np.zeros((len(at), len(at)), dtype=int)
    for col, x in enumerate(basis):
        if p not in x:
            h[at[tuple(sorted((*x,p)))], col] = (-1)**sum(v < p for v in x)
    return h


def history(order):
    basis = sorted(closure("abcp") | closure("abcq"))
    h = cone(basis, "a")
    details = []
    for p, z in order:
        old = len(basis)
        fresh = sorted(closure("abc"+p+z)-set(basis))
        basis += fresh
        d = boundary(basis)
        a, b = d[:old, old:], d[old:, old:]
        k = cone(fresh, p)
        ident = np.eye(len(fresh), dtype=int)
        assert not np.any(b @ k + k @ b - ident) and not np.any(k @ k)
        # 丢接缝、加接缝、反号三种并排试验。实算残差的非零列。
        g = np.zeros_like(d)
        g[:old, :old], g[old:, old:] = h, k
        correction = h @ a @ k
        defects = []
        for sign in (0, 1, -1):
            g[:old, old:] = sign * correction
            err = d @ g + g @ d - np.eye(len(d), dtype=int)
            defects.append([int(np.any(y, axis=0).sum()) for y in (err % 2, err)])
        # 另一式从顶点映射独立列出 ρ，重复顶点作零。
        rho = np.zeros((old, len(fresh)), dtype=int)
        for j,x in enumerate(fresh):
            if p not in x:
                y = tuple(sorted(p if v == z else v for v in x))
                rho[basis.index(y), j] = (-1)**sum(p < v < z for v in x)
        assert np.array_equal(g[:old, old:], h @ rho)
        assert not np.any(g @ g) and np.array_equal(g[:old, :old],h)
        details.append([old, len(fresh), *defects])
        h = g
    perm = [basis.index(x) for x in sorted(basis)]
    return sorted(basis), h[np.ix_(perm, perm)], details


def hist_checks(e):
    basis, h, details = history([("p","u"), ("q","v")])
    other, alt, _ = history([("q","v"), ("p","u")])
    e.observe("MIX", details == [[n, 16, [12,12], [0,12], [0,0]] for n in (24,40)],
              evidence={"旧基数、新基数、略去／反号／正用的失败列数（模二、整数）":details})
    e.observe("ORDER", basis != other or not np.array_equal(h, alt),
              evidence={"两个次序": ["+-","-+"], "同名基":len(basis), "不同矩阵元":int((h!=alt).sum())})
    first = closure("abcp") | closure("abcq") | closure("abcpu")
    sk = {x for x in first if len(x) <= 4}
    summary = []
    for all_old, keep in ((False,True),(False,False),(True,False),(True,True)):
        delta = {x+("v",) for x in sk} if all_old else closure("abcqv")
        cells = sorted((first if keep else sk) | delta)
        d = boundary(cells)
        groups = [[i for i,x in enumerate(cells) if len(x) == j] for j in range(6)]
        ranks = [rank2(d[:,g]) for g in groups]+[0]
        beta = [len(g)-ranks[i]-ranks[i+1] for i,g in enumerate(groups)]
        assert ranks[0] == 0 and all(b >= 0 for b in beta)
        summary.append([len(groups[4]),len(groups[5]),beta])
    e.observe("FOUR", summary == [[10,2,[0]*6], [10,1,[0,0,0,0,1,0]], [19,6,[0]*6],
                                   [19,7,[0,0,0,0,0,1]]],
              evidence={"保留只接、撤去只接、撤去全接、保留全接（三胞、四胞、约化−1到4级）":summary})


# A 模型。按每根棱的早晚关系生成无向体，逆读取同含相邻外角的体。
V = range(8)
BITS = (1, 2, 4)
EDGES = [(a, b) for a,b in combinations(V, 2) if a ^ b in BITS]
FACES = sorted(tuple(x for x in V if x & i == k) for i in BITS for k in (0,i))


def names():
    # 沿旧样种子 77，只重建坐标到点号的表。旧样额外洗牌不影响无向记录。
    corners = {r:[tuple(-r if b&i else r for i in BITS) for b in V] for r in (1,2,4)}
    axial = {r:{f:tuple(sum(corners[r][b][j] for b in f)//4 for j in range(3))
                for f in FACES} for r in (2,4)}
    center = (0,0,0)
    pts = sorted({center}.union(*corners.values(), *(x.values() for x in axial.values())))
    addr = dict(zip(pts, Random(77).sample(range(10**6,10**7),len(pts))))
    axes = {r:{f:addr[x] for f,x in d.items()} for r,d in axial.items()}
    labels = {r:tuple(map(addr.get,v)) for r,v in corners.items()}
    assert len(pts) == 37 and not set(addr.values()).intersection(range(14))
    return addr[center], labels, axes


def model(path, center, labels, axes):
    u, p, q = [labels[r] for r in (1,2,4)]
    cells = set()
    for b in V:
        axis = [axes[2][f] for f in FACES if b in f]
        cells.update(frozenset((v,*axis)) for v in (center,u[b]))
    for c, d in EDGES:
        a,b = sorted((c,d),key=path.index)
        shared = [axes[2][f] for f in FACES if a in f and b in f]
        cells.update(frozenset((p[a], x, *shared)) for x in (u[a], u[b]))
        cells.update(frozenset((p[a],p[b],u[b],x)) for x in shared)
    for c, d in EDGES:
        a,b = sorted((c,d),key=(0,2,3,1,5,4,6,7).index)
        for f in FACES:
            if a in f and b in f:
                t = axes[4][f]
                cells.update(frozenset((p[a],p[b],t,v)) for v in (axes[2][f],q[a]))
                cells.add(frozenset((q[a],q[b],p[b],t)))
    return cells


def routes(cells, inner, outer):
    # 每根相邻对的哪端先到，由共含 P_a、P_b 的体中哪一个 U 仍出现判定。
    arrows = set()
    for a,b in EDGES:
        hits = [t for t in cells if {outer[a],outer[b]} <= t]
        assert hits
        later, = [w for w in (a,b) if any(inner[w] in t for t in hits)]
        arrows.add((b if later == a else a, later))
    return [p for p in permutations(V) if all((x,y) in arrows for x,y in zip(p,p[1:]))
            and all(p.index(a) < p.index(b) for a,b in arrows)]


def exposed(cells, face):
    return sorted(x for t in cells if face <= t for x in t-face)


def forecast(cells, u, axis, old):
    # 根据早邻一次性算完所有名单。执行时从当前累计体逐张复核第四顶。
    p = tuple(range(6,14))
    top = dict(zip(FACES,range(6)))
    out = [b^7 for b in old]
    planned, stale = {}, {}
    for i,x in enumerate(out):
        planned[x], stale[x] = set(), set()
        for y in V:
            if x ^ y not in BITS:
                continue
            for f,t in top.items():
                if x in f and y in f:
                    planned[x].add(frozenset((u[x],t,p[y] if y in out[:i] else u[y])))
                    stale[x].add(frozenset((u[x],t,u[y])))
    additions = set()
    for f,t in top.items():
        for a,b in EDGES:
            if a in f and b in f:
                base = frozenset((u[a],u[b],axis[f]))
                assert len(exposed(cells,base)) == 1
                additions.add(base | {t})
    actual = cells | additions
    assert all(len(exposed(actual,g)) == 1 for seq in stale.values() for g in seq)
    lost, sample = [], {}
    for i,x in enumerate(out):
        obsolete = {g for g in stale[x] if len(exposed(actual,g)) != 1}
        assert len(planned[x]) == 6 and obsolete == stale[x]-planned[x]
        assert all(len(exposed(actual,g)) == 2 for g in obsolete)
        lost.append(len(obsolete))
        if i == 1:
            sample = [(sorted(g),exposed(actual,g),p[x]) for g in sorted(obsolete,key=sorted)]
        assert all(len(exposed(actual,g)) == 1 for g in planned[x])
        actual |= {g | {p[x]} for g in planned[x]}
        assert all(len(exposed(actual,g)) == 2 for g in planned[x])
    assert len(additions) == 24 and len(actual-cells) == 72
    return actual, p, out, lost, sample


def a_case(e, inputs):
    center, labels, axes = names()
    built = model((0,1,3,2,6,4,5,7), center, labels, axes)
    old = built
    u = labels[4]
    if inputs:
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in inputs]
        stored = [{frozenset(t) for t in d["cells"]} for d in docs]
        old = stored[0]
    trail, = routes(old,labels[2],u)
    grown, new, path, misses, _ = forecast(old,u,axes[4],trail)
    assert routes(grown,u,new) == [tuple(path)]
    if inputs:
        checks = [len(k ^ ref) for k,ref in zip((built,grown),stored)]
        e.observe("A", checks == [0,0] and all(len(d["cells"]) == len(k)
                  and len(d["vertices"]) == len(set(d["vertices"]))
                  and set(d["vertices"]) == set().union(*k) and tuple(d["outer"]) == p
                  for k,p,d in zip((old,grown),(u,new),docs)),
                  evidence={"两份顶点数": [len(d["vertices"]) for d in docs], "胞对称差":checks})
    # 外层按 013 起读。A 的具名框只须互换低两位，同时重编号新申请的点。
    swap = tuple((x&4) + 2*(x&1) + ((x&2)//2) for x in V)
    v = tuple(u[x] for x in swap)
    axis = {tuple(sorted(swap[x] for x in f)):t for f,t in axes[4].items()}
    second = tuple(swap[x] for x in trail)
    alt, _, next_alt, changes, witness = forecast(old,v,axis,second)
    rename = {x+6:swap[x]+6 for x in V}
    rename.update({i:FACES.index(tuple(sorted(swap[x] for x in f))) for i,f in enumerate(FACES)})
    translated = {frozenset(rename.get(x,x) for x in t) for t in alt}
    e.observe("PRED", len(old)==136 and len(grown)==208 and grown == translated
              and misses == changes == [0,2,2,4,2,4,4,6],
              evidence={"具名": [trail,path], "013": [second,next_alt], "接入前失效面": changes,
                        "换名后胞对称差":len(grown ^ translated), "总胞":len(grown)})
    e.observe("STALE", not any(changes), evidence={"013框第二角旧面、已有第四顶、拟接":witness})
    bad = model(tuple(V),center,labels,axes) | (grown-old)
    # 在相同点名上替换第一期，第二期仍保持原样。仅查第三期八根径向链接。
    links = [{g for g in bad if {new[x],u[x]} <= g} ==
             {g for g in grown if {new[x],u[x]} <= g} for x in V]
    valid = routes(grown,labels[1],labels[2])
    invalid = routes(bad,labels[1],labels[2])
    assert all(links) and len(valid)==1 and routes(bad, labels[2], u)==[trail]
    e.observe("BAD", bool(invalid), evidence={"第一期原路":valid, "换为01234567后可能沿棱路":invalid,
              "同名旧体对称差":len(bad^grown), "第三期逐链接原样":links})


def main():
    if not __debug__:
        raise RuntimeError("需启用 assert，勿加 -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", action="store_true")
    v = SCRIPTS/"系统论/inputs"
    inputs = [v/"A.json", v/"A3.json"] if ap.parse_args().samples else []
    with Experiment(__file__, goal="逐闭胞、逐盘与含旧承诺的合验能否互代",
                    scope="标准方底、王冠单壳、两次替换、径向 A 一次接任与首期变异",
                    method="顶集包含矩阵、带符号的整链矩阵、沿棱重建与实面第四顶。旧读数已知。",
                    inputs=inputs) as e:
        e.register("SQUARE", "方底子复形、整体验收过、逐闭胞过分别为48、17、1")
        e.register("WHOLE", "整体过可代逐闭胞验收", expect=False)
        e.register("DISKS", "原界与定片使64个候选先余2再余1")
        e.register("CLOSED", "逐棱全收且合壳闭合即保证两组交原界", expect=False)
        e.register("FOLD", "并极后验界可判原盘合格", expect=False)
        e.register("OLD", "固定新侧时三胞二次界为零只容一个旧盘贡献")
        e.register("LIFT", "仅验商中的二次界足以确认旧接法", expect=False)
        e.register("GLUE", "环链、单棱、固定15、定端依次容许720、12、2、1个双射")
        e.register("REL", "12个合格换名取商后，0、1、2枚同界三胞分别余二圈、正合、余三圈")
        e.register("MIX", "略去跨项每步错12列，正用全合，反号仅整数能识别")
        e.register("ORDER", "只交具名末复形及该收缩能区分两侧先后", expect=False)
        e.register("FOUR", "两次替换的四种接法验得预期胞数和各级同调")
        if inputs:
            e.register("A", "按棱生成及预报接入与两份具名样件点号、胞集逐一相符")
        e.register("PRED", "两标架各预报48面，接前一侧接后两侧，互换标架后同交208体")
        e.register("STALE", "八角可一直沿用准备完毕时的接面许可", expect=False)
        e.register("BAD", "末层八链接仍合格可保证首期沿棱", expect=False)
        square(e)
        disks(e)
        glue(e)
        hist_checks(e)
        a_case(e, inputs)
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
