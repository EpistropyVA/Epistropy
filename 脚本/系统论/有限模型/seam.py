"""直排立方体的局部有向满扫。运行 python -X utf8 -B 脚本/系统论/有限模型/seam.py

预先固定的定义与检验边界（首次计算前）
 每胞有向哈密顿路，不指定起点，按给定地址合并公共面，顶点事件仅一次。
 A. 同序应等价于合并有向关系无环。再要一条全图棱路，则每个共面间隙
    至多一侧插入私有点。所有 144² 对与直接拓扑排序、整图 DFS 对照。
 B. 预期 04513267 与 846ab957 共面首尾同而次序不同。01326457 与
    89ba6457 可合验不可串走，改右路为 6457ba89 可串走。0132 仅接 6，
    0231 仅接 5，镜像后两侧可在共面仍空时先失去联合完备性。
 C. 一方向、确定性、固定长度、无误判、共知规则。按左路对全部右路的
    接受集求最少消息，另用共享面几何分型核计。分组数由枚举给出。
 D. 直排任意长度的相邻两两判据经过证明再推广，有限复核取 2、3 胞。
    无几何周期或跨期定时假设，分开偏序、分批时序、单条实体棱路。
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import pairwise, permutations, product
from math import comb, prod
from pathlib import Path
import sys

scripts = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(scripts), str(scripts / "王冠")]
from experiment import Experiment, read_result
import crown_scan as scan


def word(path):
    return "".join(format(v, "x") for v in path)


def path(text):
    return tuple(int(v, 16) for v in text)


def shift(p, n):
    return tuple(v + 4*n for v in p)


def edge(a, b):
    # 整图上按截面差和两横坐标距离计算。并非对全局点号直接异或。
    return abs(a//4 - b//4) + ((a ^ b) & 3).bit_count() == 1


def cut(p, layer):
    # 截面点在本面内记作 0..3。四个点把路分成五段，不含截面点。
    order, gaps = [], [0]
    for v in p:
        if v // 4 == layer:
            order.append(v % 4)
            gaps.append(0)
        else:
            gaps[-1] += 1
    return tuple(order), tuple(gaps)


def mask(gaps):
    return sum(1 << i for i, g in enumerate(gaps) if g)


def batches(m, n):
    # 两条链有 r 批分别并了左右一点，其余各批仅出一侧。
    return sum(comb(m+n-r, r)*comb(m+n-2*r, m-r) for r in range(min(m,n)+1))


def ways(left, right):
    a, x = left
    b, y = right
    if a != b:
        return 0, 0, 0
    return (prod(comb(i+j, i) for i,j in zip(x,y)),
            prod(batches(i,j) for i,j in zip(x,y)),
            int(not mask(x) & mask(y)))


def sort_count(a, b):
    # 从两条实际路的相邻有向棱合并先行条件。逐次取可用点或一批独立点。
    pred = [0]*12
    for p in (a,b):
        for x,y in pairwise(p):
            pred[y] |= 1 << x

    @lru_cache(None)
    def walk(rem):
        if not rem:
            return 1, 1
        usable = [1 << x for x in range(12) if (1 << x) & rem and not pred[x] & rem]
        if not usable:
            return 0, 0
        singles = [walk(rem ^ bit) for bit in usable]
        if len(usable) > 2:
            raise AssertionError("两条链覆盖不允许三点反链")
        together = walk(rem ^ sum(usable))[1] if len(usable) == 2 else 0
        return sum(x for x,y in singles), together + sum(y for x,y in singles)

    result = walk((1 << 12) - 1)
    walk.cache_clear()
    return result


def full_graph(n):
    # 独立从整条直排网格沿棱出发，直到走满后才按胞投影，逐条检查。
    vertices = range(4*(n+1))
    nbrs = {a: [b for b in vertices if edge(a,b)] for a in vertices}
    seen = set()
    history = []
    accepted = Counter()
    total = 0

    def visit(a):
        nonlocal total
        seen.add(a)
        history.append(a)
        if len(history) == len(vertices):
            total += 1
            parts = tuple(tuple(v - 4*i for v in history if 4*i <= v < 4*i+8)
                          for i in range(n))
            if all(edge(x,y) for p in parts for x,y in pairwise(p)):
                accepted[parts] += 1
        else:
            for b in nbrs[a]:
                if b not in seen:
                    visit(b)
        history.pop()
        seen.remove(a)

    for v in vertices:
        visit(v)
    return total, accepted


def grouped(items, key):
    bins = defaultdict(list)
    for item in items:
        bins[key(item)].append(item)
    return bins


def layers(e):
    routes = sorted(p for v in range(8) for p in scan.paths((v,)) if len(p) == 8)
    test = {p for p in permutations(range(8)) if all(edge(x,y) for x,y in pairwise(p))}
    ext = {p: {q[len(p)] for q in test if q[:len(p)] == p}
           for p in (path("0132"), path("0231"))}
    e.observe("local", len(routes) == 144 and set(routes) == test and
              ext == {path("0132"):{6},path("0231"):{5}},
              evidence={"local_routes":len(routes),"next":{word(p):sorted(t) for p,t in ext.items()}})
    return routes


def analyse(e, routes):
    outgoing = {p:cut(p,1) for p in routes}
    incoming = {p:cut(p,0) for p in routes}
    pairs = {}
    err = []
    for a,b in product(routes, repeat=2):
        w = ways(outgoing[a], incoming[b])
        direct = sort_count(a, shift(b,1))
        if w[:2] != direct:
            err.append([word(a),word(shift(b,1)),w,direct])
        pairs[a,b] = w
    dag = {k for k,v in pairs.items() if v[0]}
    serial = {k for k,v in pairs.items() if v[2]}
    def sided(k):
        return [word(k[0]),word(shift(k[1],1))]
    e.observe("poset", not err and len(pairs) == 144**2 and 0 < len(serial) < len(dag) < len(pairs),
              evidence={"pairs":len(pairs), "agreed":len(dag), "edge_walk":len(serial),
                        "mismatch":err[:3], "mismatch_count":len(err),
                        "linear_orders":sum(x for x,y,z in pairs.values()),
                        "batches":sum(y for x,y,z in pairs.values()),
                        "linear_histogram":sorted(Counter(v[0] for v in pairs.values()).items()),
                        "batches_histogram":sorted(Counter(v[1] for v in pairs.values()).items())})
    # 最近一步的实际来源按所属胞分别保存。每条本地前驱链均可从终点追回。
    forks = Counter()
    reversible = 0
    for a,b in dag:
        links = []
        for p in (a, shift(b,1)):
            pred = {v:u for u,v in pairwise(p)}
            links.append(pred)
            x, recovered = p[-1], []
            while True:
                recovered.append(x)
                if x not in pred:
                    break
                x = pred[x]
            reversible += tuple(reversed(recovered)) == p
        forks[sum(links[0].get(x) != links[1].get(x) for x in range(4,8))] += 1
    e.observe("source", reversible == 2*len(dag) and max(forks)>0,
              evidence={"restored_local":reversible,"different_predecessors":sorted(forks.items())})
    samples = []
    for left, right in [("04513267","846ab957"),("04513267","8459ba67"),
                        ("01326457","89ba6457"),("01326457","6457ba89")]:
        k = path(left),shift(path(right),-1)
        samples.append([left,right,outgoing[k[0]],incoming[k[1]],pairs[k]])
    e.observe("witness", [s[-1] for s in samples][0] == (0,0,0)
              and samples[1][-1][0] > 0 and samples[2][-1] == (70,321,0)
              and samples[3][-1] == (1,1,1), evidence=samples)
    for tag, valid in [("poset",dag), ("path",serial)]:
        # 接口判定的信息下界：固定右路时，不同接受集的左路不可发同一个码。
        rows = {a:frozenset(b for b in routes if (a,b) in valid) for a in routes}
        profile = grouped(routes, rows.get)
        geom = {(order,mask(g) if tag == "path" else 0)
                for order,g in outgoing.values()}
        # 简化的几何编码：对实体路，截面若含对角跨越，则两侧必争同一空档。
        def symbol(a):
            order, gaps = outgoing[a]
            if tag == "poset":
                return order
            if not all(edge(u,v) for u,v in pairwise(order)):
                return ()
            return order, mask(gaps)
        classes = grouped(routes,symbol)
        too_fine = [a for a,b in product(routes,repeat=2)
                    if (rows[a] == rows[b]) != (symbol(a) == symbol(b))]
        costs = {}
        for view, key in [("none",lambda a:0),
                          ("ends",lambda a:outgoing[a][0][::3]),
                          ("order",lambda a:outgoing[a][0])]:
            blocks = grouped(routes,key)
            size = max(len({rows[a] for a in z}) for z in blocks.values())
            costs[view] = [size,(size-1).bit_length()]
        # 输出 profile 的两个方向可抽核任意证人。
        recover = max(len(z) for w,z in profile.items() if w)
        from_right = max(sum((a,b) in valid for a in routes) for b in routes)
        examples = sorted((word(a), len(rows[a]), outgoing[a]) for a in routes
                          if outgoing[a][0] == (0,1,3,2))
        e.observe("profiles", all(len({rows[a] for a in z})==1 for z in classes.values())
                  and costs["none"][0] == len(profile), key=tag,
                  evidence={"one_way":costs,"raw_geometry":len(geom),
                            "candidate_symbols":len(classes), "redundant_ordered_pairs":len(too_fine),
                            "rows_per_profile":sorted(Counter(map(len,profile.values())).items()),
                            "partners":sorted(Counter(map(len,rows.values())).items()),
                            "recover_after_positive_profile":recover,"recover_given_right":from_right,
                            "sample_order_0132":examples})
        # 以右路作为下一左路。记录集与完整网格路分别核查。
        counts = {a:1 for a in routes}
        chain_sizes = [sum(counts.values())]
        for _ in range(7):
            counts = {b:sum(counts[a] for a in routes if b in rows[a]) for b in routes}
            chain_sizes.append(sum(counts.values()))
        e.note("1 至 8 胞的局部路组数，按相邻相容矩阵计算",evidence=[tag,chain_sizes])
    return pairs


def prefixes(e,routes,pairs):
    # 左右两边已交付的共享点序列必须完全相同。这保证前缀是偏序的下闭集。
    # 由接受的完整路对向下取等共享前缀，再与候选集合相交逐项对比。
    views = []
    for side in (1,0):
        extend = defaultdict(set)
        for p in routes:
            for j in range(9):
                extend[p[:j]].add(p)
        by_order = grouped(extend,lambda t:cut(t,side)[0])
        views.append((extend,by_order))
    (l,lo),(r,ro) = views
    alive = set()
    for (a,b),(k,_,_) in pairs.items():
        if k:
            for i,j in product(range(9),repeat=2):
                if sum(v>=4 for v in a[:i]) == sum(v<4 for v in b[:j]):
                    alive.add((a[:i],b[:j]))
    seen = set()
    failby = Counter()
    first = None
    for shared,left in lo.items():
        for a,b in product(left,ro[shared]):
            x = {cut(h,1)[0] for h in l[a]}
            y = {cut(h,0)[0] for h in r[b]}
            if x & y:
                seen.add((a,b))
            else:
                n = len(a)+len(b)-len(shared)
                failby[n] += 1
                candidate = (n,word(a),word(shift(b,1)),sorted(x),sorted(y))
                if first is None or candidate < first:
                    first = candidate
    dead = path("0132"), shift(path("8ab9"),-1)
    good = path("0132"), shift(path("89ba"),-1)
    e.observe("prefix", alive == seen and dead not in seen and good in seen and bool(failby),
              evidence={"prefixes_per_cell_incl_empty":len(l),
                        "jointly_extendible":len(seen), "excluded":sum(failby.values()),
                        "excluded_by_unique_vertices":sorted(failby.items()),
                        "first_excluded":first,"mismatch":len(alive ^ seen)})


def main():
    with Experiment(__file__,goal="两胞合验、来源和实体路径的分界及直排复用",
                    scope="等向直排，面点同址，任意起点，各胞有向哈密顿路，额外路径限制另计",
                    method="局部 DFS 与全排列，关系排序与空档计数，整数消息分类，整图 DFS 核路径",
                    inputs=[scan.__file__]) as e:
        e.register("local","局部有向路 144，0132 仅接 6、0231 仅接 5")
        e.register("poset","同共面序等价无环，交错与分批计数逐对等于有向图递推，串走更强")
        e.register("source","逐胞前驱可逆，存在共面点两侧前驱有别")
        e.register("witness","相同面首尾可有异序，共序未必串走，最多插 4+4")
        e.register("profiles","几何消息足以识别每份接受集，以行分型给最少码数",keys=["poset","path"])
        e.register("prefix","共面已交付一致时，后续截面词集相交恰能合完，空面亦可失败")
        e.register("direct","整图沿棱满扫反投影，与相邻判据选出的路组完全一致且各唯一",keys=[2,3])
        routes = layers(e)
        pairs = analyse(e,routes)
        prefixes(e,routes,pairs)
        actual = {k for k,v in pairs.items() if v[2]}
        for n in (2,3):
            if n == 3:
                actual = {p+(q,) for p in actual for q in routes if pairs[p[-1],q][2]}
            total, check = full_graph(n)
            only_dfs = set(check) - actual
            only_rule = actual - set(check)
            e.observe("direct", not only_dfs and not only_rule and max(check.values())==1, key=n,
                      evidence={"global_all":total,"retaining_local_paths":sum(check.values()),
                                "accepted_tuples":len(actual),"multiplicity":sorted(Counter(check.values()).items()),
                                "only_dfs":len(only_dfs),"only_rule":len(only_rule)})
    receipt = read_result(e.path,run_id=e.run_id,sha256=e.sha256)
    print("回读",receipt["summary"])
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
