"""
which_stabilizers_have_no_static_figure.py

算什么：`Fano机制 ⟦锚:稳定子格主干⟧` 表中「阶 4（循环）与阶 7 只能用『运动』命名」——候选表未够到，还是对象／态射的真分界。
        静态图形 :＝ 点（7）· 线（7）· 旗（21）· 反旗（28）上的轨道染色（色有名、无序，不含任何方向数据）。
        H 有静态图形 ⟺ H ＝ Stab_G(H 的轨道染色)。H 真小于该稳定子 ⟹ H 钉住的超出静态关联。
辖域：G ＝ GL(3,2) 作用于 PG(2,2)；全部子群（两元生成闭包枚举）；15 个共轭类逐类判。
预注册（运行前写）：
  S0 子群 179 个、共轭类 15 个。FAIL 格：数目不符（枚举错，以下作废）。
  S1 无静态图形的类恰为三个循环群 C₃、C₄、C₇（钉住 ≥3 点的循环序，须 1D 方向）。
     FAIL 格：C₄ 或 C₇ 有静态图形（候选表未够到）· 有非循环类失败 · C₃ 有静态图形。
  S2（照报）失败类的静态闭包阶：预期 C₃→6（三角形）、C₄→8（D₈）、C₇→21（Singer 7:3）。
"""
import itertools

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "which_stabilizers_have_no_static_figure_results.txt"

PTS = [v for v in itertools.product((0, 1), repeat=3) if any(v)]
PI = {v: i for i, v in enumerate(PTS)}
LINES = [frozenset(l) for l in itertools.combinations(range(7), 3)
         if tuple((a + b) % 2 for a, b in zip(PTS[l[0]], PTS[l[1]])) == PTS[l[2]]]
LI = {l: i for i, l in enumerate(LINES)}
FLAGS = [(p, l) for l in range(7) for p in LINES[l]]
ANTI = [(p, l) for l in range(7) for p in range(7) if p not in LINES[l]]


def mats():
    out = []
    for e in itertools.product((0, 1), repeat=9):
        M = (e[0:3], e[3:6], e[6:9])
        img = [tuple(sum(M[r][c] * v[c] for c in range(3)) % 2 for r in range(3)) for v in PTS]
        if len(set(img)) == 7 and all(any(x) for x in img):
            out.append(tuple(PI[x] for x in img))
    return out


def comp(a, b):
    return tuple(a[b[i]] for i in range(7))


def closure(gens):
    e = tuple(range(7))
    S = {e}
    frontier = [e]
    while frontier:
        nxt = []
        for x in frontier:
            for g in gens:
                y = comp(g, x)
                if y not in S:
                    S.add(y)
                    nxt.append(y)
        frontier = nxt
    return frozenset(S)


def line_img(g, l):
    return LI[frozenset(g[p] for p in LINES[l])]


def coloring(H):
    """H 在点、线、旗、反旗上的轨道 ⟹ 每个对象的色（轨道编号）。"""
    col = {}
    for kind, objs, act in (("p", range(7), lambda g, p: g[p]),
                            ("l", range(7), line_img),
                            ("f", FLAGS, lambda g, f: (g[f[0]], line_img(g, f[1]))),
                            ("a", ANTI, lambda g, f: (g[f[0]], line_img(g, f[1])))):
        seen = {}
        for o in objs:
            if o in seen:
                continue
            orb = {act(h, o) for h in H}
            c = len(seen)
            for x in orb:
                seen[x] = (kind, c)
        col.update({(kind, x): v for x, v in seen.items()})
    return col


def stab_of_coloring(G, col):
    out = []
    for g in G:
        ok = all(col[("p", g[p])] == col[("p", p)] for p in range(7)) and \
             all(col[("l", line_img(g, l))] == col[("l", l)] for l in range(7)) and \
             all(col[("f", (g[f[0]], line_img(g, f[1])))] == col[("f", f)] for f in FLAGS) and \
             all(col[("a", (g[f[0]], line_img(g, f[1])))] == col[("a", f)] for f in ANTI)
        if ok:
            out.append(g)
    return out


def iso_type(H):
    orders = {}
    e = tuple(range(7))
    for h in H:
        k, x = 1, h
        while x != e:
            x, k = comp(h, x), k + 1
        orders[k] = orders.get(k, 0) + 1
    cyc = max(orders) == len(H)
    return orders, cyc


def main():
    log = []
    G = mats()
    assert len(G) == 168
    subs = {closure([a, b]) for a in G for b in G}
    inv = lambda g: tuple(sorted(range(7), key=lambda i: g[i]))
    classes = []
    seen = set()
    for H in sorted(subs, key=len):
        if H in seen:
            continue
        cls = {frozenset(comp(comp(g, h), inv(g)) for h in H) for g in G}
        seen |= cls
        classes.append(H)
    s0 = len(subs) == 179 and len(classes) == 15
    log.append(f"S0 子群 {len(subs)} · 共轭类 {len(classes)} —— {'PASS' if s0 else 'FAIL'}")
    fails = []
    for H in classes:
        orders, cyc = iso_type(H)
        St = stab_of_coloring(G, coloring(H))
        static = len(St) == len(H)
        tag = f"C{len(H)}" if cyc else f"阶 {len(H)}"
        log.append(f"  {tag:6s} 元素阶分布 {dict(sorted(orders.items()))} · 轨道染色稳定子阶 {len(St)} · 静态 {static}")
        if not static:
            fails.append((len(H), cyc, len(St)))
    fset = sorted((n, c) for n, c, _ in fails)
    s1 = fset == [(3, True), (4, True), (7, True)]
    log.append(f"S1 无静态图形的类 {[('C' if c else '阶') + str(n) for n, c in fset]} —— {'PASS' if s1 else 'FAIL'}")
    log.append(f"S2 失败类的静态闭包阶 {[(n, s) for n, _, s in sorted(fails)]}（预期 (3,6) (4,8) (7,21)）")
    # 探索读数（S1 FAIL 后补，非预注册）：循环类中，单独一个轨道即钉死 H 的那些（静态图形的最小形式）
    for H in classes:
        orders, cyc = iso_type(H)
        if not cyc or len(H) < 3:
            continue
        hits = []
        for kind, objs, act in (("旗", FLAGS, lambda g, f: (g[f[0]], line_img(g, f[1]))),
                                ("反旗", ANTI, lambda g, f: (g[f[0]], line_img(g, f[1])))):
            done = set()
            for o in objs:
                if o in done:
                    continue
                orb = frozenset(act(h, o) for h in H)
                done |= orb
                st = [g for g in G if frozenset(act(g, x) for x in orb) == orb]
                pts_cov = sorted(__import__("collections").Counter(x[0] for x in orb).values())
                ln_cov = sorted(__import__("collections").Counter(x[1] for x in orb).values())
                hits.append((kind, len(orb), len(st), pts_cov, ln_cov))
        exact = [h for h in hits if h[2] == len(H)]
        log.append(f"  探索 C{len(H)}：单轨道（类, 大小, 稳定子阶, 每点出现次数, 每线出现次数）{hits} · 单独钉死者 {exact}")
    log.append(f"总判 : {'PASS' if s0 and s1 else 'FAIL'}")
    print("\n".join(log))
    open(OUT, "w", encoding="utf-8").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
