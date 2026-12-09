"""same84_beyond_transitivity.py — SAME-84 在「传递」之外还剩什么。

算什么：十六元数零因子 84 构形（{{a,b},{c,d}}，忘符号）与 Klein 四次曲线 {3,7} 剖分的 84 条边，
        同为 GL(3,2) 的传递 84-集（稳定子 ℤ₂），故 G-集同构必然存在。本脚本问同构之外的东西：
  P1 复现：两侧传递、稳定子阶 2。
  P2 G-集自同构群 Aut_G(X) 的阶与型（预期 4，V₄ ＝ (ℤ/2)²；ℤ₄ 或阶 ≠ 4 即 FAIL）。
  P3 零因子侧自然结构：7 个箱 × 6 条对角线 × 12 条边 ＝ 7 个八面体图？三角形 56？
     G 在 56 个三角形上一个轨道还是两个（帆 ／ 通风口）？
  P4 边—三角形关联图的连通分支数：零因子侧 vs Klein 侧（同构不变量，与选哪个同构无关）。
     预期 7 vs 1 ⟹ 这条关联在任何同构下都对不上。
  P5 逐个同构（4 个）把 Klein 的自然二元关系（共顶点 · 共三角形）搬到零因子侧，
     看是否等于零因子的某条自然关系（同箱 · 共对角线 · 共三角形）。
辖域：GL(3,2) 以块嵌入作用在指标 1..15 上（低三位线性，第 4 位不动）；Klein 剖分取 (2,3,7)
      生成对的陪集几何（顶点 G/⟨S⟩ · 三角形 G/⟨R⟩ · 边 G/⟨RS⟩，关联 ＝ 陪集相交）。
      零因子只看指标构形，符号不入（与 sedenion_klein_84.py 的 84-集同一对象）。整数精确。
对照：P5ctl（关系经双射去而复返等于自身）恒真，只验代码没把关系丢掉，**不是证伪臂**。
      P4ctl——Klein 剖分 V−E+F 须为 −4（亏格 3），每边恰 2 三角形、每三角形恰 3 边。
⚠ P6、P7 的判据（四个自同构各叫什么）是看过探索读数之后写的，属探索读数，非预注册；P1–P5 判据先于运行写定。
⚠ P5 的「共三角形」一格与 P4 同源（两侧价都是 4；若相等则关联图同构，与 7 ≠ 1 矛盾），不是独立证据；
  其余格由价数直接排除（零因子 11/6/5/4 · Klein 12/4/8），不依赖搜索。
调用方：一次性实验，产出 `same84_beyond_transitivity_results.txt`，由 `互洽（二）` SAME-84 条引用。
"""
from itertools import combinations
from collections import defaultdict, Counter


def cd_basis_table(n):
    """e_i e_j = sign * e_k，Cayley–Dickson：(a,b)(c,d) = (ac − d̄ b, d a + b c̄)。返回 dict (i,j)->(k,sign)。"""
    def mul(x, y):
        if len(x) == 1:
            return [x[0] * y[0]]
        h = len(x) // 2
        a, b, c, d = x[:h], x[h:], y[:h], y[h:]
        conj = lambda v: [v[0]] + [-t for t in v[1:]]
        sub = lambda u, v: [p - q for p, q in zip(u, v)]
        add = lambda u, v: [p + q for p, q in zip(u, v)]
        return sub(mul(a, c), mul(conj(d), b)) + add(mul(d, a), mul(b, conj(c)))
    N = 1 << n
    tab = {}
    for i in range(N):
        for j in range(N):
            ei = [0] * N; ei[i] = 1
            ej = [0] * N; ej[j] = 1
            p = mul(ei, ej)
            nz = [(k, v) for k, v in enumerate(p) if v]
            assert len(nz) == 1 and abs(nz[0][1]) == 1
            tab[(i, j)] = nz[0]
    return tab


def zero_divisor_configs(tab):
    def mulv(x, y):
        r = defaultdict(int)
        for i, a in x.items():
            for j, b in y.items():
                k, s = tab[(i, j)]
                r[k] += a * b * s
        return {k: v for k, v in r.items() if v}
    pairs = list(combinations(range(1, 16), 2))
    configs = set()
    for (a, b) in pairs:
        for s in (1, -1):
            for (c, d) in pairs:
                for t in (1, -1):
                    if not mulv({a: 1, b: s}, {c: 1, d: t}):
                        configs.add(frozenset([frozenset([a, b]), frozenset([c, d])]))
    return sorted(configs, key=lambda c: sorted(sorted(p) for p in c))


def gl32_perms():
    """GL(3,2) 作为 {0..7} 上的置换（0 不动）。"""
    out = []
    for bits in range(1 << 9):
        M = [[(bits >> (3 * r + c)) & 1 for c in range(3)] for r in range(3)]
        img = []
        for v in range(8):
            w = 0
            for r in range(3):
                if sum(M[r][c] * ((v >> c) & 1) for c in range(3)) % 2:
                    w |= 1 << r
            img.append(w)
        if len(set(img)) == 8:
            out.append(tuple(img))
    return out


def compose(g, h):          # (g∘h)(v) = g(h(v))
    return tuple(g[h[v]] for v in range(8))


def inverse(g):
    inv = [0] * 8
    for v, w in enumerate(g):
        inv[w] = v
    return tuple(inv)


def order(g):
    e = tuple(range(8)); k, x = 1, g
    while x != e:
        x = compose(g, x); k += 1
    return k


def act_index(g, i):        # 块嵌入：低三位走 g，第 4 位不动
    return (i & 8) | g[i & 7]


def act_config(g, c):
    return frozenset(frozenset(act_index(g, i) for i in p) for p in c)


def generated(gens):
    e = tuple(range(8)); S = {e}; frontier = [e]
    while frontier:
        nxt = []
        for x in frontier:
            for g in gens:
                y = compose(g, x)
                if y not in S:
                    S.add(y); nxt.append(y)
        frontier = nxt
    return S


def components(nodes, edges):
    parent = {v: v for v in nodes}
    def f(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]; v = parent[v]
        return v
    for a, b in edges:
        parent[f(a)] = f(b)
    return len({f(v) for v in nodes})


def main():
    lines = []
    def out(s=""):
        print(s); lines.append(s)
    def check(tag, cond, msg):
        out(f"[{'PASS' if cond else 'FAIL'}] {tag} {msg}")
        return cond

    G = gl32_perms()
    e = tuple(range(8))
    out(f"|GL(3,2)| = {len(G)}")

    # ---------- 零因子侧 ----------
    tab = cd_basis_table(4)
    X = zero_divisor_configs(tab)
    Xi = {c: k for k, c in enumerate(X)}
    out(f"零因子构形 |X| = {len(X)}")
    actX = {g: tuple(Xi[act_config(g, c)] for c in X) for g in G}   # 闭合性由 KeyError 把关

    orbit0 = {actX[g][0] for g in G}
    H = [g for g in G if actX[g][0] == 0]
    check("P1", len(orbit0) == 84 and len(H) == 2, f"零因子侧传递 {len(orbit0)}/84 · 稳定子阶 {len(H)}")
    h = [g for g in H if g != e][0]

    # P2 · Aut_G(X)：φ_y(g·x0) = g·y，y ∈ Fix(H)
    fixH = [y for y in range(84) if actX[h][y] == y]
    rep = {}
    for g in G:
        rep.setdefault(actX[g][0], g)
    auts = []
    for y in fixH:
        phi = tuple(actX[rep[x]][y] for x in range(84))
        assert all(phi[actX[g][x]] == actX[g][phi[x]] for g in G for x in range(0, 84, 7))
        auts.append(phi)
    def pcomp(p, q):
        return tuple(p[q[i]] for i in range(len(q)))
    idp = tuple(range(84))
    invol = sum(1 for p in auts if p != idp and pcomp(p, p) == idp)
    check("P2", len(auts) == 4 and invol == 3, f"|Aut_G(X)| = {len(auts)} · 其中对合 {invol}（V₄ 须为 3；ℤ₄ 为 1）")

    # P3 · 箱 / 对角线 / 八面体 / 三角形
    diag = sorted({p for c in X for p in c}, key=sorted)
    bins = Counter(min(p) ^ max(p) for p in diag)
    adj = defaultdict(set)
    for c in X:
        p, q = tuple(c)
        adj[p].add(q); adj[q].add(p)
    same_bin_ok = all(((min(p) ^ max(p)) == (min(q) ^ max(q))) for c in X for p, q in [tuple(c)])
    deg = Counter(len(adj[p]) for p in diag)
    tris = sorted({frozenset(t) for p in diag for q in adj[p] for r in adj[p] & adj[q] for t in [(p, q, r)]},
                  key=lambda t: sorted(sorted(x) for x in t))
    check("P3a", len(diag) == 42 and sorted(bins.values()) == [6] * 7 and same_bin_ok and deg == {4: 42},
          f"对角线 {len(diag)} · 箱 {dict(sorted(bins.items()))} · 构形同箱 {same_bin_ok} · 度 {dict(deg)}（八面体图：每箱 6 点 4 度）")
    tri_orbits = []
    seen = set()
    for t in tris:
        if t in seen:
            continue
        orb = {frozenset(frozenset(act_index(g, i) for i in p) for p in t) for g in G}
        seen |= orb; tri_orbits.append(len(orb))
    check("P3b", len(tris) == 56, f"零因子三角形 {len(tris)} · G-轨道 {sorted(tri_orbits)}（帆/通风口若被 G 分开则为 28+28）")

    # ---------- Klein 侧：(2,3,7) 陪集几何 ----------
    R = S = None
    for a in G:
        if order(a) != 3:
            continue
        for b in G:
            if order(b) == 7 and order(compose(a, b)) == 2 and len(generated([a, b])) == 168:
                R, S = a, b; break
        if R:
            break
    Z = compose(R, S)
    def subgroup(g):
        k, x, Sg = order(g), e, []
        for _ in range(k):
            Sg.append(x); x = compose(g, x)
        return Sg
    def cosets(sub):
        cs, seen_ = [], set()
        for g in G:
            if g in seen_:
                continue
            c = frozenset(compose(g, s) for s in sub)
            seen_ |= c; cs.append(c)
        return cs
    Vk, Fk, Ek = cosets(subgroup(S)), cosets(subgroup(R)), cosets(subgroup(Z))
    elem_in = lambda cs: {g: k for k, c in enumerate(cs) for g in c}
    vof, fof, eof = elem_in(Vk), elem_in(Fk), elem_in(Ek)
    edge_v = [frozenset(vof[g] for g in c) for c in Ek]
    edge_f = [frozenset(fof[g] for g in c) for c in Ek]
    ok_inc = all(len(s) == 2 for s in edge_v) and all(len(s) == 2 for s in edge_f)
    f_edges = Counter(f for s in edge_f for f in s)
    check("P4ctl", len(Vk) - len(Ek) + len(Fk) == -4 and ok_inc and set(f_edges.values()) == {3},
          f"Klein：V {len(Vk)} · E {len(Ek)} · F {len(Fk)} · χ {len(Vk)-len(Ek)+len(Fk)} · 每边 2 顶点 2 三角形 {ok_inc} · 每三角形边数 {set(f_edges.values())}")
    actE = {g: tuple(eof[compose(g, next(iter(c)))] for c in Ek) for g in G}

    # P4 · 边—三角形关联图的连通分支（同构不变量）
    zd_inc = [(("e", Xi[frozenset([p, q])]), ("t", k)) for k, t in enumerate(tris)
              for p, q in combinations(sorted(t, key=sorted), 2)]
    zd_nodes = {n for pr in zd_inc for n in pr}
    kl_inc = [(("e", k), ("t", f)) for k, s in enumerate(edge_f) for f in s]
    kl_nodes = {n for pr in kl_inc for n in pr}
    czd, ckl = components(zd_nodes, zd_inc), components(kl_nodes, kl_inc)
    zd_per_edge = Counter(n for (n, _) in zd_inc)
    out(f"零因子：每边所在三角形数 {set(zd_per_edge.values())}")
    check("P4", czd == 7 and ckl == 1, f"边—三角形关联图分支：零因子 {czd} · Klein {ckl}（预期 7 · 1 ⟹ 此关联在任何同构下对不上）")

    # P5 · 4 个同构下的二元关系对照
    hk = None
    for g in G:
        if compose(compose(g, Z), inverse(g)) == h:
            hk = g; break
    e0 = eof[hk]
    assert actE[h][e0] == e0
    base = tuple(actE[rep[x]][e0] for x in range(84))           # x ↦ 边
    isos = [tuple(base[a[x]] for x in range(84)) for a in auts]  # 4 个 G-同构 X→E
    for phi in isos:
        assert all(phi[actX[g][x]] == actE[g][phi[x]] for g in G for x in range(84))

    def rel_from(pairs_fn, n):
        return frozenset((a, b) for a in range(n) for b in range(n) if a != b and pairs_fn(a, b))
    cfg_diags = [tuple(c) for c in X]
    cfg_bin = [min(next(iter(c))) ^ max(next(iter(c))) for c in X]
    cfg_tris = [frozenset(k for k, t in enumerate(tris) if c in {frozenset(pq) for pq in combinations(t, 2)})
                for c in X]
    assert all(len(s) == 2 for s in cfg_tris)   # 与 P4 的「每边 2 三角形」同一读数，两处实现对账
    ZD = {
        "同箱": rel_from(lambda a, b: cfg_bin[a] == cfg_bin[b], 84),
        "共对角线": rel_from(lambda a, b: bool(set(cfg_diags[a]) & set(cfg_diags[b])), 84),
        "共三角形": rel_from(lambda a, b: bool(cfg_tris[a] & cfg_tris[b]), 84),
        "同箱且无公共对角线": rel_from(lambda a, b: cfg_bin[a] == cfg_bin[b] and not set(cfg_diags[a]) & set(cfg_diags[b]), 84),
    }
    KL = {
        "共顶点": rel_from(lambda a, b: bool(edge_v[a] & edge_v[b]), 84),
        "共三角形": rel_from(lambda a, b: bool(edge_f[a] & edge_f[b]), 84),
        "共顶点不共三角形": rel_from(lambda a, b: bool(edge_v[a] & edge_v[b]) and not edge_f[a] & edge_f[b], 84),
    }
    val = lambda r: Counter(Counter(a for a, _ in r).values())
    for k, r in ZD.items():
        out(f"  零因子关系「{k}」价 {dict(val(r))}")
    for k, r in KL.items():
        out(f"  Klein 关系「{k}」价 {dict(val(r))}")
    ctl = all(frozenset((base.index(a), base.index(b)) for a, b in frozenset((base[x], base[y]) for x, y in r)) == r
              for r in ZD.values())
    check("P5ctl", ctl, "零因子关系经同构去而复返等于自身")
    out("  对照表（行：Klein 关系经第 i 个同构搬到零因子侧；列：等于哪条零因子关系）")
    hits = 0
    for kname, kr in KL.items():
        row = []
        for i, phi in enumerate(isos):
            inv = {phi[x]: x for x in range(84)}
            pulled = frozenset((inv[a], inv[b]) for a, b in kr)
            match = [zn for zn, zr in ZD.items() if zr == pulled]
            sub = [zn for zn, zr in ZD.items() if pulled <= zr and pulled != zr]
            row.append(f"同构{i}:{'＝'+'/'.join(match) if match else ('⊂'+'/'.join(sub) if sub else '—')}")
            hits += bool(match)
        out(f"  Klein「{kname}」 " + " · ".join(row))
    out(f"P5 读数：Klein 自然关系与零因子自然关系逐字相等的格数 {hits} / {len(KL) * len(isos)}")

    # Aut 对零因子自然关系的作用（哪个自同构保哪条关系）
    for zn, zr in ZD.items():
        keep = [i for i, a in enumerate(auts) if frozenset((a[x], a[y]) for x, y in zr) == zr]
        out(f"  Aut 中保「{zn}」者：{keep}")

    # P6 · 给 4 个自同构起名：保箱？像是不是同一八面体里的对径边（4 点间恰 4 条边）？
    def antipodal(x, y):
        if cfg_bin[x] != cfg_bin[y] or set(cfg_diags[x]) & set(cfg_diags[y]):
            return False
        pts = list(set(cfg_diags[x]) | set(cfg_diags[y]))
        return sum(frozenset([p, q]) in Xi for p, q in combinations(pts, 2)) == 4
    names = []
    for i, a in enumerate(auts):
        keep_bin = sum(cfg_bin[x] == cfg_bin[a[x]] for x in range(84))
        anti = sum(antipodal(x, a[x]) for x in range(84))
        out(f"  Aut{i}: 不动 {sum(a[x] == x for x in range(84))} · 保箱 {keep_bin}/84 · 像为同八面体对径边 {anti}/84")
        names.append((keep_bin, anti))
    check("P6", sorted(names) == [(0, 0), (0, 0), (84, 0), (84, 84)],
          "V₄ ＝ {恒等, 八面体对径, 换箱, 对径∘换箱}（对径保全部零因子自然关系；换箱一个也不保）")

    # P7 · 两位的指标层名字：四指标 {a,b,c,d}（a,c 低 · b,d 高）异或为 0 ⟹ 仿射平面，方向平面 {0,u1,u2,u3}，
    #       u1=a⊕b（箱）· u2=a⊕c（低）· u3=a⊕d。换配对 ρ 与异或 8 各是哪个 Aut；三种按方向分块谁被 Aut 保。
    def split(c):
        p, q = [sorted(t) for t in c]
        return p[0], p[1], q[0], q[1]
    plane = all((lambda a, b, c, d: a ^ b ^ c ^ d == 0)(*split(c)) for c in X)
    rho = tuple(Xi[(lambda a, b, c, d: frozenset([frozenset([a, d]), frozenset([c, b])]))(*split(c))] for c in X)
    x8 = tuple(Xi[frozenset(frozenset(i ^ 8 for i in p) for p in c)] for c in X)
    lab = {"u1": [split(c)[0] ^ split(c)[1] for c in X], "u2": [split(c)[0] ^ split(c)[2] for c in X],
           "u3": [split(c)[0] ^ split(c)[3] for c in X]}
    def push(a, labels):
        out_ = [None] * 84
        for x in range(84):
            out_[a[x]] = labels[x]
        return out_
    same_part = lambda p, q: all((p[x] == p[y]) == (q[x] == q[y]) for x in range(84) for y in range(84))
    img = {k: [[j for j, q in lab.items() if same_part(push(a, v), q)] for a in auts] for k, v in lab.items()}
    dirs = {frozenset([0, split(c)[0] ^ split(c)[1], split(c)[0] ^ split(c)[2], split(c)[0] ^ split(c)[3]]) for c in X}
    for k in lab:
        out(f"  按 {k} 分块（7×12）在 Aut0..3 下的像：{img[k]}")
    check("P7", plane and rho == auts[[i for i, a in enumerate(auts) if a == rho][0]] and x8 in auts and len(dirs) == 21
          and all(v == ["u2"] for v in img["u2"]),
          f"四指标恒为仿射平面 {plane} · 换配对 ρ ＝ Aut{auts.index(rho)} · 异或 8 ＝ Aut{auts.index(x8)} · 方向平面 {len(dirs)} 个 · "
          f"u2 分块被全部 Aut 保（典范），u1↔u3 被换配对互换")

    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
