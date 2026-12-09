"""
does_the_edge_order_glue_across_copies.py

算什么：握手环面 T（𝔽₈^* 上 FANO ∪ 乘法孪生，14 面）的定向是否由 1D 的边序给出，以及 W³ 8 份拷贝黏合处
        这一边序／定向是否对得上。
        τ（边序）：边 {x,y} 定向 x→y ⟺ y/x ∈ {β, β², β⁴}（β 的 Frobenius 轨道；离散对数差为模 7 二次剩余，
           即 Paley 竞赛图）。κ（色）：面属 FANO 记 ＋，属乘法孪生记 −。
        o ：面 f 取 τ 下的有向 3-圈方向乘 κ(f)。
        (1) 每份拷贝上 o 是否为 ℤ-闭链（每条边系数 0）。
        (2) T 的 42 个组合自同构（`is_the_omega_structure_carried_by_the_lone_torus.py` 同法）在 (τ, κ) 上的作用型。
        (3) 黏合：8 份拷贝两两共享的棱（按位置）上，两份 τ 是否同向；共享的面上 κ、o 是否相同。按拷贝对的
            类型（核线号 ε 同异 · 宇称同异 · 同轴与否）分账。

辖域：标号、位置与面集同 `does_the_handshake_live_in_no_single_copy.py`（loc_B · 正规基 β）；拷贝 b 的位置
      LOC[b][x]；共享 ＝ 位置集合相同。全量（8 份，28 对）。

预注册（运行前写）：
  P1 o 在 8/8 份拷贝上为 ℤ-闭链（手推：每边恰在一 FANO 面、一孪生面，两面按 τ 同向绕行，κ 反号抵消）。
     FAIL 格：任一边系数非 0。
  P2 42 个自同构中，保 τ 者恰保 κ、翻 τ 者恰翻 κ（21 ＋ 21），故 42/42 保 o（与 `谱序列 ⟦锚:定向由闭合给出⟧`
     「42/42 保定向」一致）。FAIL 格：有元只翻 τ、κ 之一。
  P3（假设，可错）共享棱上 τ 同向与否只由 ε_b·ε_b' 决定。FAIL 格：同一 ε 积类内混出两种。
存活闸：P3 的比较器对同一份拷贝自比须全「同向」；对把拷贝 0 的 τ 整体反向的人造副本须全「反向」。
追加（P3 读数出来后写，非预注册；P3 判 FAIL 照留）：
  P4 沿 o 绕行，14 面每面三边的差值族（d 与 −d 同族，族 ∈ {1,2,3}）读成循环序 (1,2,3)。FAIL 格：任一面读 (1,3,2)。
  P5 共享面上两份拷贝的三族对应为奇置换（对换），24/24。FAIL 格：出现恒等或 3-轮换（「24 同族 ＋ 48 换族」
     亦可由 8 恒等 ＋ 16 三轮换凑成，故此格有分辨力）。
读数注：P4 判 FAIL，14 面一律读 (1,3,2)——预注册的代表元手推反了；有内容的是「14/14 同一循环序」
  （A、B 两色面之间无平移相连）。P3 FAIL 的结构：异号对单棱同族同向 12/12；同号对共享面上的棱全反向。
"""
import io
import itertools
from collections import Counter, defaultdict

import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
SRC = BASE + "why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT = BASE + "does_the_edge_order_glue_across_copies_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def main():
    src = io.open(SRC, encoding="utf-8").read()
    MARK = "print(" + chr(34) + chr(92) + "n[G1]"
    ns = {"itertools": itertools, "Counter": Counter}
    exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
    f8mul, f8inv, loc_B, lab, beta = ns["f8mul"], ns["f8inv"], ns["loc_B"], ns["lab"], ns["beta"]
    FANO = ns["FANO"]
    TWIN = {frozenset(f8inv(x) for x in L) for L in FANO}
    LINES = [(L, +1) for L in FANO] + [(L, -1) for L in TWIN]
    assert len({L for L, _ in LINES}) == 14

    LOG7 = {}
    p = 1
    for k in range(7):
        LOG7[p] = k
        p = f8mul(p, beta)
    QR = {1, 2, 4}

    def tau(x, y):
        """+1 若 x→y。"""
        return +1 if (LOG7[y] - LOG7[x]) % 7 in QR else -1

    def face_chain(L, kap, tau_fn):
        """返回 {有向边 (u,v): 系数}，面按 τ 的 3-圈绕行乘 κ。"""
        a, b, c = sorted(L)
        # 找出 τ 的 3-圈次序
        for cyc in ((a, b, c), (a, c, b)):
            if all(tau_fn(cyc[i], cyc[(i + 1) % 3]) == 1 for i in range(3)):
                break
        else:
            return None
        ch = Counter()
        for i in range(3):
            u, v = cyc[i], cyc[(i + 1) % 3]
            if u < v:
                ch[(u, v)] += kap
            else:
                ch[(v, u)] -= kap
        return ch

    # ── P1 ──
    tot = Counter()
    cyc_ok = True
    for L, k in LINES:
        ch = face_chain(L, k, tau)
        cyc_ok &= ch is not None
        if ch:
            tot.update(ch)
    P1 = cyc_ok and all(v == 0 for v in tot.values()) and len(tot) == 21
    log(f"P1 每面为 τ 的有向 3-圈 {cyc_ok} · o 的边系数全 0（21 边）—— {'PASS' if P1 else 'FAIL'}"
        f"（位置无关：8 份拷贝共用标号上的同一 o）")

    # ── P2 ──
    def inc(fs):
        G = nx.Graph()
        for f in fs:
            fn = ("f",) + tuple(sorted(f))
            G.add_node(fn, t="f")
            for v in f:
                G.add_node(("v", v), t="v")
                G.add_edge(fn, ("v", v))
        return G
    FS = [L for L, _ in LINES]
    G = inc(FS)
    gm = GraphMatcher(G, G, node_match=lambda a, b: a["t"] == b["t"])
    kap = {L: k for L, k in LINES}
    kinds = Counter()
    for m in gm.isomorphisms_iter():
        s = {k[1]: m[k][1] for k in m if k[0] == "v"}
        ts = {tau(s[x], s[y]) * tau(x, y) for x, y in itertools.combinations(range(1, 8), 2)}
        ks = {kap[frozenset(s[x] for x in L)] * kap[L] for L in FS}
        kinds[(tuple(sorted(ts)), tuple(sorted(ks)))] += 1
    P2 = sum(kinds.values()) == 42 and set(kinds) <= {((1,), (1,)), ((-1,), (-1,))} and \
        kinds[((1,), (1,))] == 21
    log(f"P2 Aut(T) 在 (τ, κ) 上的作用型 {dict(kinds)} —— {'PASS' if P2 else 'FAIL'}")

    # ── P3 黏合 ──
    LOC = [{x: loc_B(b, x)[1:] for x in range(1, 8)} for b in range(8)]
    AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    Z0 = next(x for x in range(8) if lab[x] == (0, 0, 0))
    eps, axis = {}, {}
    for b in range(8):
        d = loc_B(b, Z0)[1:]
        for i, t in enumerate(AX):
            if d == t:
                eps[b], axis[b] = 1, i
            if tuple(-c for c in d) == t:
                eps[b], axis[b] = -1, i
    par = {b: sum(lab[b]) % 2 for b in range(8)}

    def edges_by_pos(b, tau_fn=tau):
        out = {}
        for x, y in itertools.combinations(range(1, 8), 2):
            P, Q = LOC[b][x], LOC[b][y]
            if P == Q:
                continue
            key = frozenset((P, Q))
            # 以位置的字典序给参照方向，记 τ 是否与之同向
            t = tau_fn(x, y) if P < Q else -tau_fn(x, y)
            out.setdefault(key, set()).add(t)
        return out

    def faces_by_pos(b):
        out = {}
        for L, k in LINES:
            key = frozenset(LOC[b][x] for x in L)
            if len(key) < 3:
                continue
            ch = face_chain(L, k, tau)
            # o 在位置上的绕行方向：取有向边 (P,Q) 的系数号作指纹
            fp = {}
            for (u, v), c in ch.items():
                P, Q = LOC[b][u], LOC[b][v]
                fp[(P, Q) if P < Q else (Q, P)] = c if P < Q else -c
            out.setdefault(key, []).append((k, frozenset(fp.items())))
        return out

    def compare(Ea, Eb):
        res = Counter()
        for key in Ea.keys() & Eb.keys():
            if len(Ea[key]) != 1 or len(Eb[key]) != 1:
                res["拷贝内多义"] += 1
            else:
                res["同向" if Ea[key] == Eb[key] else "反向"] += 1
        return res

    # 存活闸
    E0 = edges_by_pos(0)
    E0r = edges_by_pos(0, lambda x, y: -tau(x, y))
    live = compare(E0, E0) == Counter({"同向": len(E0)}) and \
        compare(E0, E0r) == Counter({"反向": len(E0)})
    log(f"存活闸（自比全同向 · 对反向副本全反向）—— {'PASS' if live else 'FAIL（比较器错）'}"
        f" · 拷贝 0 位置上边数 {len(E0)}")

    rows = defaultdict(Counter)
    frows = defaultdict(Counter)
    for a, b in itertools.combinations(range(8), 2):
        typ = (f"ε积{'+' if eps[a] * eps[b] > 0 else '−'}",
               f"宇称{'同' if par[a] == par[b] else '异'}",
               "同轴" if axis[a] == axis[b] else "异轴")
        rows[typ][(a, b)] = compare(edges_by_pos(a), edges_by_pos(b))
        Fa, Fb = faces_by_pos(a), faces_by_pos(b)
        for key in Fa.keys() & Fb.keys():
            (ka, oa), (kb, ob) = Fa[key][0], Fb[key][0]
            frows[typ][("κ" + ("同" if ka == kb else "异"), "o" + ("同" if oa == ob else "反"))] += 1
    log("P3 黏合（每类：拷贝对数 · 共享棱上 τ 同向/反向合计 · 各对的模式集合）：")
    P3 = True
    for typ in sorted(rows):
        tot = Counter()
        pats = Counter()
        for pr, c in rows[typ].items():
            tot.update(c)
            pats[tuple(sorted(c.items()))] += 1
        sig = {k for k in tot if k in ("同向", "反向")}
        log(f"  {typ} · {len(rows[typ])} 对 · 棱 {dict(tot)} · 模式 {dict(pats)}"
            f" · 共享面 {dict(frows[typ]) or '无'}")
    by_eps = defaultdict(set)
    for typ in rows:
        for pr, c in rows[typ].items():
            for k in c:
                if k in ("同向", "反向"):
                    by_eps[typ[0]].add(k)
    P3 = all(len(v) <= 1 for v in by_eps.values())
    log(f"P3 τ 同异只由 ε 积决定 {dict((k, sorted(v)) for k, v in by_eps.items())} —— {'PASS' if P3 else 'FAIL'}")
    # ── P4 / P5 ──
    fam = lambda x, y: min((LOG7[y] - LOG7[x]) % 7, (LOG7[x] - LOG7[y]) % 7)

    def o_cycle(L, k):
        a, b, c = sorted(L)
        for cyc in ((a, b, c), (a, c, b)):
            if all(tau(cyc[i], cyc[(i + 1) % 3]) == 1 for i in range(3)):
                break
        return cyc if k > 0 else cyc[::-1]

    def cyc_class(seq):
        i = seq.index(1)
        return tuple(seq[i:] + seq[:i])

    reads = Counter(cyc_class([fam(cy[i], cy[(i + 1) % 3]) for i in range(3)])
                    for cy in (o_cycle(L, k) for L, k in LINES))
    P4 = reads == Counter({(1, 2, 3): 14})
    log(f"P4 沿 o 每面三族读序 {dict(reads)} —— {'PASS' if P4 else 'FAIL'}")

    perm_kind = Counter()
    for a, b in itertools.combinations(range(8), 2):
        inv_a = {LOC[a][x]: x for x in LOC[a]}
        inv_b = {LOC[b][x]: x for x in LOC[b]}
        Fa = {frozenset(LOC[a][x] for x in L) for L, _ in LINES}
        Fb = {frozenset(LOC[b][x] for x in L) for L, _ in LINES}
        for f in Fa & Fb:
            P, Q, R = sorted(f)
            mp = {}
            for U, V in ((P, Q), (Q, R), (P, R)):
                mp[fam(inv_a[U], inv_a[V])] = fam(inv_b[U], inv_b[V])
            fixed = sum(1 for i in (1, 2, 3) if mp[i] == i)
            perm_kind[{3: "恒等", 1: "对换", 0: "3-轮换"}[fixed]] += 1
    P5 = perm_kind == Counter({"对换": 24})
    log(f"P5 共享面三族对应 {dict(perm_kind)} —— {'PASS' if P5 else 'FAIL'}")
    log(f"总判（预注册 P1–P3）: {'PASS' if (P1 and P2 and live and P3) else 'FAIL'} · "
        f"追加 P4–P5 : {'PASS' if (P4 and P5) else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
