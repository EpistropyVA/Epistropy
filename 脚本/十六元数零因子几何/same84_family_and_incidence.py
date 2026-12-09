"""same84_family_and_incidence.py — 加法层有几个 84-槽、零因子占了哪个；Klein 的「边—顶点」关联能否由带号层的自然关系给出。

B 部（加法层普查，块嵌入 G 作用在 𝔽₂⁴ 上）：
  B1 全部线性旗（PG(3,2) 的子空间链，长 1–3）、全部仿射旗（仿射子空间链，长 1–2）中 G-轨道大小 ＝ 84 的有几条。
  B2 零因子构形 c ↦ 线性旗（⟨u₁⟩ ⊂ D ⊂ span P）（u₁ 箱方向 · D 方向平面 · P 四指标所成仿射平面）是否单射、
     落在 B1 的哪一条 84-轨道。预注册：单射，且线性旗里只此一条 84-轨道 ⟹ 零因子在加法层（线性旗）独占 84-槽。
A 部（带号层的关联）：
  A1 对每张定号八元数表 T（`same84_common_space.py` T2 的 16 张），按 Cayley–Dickson 加倍得十六元数表，
     读每个零因子构形的号积 f_T(c) ＝ s·t（(s,t) 与 (−s,−t) 同积）。关系 R ＝ {(c,T)：f_T(c)=+1}。
     对照：T ＝ CD 原表时加倍须复现 `cd_basis_table(4)`；R 须 G-不变（f_{gT}(gc) ＝ f_T(c)）。
  A2 X × 表（同一手征的 8 张）上的 G-轨道（预期 4 条，各 168），R 落在哪几条。
  A3 Klein 关联 K ＝ {(边, 端点的 Sylow-7)}，经 4 个同构与「表 ↔ Sylow-7」搬到 X × 表，落在哪条轨道。
     ⚠ 预注册的鉴别力闸：先算 V₄ 在这 4 条轨道上的作用——若 V₄ 传递，则「R 与 K 在某个同构下相等」是白给的
     （任一单轨道关系都会撞上），读数不作证据；只有当 R 等于 K 且所用同构恰是 box-kite 结构选出的那一类时才计数。
辖域：G 只取块嵌入 GL(3,2)；号表只取 CD 表的号规范类；整数精确。
调用方：一次性实验，产出 `same84_family_and_incidence_results.txt`，由 `互洽（二）` SAME-84 条引用。
"""
from itertools import combinations
from collections import Counter, defaultdict
import same84_beyond_transitivity as m


def span(vecs):
    S = {0}
    for v in vecs:
        S |= {s ^ v for s in S}
    return frozenset(S)


def double(sig8):
    """sig8: dict (i,j)->±1 八元数号表（指标 XOR）。返回十六元数 dict (i,j)->(k,sign)，CD：(a,b)(c,d)=(ac−d̄b, da+bc̄)。"""
    cj = lambda i: 1 if i == 0 else -1
    T = {}
    for a in range(8):
        for c in range(8):
            T[(a, c)] = (a ^ c, sig8[(a, c)])
            T[(a, 8 + c)] = (8 + (c ^ a), sig8[(c, a)])                     # (0, e_c e_a)
            T[(8 + a, c)] = (8 + (a ^ c), sig8[(a, c)] * cj(c))             # (0, e_a ē_c)
            T[(8 + a, 8 + c)] = (c ^ a, -cj(c) * sig8[(c, a)])              # (−ē_c e_a, 0)
    return T


def main():
    lines = []
    def out(s=""):
        print(s); lines.append(s)
    def check(tag, cond, msg):
        out(f"[{'PASS' if cond else 'FAIL'}] {tag} {msg}")
        return cond

    G3 = m.gl32_perms()
    G = [tuple(((i >> 3) << 3) | g[i & 7] for i in range(16)) for g in G3]
    act_set = lambda g, s: frozenset(g[x] for x in s)

    # ---------- B 加法层 ----------
    subs = sorted({span(vs) for k in range(5) for vs in combinations(range(1, 16), k)}, key=lambda s: (len(s), sorted(s)))
    proj = [s for s in subs if 1 < len(s) < 16]                     # 射影子空间（点 2 · 线 4 · 面 8）
    lin_flags = [(a,) for a in proj] + [(a, b) for a in proj for b in proj if a < b] + \
                [(a, b, c) for a in proj for b in proj for c in proj if a < b < c]
    affs = sorted({frozenset(x ^ t for x in s) for s in subs for t in range(16)}, key=lambda s: (len(s), sorted(s)))
    aff_flags = [(a,) for a in affs] + [(a, b) for a in affs for b in affs if a < b]
    def orbits_of(objs, act):
        seen, res = set(), []
        for o in objs:
            if o in seen:
                continue
            orb = {act(g, o) for g in G}
            seen |= orb; res.append((o, orb))
        return res
    act_flag = lambda g, f: tuple(act_set(g, s) for s in f)
    lin_orb = orbits_of(lin_flags, act_flag)
    aff_orb = orbits_of(aff_flags, act_flag)
    def desc(f):
        return "⊂".join(f"{'P' if len(s)==2 else 'L' if len(s)==4 else 'Π' if len(s)==8 else len(s)}"
                        f"{'∋8' if 8 in s else ''}{'∋0' if 0 in s else ''}{'低' if all(x < 8 for x in s) else ''}" for s in f)
    l84 = [(o, orb) for o, orb in lin_orb if len(orb) == 84]
    a84 = [(o, orb) for o, orb in aff_orb if len(orb) == 84]
    out(f"B1 线性旗 {len(lin_flags)} 个、{len(lin_orb)} 条轨道；大小 84 的：{len(l84)} 条 · " + " ; ".join(desc(o) for o, _ in l84))
    out(f"B1 仿射旗（长 1–2）{len(aff_flags)} 个、{len(aff_orb)} 条轨道；大小 84 的：{len(a84)} 条 · " + " ; ".join(desc(o) for o, _ in a84))

    X = m.zero_divisor_configs(m.cd_basis_table(4))
    def split(c):
        p, q = [sorted(t) for t in c]
        return p[0], p[1], q[0], q[1]
    def to_flag(c):
        a, b, cc, d = split(c)
        u1, u2 = a ^ b, a ^ cc
        D = span([u1, u2])
        Pi = span([u1, u2, a])
        return (frozenset([0, u1]), D, Pi)
    fl = [to_flag(c) for c in X]
    inj = len(set(fl)) == 84
    hit = [k for k, (o, orb) in enumerate(l84) if set(fl) == orb]
    check("B2", inj and len(l84) == 1 and hit == [0],
          f"零因子 ↦ 线性旗（u₁ ⊂ D ⊂ span P）单射 {inj} · 恰为线性旗里唯一的 84-轨道 {hit == [0] and len(l84) == 1}")

    # ---------- A 带号层 ----------
    tab8 = m.cd_basis_table(3)
    sig0 = {(i, j): tab8[(i, j)][1] for i in range(8) for j in range(8)}
    check("A1ctl", double(sig0) == m.cd_basis_table(4), "CD 原表加倍复现 cd_basis_table(4)")
    tables = {}
    for eps in range(0, 1 << 8, 2):
        e = lambda i: -1 if (eps >> i) & 1 else 1
        s = {(i, j): sig0[(i, j)] * e(i) * e(j) * e(i ^ j) for i in range(8) for j in range(8)}
        tables[tuple(s[(i, j)] for i in range(8) for j in range(8))] = s
    tabs = sorted(tables)
    Ti = {t: k for k, t in enumerate(tabs)}
    def g_tab(g, t):
        gi = m.inverse(g)
        return tuple(t[8 * gi[i] + gi[j]] for i in range(8) for j in range(8))
    tperm = {g: tuple(Ti[g_tab(g, t)] for t in tabs) for g in G3}
    chir, seen = [], set()
    for k in range(16):
        if k not in seen:
            o = sorted({tperm[g][k] for g in G3}); seen |= set(o); chir.append(o)

    def fT(T16, c):
        a, b, cc, d = split(c)
        def mul(x, y):
            r = defaultdict(int)
            for i, ci in ((x[0], 1), (x[1], x[2])):
                for j, cjv in ((y[0], 1), (y[1], y[2])):
                    k, sg = T16[(i, j)]
                    r[k] += ci * cjv * sg
            return any(r.values())
        sols = [(s, t) for s in (1, -1) for t in (1, -1) if not mul((a, b, s), (cc, d, t))]
        assert len(sols) == 2 and sols[0][0] * sols[0][1] == sols[1][0] * sols[1][1], sols
        return sols[0][0] * sols[0][1]
    Xi = {c: k for k, c in enumerate(X)}
    actX = {g: tuple(Xi[m.act_config(g, c)] for c in X) for g in G3}
    F = {k: [fT(double(tables[tabs[k]]), c) for c in X] for k in range(16)}
    inv = all(F[tperm[g][k]][actX[g][x]] == F[k][x] for g in G3 for k in range(16) for x in range(84))
    check("A1", inv, "号积关系 R 为 G-不变")
    out(f"A1 每张表上 f_T=+1 的构形数：{sorted(Counter(sum(v == 1 for v in F[k]) for k in range(16)).items())}")

    # G-轨道 on X × 某一手征的 8 张表
    e = tuple(range(8))
    h = [g for g in G3 if actX[g][0] == 0 and g != e][0]
    rep = {}
    for g in G3:
        rep.setdefault(actX[g][0], g)
    auts = [tuple(actX[rep[x]][y] for x in range(84)) for y in range(84) if actX[h][y] == y]
    # Klein 剖分（与 same84_beyond_transitivity 同构造）
    R7 = S7 = None
    for a in G3:
        if m.order(a) != 3:
            continue
        for b in G3:
            if m.order(b) == 7 and m.order(m.compose(a, b)) == 2 and len(m.generated([a, b])) == 168:
                R7, S7 = a, b; break
        if R7:
            break
    Z = m.compose(R7, S7)
    def cyc(g):
        k, x, sg = m.order(g), e, []
        for _ in range(k):
            sg.append(x); x = m.compose(g, x)
        return sg
    def cosets(sub):
        cs, sn = [], set()
        for g in G3:
            if g in sn:
                continue
            c = frozenset(m.compose(g, s) for s in sub); sn |= c; cs.append(c)
        return cs
    Vk, Ek = cosets(cyc(S7)), cosets(cyc(Z))
    vof = {g: k for k, c in enumerate(Vk) for g in c}
    eof = {g: k for k, c in enumerate(Ek) for g in c}
    actE = {g: tuple(eof[m.compose(g, next(iter(c)))] for c in Ek) for g in G3}
    edge_v = [sorted({vof[g] for g in c}) for c in Ek]
    def sylow_of_vertex(k):
        g = next(iter(Vk[k]))
        return frozenset(m.compose(m.compose(g, s), m.inverse(g)) for s in cyc(S7))
    hk = [g for g in G3 if m.compose(m.compose(g, Z), m.inverse(g)) == h][0]
    e0 = eof[hk]
    base = tuple(actE[rep[x]][e0] for x in range(84))
    isos = [tuple(base[a[x]] for x in range(84)) for a in auts]

    for ci, ch in enumerate(chir):
        # 表 ↦ Sylow-7（稳定子里的 7 阶子群）
        def syl(k):
            st = [g for g in G3 if tperm[g][k] == k]
            g7 = [x for x in st if m.order(x) == 7][0]
            return frozenset(cyc(g7))
        tab_of_syl = {syl(k): k for k in ch}
        pairs = [(x, k) for x in range(84) for k in ch]
        orbs, sn = [], set()
        for p in pairs:
            if p in sn:
                continue
            o = {(actX[g][p[0]], tperm[g][p[1]]) for g in G3}; sn |= o; orbs.append(frozenset(o))
        oid = {p: i for i, o in enumerate(orbs) for p in o}
        R = frozenset((x, k) for x in range(84) for k in ch if F[k][x] == 1)
        R_orbs = sorted({oid[p] for p in R})
        v4_on = [tuple(sorted({oid[(a[x], k)] for (x, k) in o})) for a in auts for o in orbs]
        v4_trans = len({oid[(a[x], k)] for a in auts for (x, k) in [next(iter(orbs[0]))]}) == len(orbs)
        out(f"A2 手征 {ci}：X×表 轨道 {len(orbs)} 条、大小 {sorted(len(o) for o in orbs)} · R 占轨道 {R_orbs}（|R|={len(R)}）· V₄ 在轨道上传递 {v4_trans}")
        for i, phi in enumerate(isos):
            inv_phi = {phi[x]: x for x in range(84)}
            K = frozenset((inv_phi[ed], tab_of_syl[sylow_of_vertex(v)]) for ed in range(84) for v in edge_v[ed])
            K_orbs = sorted({oid[p] for p in K})
            out(f"   A3 同构{i}：Klein 边—端点关联落轨道 {K_orbs}（|K|={len(K)}）· 等于 R：{K == R} · 含于 R：{K <= R}")

    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
