# -*- coding: utf-8 -*-
"""带生成的擦除：擦掉一部分后，结构按自己的生成规则能不能补回，补回的是不是同一个。

算什么
  P7  Fano 自愈：𝔽₂³ 的 7 个非零向量擦掉子集 E（全部 2⁷ 种），余下点在线规则（两点定第三点 a⊕b）下取闭包；
      按 |E| 分行：闭包回到全 7 点的个数 · 回不到的剩下什么（线／点／空）· 回不到的要添几个新点才回到 Fano 型
      （新点两种来源：(a) 𝔽₂³ 内、原张成之外；(b) 𝔽₂⁴ 中第 4 位为 1 的向量，即原空间之外的新 S⁰）。
      对照行：Hamming [7,4,3] 码擦掉 E 位能否由其余位唯一恢复；另列 [7,3,4] 单纯形码（Hamming 的对偶）同一问句。
      空规则对照（须几乎全不回）：无生成规则时只有 E = ∅ 回到全 7 点。
  P7′ 序侧对应（臂加）：锥塔 T_n 擦 v_k 后按生成规则（锥顶连前面全部）补一个新顶；von Neumann 序数 n 擦 k 后
      Mostowski 塌缩再取一次后继。读：补回 ≅ 原结构？逐点相同？
  P8  握手伙伴的替补：固定一张标号 Fano F（7 点上 STS(7)），与它无公共三元组的 STS(7)（伙伴）；复算 8 个；
      禁掉一个后余几个可配；伙伴两两共几个块；在 Stab_{S7}(F)（168）下轨道；有无不平凡的不变「相邻」；
      F ∪ 伙伴 = 14 个三角形是否为环面 T²（β = (1,2,1)）。

辖域
  𝔽₂ 精确；点 = 整数位掩码；群作用穷举 S₇（5040）。P8 的「当前配对」框架未指定是哪一个（W² ⟦锚:C2层不自闭合⟧ 卡只写
  「另一个 STS(7)，共 8 个」）⟹ 取伙伴表第一个；若 168 在 8 个伙伴上可迁，取哪个不影响读数。

预注册
  P7 主线程手算预期（照录）：|E| ≤ 3 时 7／21／35 种全部自己补回；|E| ＝ 4 时 28/35 补回，补不回的 7 种恰是剩下一条线；
     |E| ＝ 5 须添 1 个、|E| ＝ 6 须添 2 个，添后都回到 Fano。Hamming 对照：|E| ＝ 3 时 28/35；两者读数预期不同。
     臂加：|E| ＝ 7 须添 3 个；|E| ＝ 5 剩下的是线（21 种）、|E| ＝ 6 剩下的是点（7 种）；
           点集闭包计数 = [7,3,4] 单纯形码的擦除可恢复计数（闭包成功 ⟺ 余集张满 ⟺ 单纯形码在余位上单射）；
           Hamming 可恢复 ⟺ E 在 Fano 拟阵中独立；闭包成功 ⟺ E 在对偶拟阵中独立 —— 两者是一对对偶拟阵的独立集计数。
           会 FAIL 的格：任一 |E| 行计数与上不符；空规则对照出现 E ≠ ∅ 回到全 7 点。
  P7′ 臂加：锥塔补回 ≅ T_n（新顶在最高级，不在被擦的级）；von Neumann 补回与 n 逐元素相同（内容定元素）。
  P8 预期（照录）：余 7 个，8 个伙伴在该群下单轨道。
     臂加：伙伴两两恰共 1 个块；28 个非 F 三元组各恰属 2 个伙伴（伙伴对 ↔ 非 F 三元组一一对应）；
           168 在伙伴上 2-可迁 ⟹ 不变「相邻」只有空图与完全图；禁掉一个后，其稳定子（21）在余 7 个上单轨道（无典范替补）；
           F ∪ 每个伙伴 = T²。证伪臂：同一轨道计数器用平凡群须给 8 个轨道；F 与全部 29 个其他 Fano 的共块数须不止一种值。

运行：python -X utf8 does_an_erased_structure_regrow_under_its_own_generation_rule.py
"""
import os
from collections import Counter, defaultdict
from itertools import combinations, permutations

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []
GATES = []


def say(s=""):
    print(s)
    OUT.append(s)


def gate(name, ok, note=""):
    GATES.append((name, ok))
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {note}" if note else ""))


def rank_f2(vs):
    basis = {}
    for v in vs:
        while v:
            p = v.bit_length() - 1
            if p in basis:
                v ^= basis[p]
            else:
                basis[p] = v
                break
    return len(basis)


def closure(R, rule=True):
    C = set(R)
    if not rule:
        return C
    while True:
        new = {a ^ b for a in C for b in C if a != b} - C - {0}
        if not new:
            return C
        C |= new


def is_fano(C):
    """7 点、线 = {a,b,a⊕b} 全在 C 内；每对点恰在一条线上（STS(7) 唯一 ⟹ ≅ Fano）。"""
    if len(C) != 7 or 0 in C:
        return False
    lines = {frozenset((a, b, a ^ b)) for a in C for b in C if a != b and (a ^ b) in C}
    if len(lines) != 7:
        return False
    return all(sum(1 for L in lines if a in L and b in L) == 1 for a, b in combinations(C, 2))


PTS = list(range(1, 8))
LINES = {frozenset((a, b, a ^ b)) for a in PTS for b in PTS if a != b}


def kind(C):
    if len(C) == 7:
        return "全7"
    if len(C) == 3 and frozenset(C) in LINES:
        return "线"
    if len(C) == 1:
        return "点"
    if len(C) == 0:
        return "空"
    return f"其他{len(C)}"


def p7():
    say("═" * 100)
    say("P7 Fano 自愈 · 擦 E ⊆ 7 点，余点在 a,b ↦ a⊕b 下取闭包")
    say("═" * 100)
    say("|E| | 种数 | 闭包回全7 | 回不到：剩下 | (a) 𝔽₂³ 内补：最少添几个 · 添后 ≅Fano · 与原 7 点逐点同 | (b) 𝔽₂³ 外补（𝔽₂⁴ 第4位=1）：最少添几个 · ≅Fano · 含原点数")
    rows = {}
    for e in range(8):
        tot = back = 0
        left = Counter()
        need_a, need_b, same_a, fano_a, fano_b, orig_in_b = Counter(), Counter(), set(), set(), set(), Counter()
        for E in combinations(PTS, e):
            R = [p for p in PTS if p not in E]
            tot += 1
            C = closure(R)
            if len(C) == 7:
                back += 1
                continue
            left[kind(C)] += 1
            # (a) add from F2^3 outside span: minimal t
            outside = [v for v in PTS if v not in C]
            for t in range(1, 4):
                hits = [W for W in combinations(outside, t) if len(closure(R + list(W))) == 7]
                if hits:
                    # 「任一」检验：张成外任取 t 个线性无关于 C 的向量
                    good = [W for W in combinations(outside, t) if rank_f2(R + list(W)) == 3]
                    need_a[t] += 1
                    fano_a.add(all(is_fano(closure(R + list(W))) for W in good))
                    same_a.add(all(closure(R + list(W)) == set(PTS) for W in good))
                    break
            # (b) add from outside F2^3 (vectors with bit 3 set in F2^4)
            ext = [v for v in range(8, 16)]
            for t in range(1, 4):
                good = [W for W in combinations(ext, t) if rank_f2(R + list(W)) == 3 and is_fano(closure(R + list(W)))]
                if good:
                    need_b[t] += 1
                    fano_b.add(True)
                    orig_in_b[sorted({len(closure(R + list(W)) & set(PTS)) for W in good})[0]] += 1
                    break
        rows[e] = (tot, back, dict(left), dict(need_a), dict(need_b))
        say(f"{e} | {tot} | {back} | {dict(left) or '—'} | {dict(need_a) or '—'} · {fano_a or '—'} · {same_a or '—'} | "
            f"{dict(need_b) or '—'} · {fano_b or '—'} · 原点数 {dict(orig_in_b) or '—'}")
    exp_back = {0: 1, 1: 7, 2: 21, 3: 35, 4: 28, 5: 0, 6: 0, 7: 0}
    gate("P7 |E| ≤ 3 全部自己补回（1/7/21/35）", all(rows[e][1] == rows[e][0] for e in range(4)))
    gate("P7 |E| = 4：28/35 补回，补不回的 7 种恰剩一条线", rows[4][1] == 28 and rows[4][2] == {"线": 7})
    gate("P7 |E| = 5 须添 1 个、|E| = 6 须添 2 个，添后回 Fano（𝔽₂³ 内补）", rows[5][3] == {1: 21} and rows[6][3] == {2: 7})
    gate("P7 臂加 |E| = 7 须添 3 个；|E| = 5 剩线 21、|E| = 6 剩点 7", rows[7][3] == {3: 1} and rows[5][2] == {"线": 21} and rows[6][2] == {"点": 7})
    # 空规则对照
    nb = sum(1 for e in range(1, 8) for E in combinations(PTS, e) if len(closure([p for p in PTS if p not in E], rule=False)) == 7)
    gate("P7 空规则对照：无生成规则时 E ≠ ∅ 回到全 7 点的个数 = 0", nb == 0)

    # Hamming [7,4,3] and simplex [7,3,4]
    say("\n  对照：码上的擦除恢复（位置 i ↔ 非零向量 i；E 可恢复 ⟺ 没有非零码字支撑在 E 内）")
    words = range(1 << 7)
    pos = PTS

    def bits(w):
        return [pos[i] for i in range(7) if (w >> i) & 1]

    ham = [w for w in words if (lambda S: (0 if not S else __import__('functools').reduce(lambda x, y: x ^ y, S)))(bits(w)) == 0]
    # simplex code = row space of H (3×7, columns = vectors 1..7)
    simp = set()
    for m in range(8):
        w = 0
        for i, p in enumerate(pos):
            if bin(m & p).count("1") % 2:
                w |= 1 << i
        simp.add(w)
    say(f"  Hamming 码字数 {len(ham)} · 最小重 {min(bin(w).count('1') for w in ham if w)} · 单纯形码字数 {len(simp)} · 最小重 {min(bin(w).count('1') for w in simp if w)}")
    say("  |E| | Fano 闭包回全7 | [7,3,4] 单纯形码可恢复 | [7,4,3] Hamming 可恢复 | E 在 Fano 拟阵独立 | 余集张满(rank 3)")
    okdual, okham, oksimp = True, True, True
    hamrow = {}
    for e in range(8):
        cl = hm = sp = ind = span = 0
        for E in combinations(range(7), e):
            Em = sum(1 << i for i in E)
            Rv = [pos[i] for i in range(7) if i not in E]
            Ev = [pos[i] for i in E]
            cl += len(closure(Rv)) == 7
            hm += not any(w and (w & ~Em) == 0 for w in ham)
            sp += not any(w and (w & ~Em) == 0 for w in simp)
            ind += rank_f2(Ev) == len(Ev)
            span += rank_f2(Rv) == 3
        hamrow[e] = hm
        say(f"  {e} | {cl} | {sp} | {hm} | {ind} | {span}")
        oksimp &= cl == sp == span
        okham &= hm == ind
    gate("P7 对照：Hamming |E| = 3 可恢复 28/35，与闭包（35/35）读数不同", hamrow[3] == 28)
    gate("P7 臂加：闭包成功计数 = 单纯形码 [7,3,4] 可恢复计数 = 余集张满计数（逐 |E|）", oksimp)
    gate("P7 臂加：Hamming 可恢复计数 = E 在 Fano 拟阵中独立的计数（逐 |E|）", okham)


def vn(n):
    o = frozenset()
    for _ in range(n):
        o = o | {o}
    return o


def cone(faces, v):
    faces = set(faces)
    return faces | {f | {v} for f in faces} | {frozenset({v})}


def p7_order():
    say("\n" + "═" * 100)
    say("P7′（臂加）序侧对应 · 擦一级后按生成规则补一个")
    say("═" * 100)
    import networkx as nx
    from networkx.algorithms import isomorphism as nxiso

    def inc(faces):
        G = nx.Graph()
        fs = [f for f in faces if not any(f < g for g in faces)]
        for v in set().union(*faces):
            G.add_node(("v", v), d=0)
        for i, F in enumerate(fs):
            G.add_node(("f", i), d=1)
            for v in F:
                G.add_edge(("f", i), ("v", v))
        return G

    K0 = {frozenset({(0, 0, 0)}), frozenset({(1, 1, 1)})}  # S⁰
    ok_iso, ok_top, ok_vn = True, True, True
    for n in range(2, 6):
        T = set(K0)
        for j in range(1, n + 1):
            T = cone(T, f"v{j}")
        for k in range(1, n + 1):
            D = {f for f in T if f"v{k}" not in f}
            R = cone(D, "w")  # 生成规则：新顶连前面全部
            G1, G2 = inc(R), inc(T)
            iso_ = nxiso.GraphMatcher(G1, G2, node_match=lambda a, b: a["d"] == b["d"]).is_isomorphic()
            ok_iso &= iso_
            # 新顶 w 的级：它连前面全部 ⟹ 位于最高级（lk w = 全部其余）
            ok_top &= {f - {"w"} for f in R if "w" in f and len(f) > 1} == D
        for k in range(n):
            S = vn(n) - {vn(k)}
            memo = {}

            def pi(x):
                if x not in memo:
                    memo[x] = frozenset(pi(y) for y in x if y in S)
                return memo[x]

            coll = frozenset(pi(x) for x in S)
            regrown = coll | {coll}
            ok_vn &= regrown == vn(n)
    say("  锥塔（K0 = S⁰，n = 2..5，全 k）：擦 v_k 后补一个连前面全部的新顶 w")
    gate("P7′ 锥塔补回 ≅ T_n", ok_iso)
    gate("P7′ 补回的新顶 w 在最高级（lk w = 擦后整体），不在被擦的第 k 级", ok_top, "逐点：w ≠ v_k，同构由重新编号给出")
    gate("P7′ von Neumann：擦 k → Mostowski 塌缩 → 后继一次 = 序数 n（逐元素相同）", ok_vn, "n = 2..5 全 k")


def p8():
    say("\n" + "═" * 100)
    say("P8 握手伙伴的替补 · 7 点上 STS(7)")
    say("═" * 100)
    pts = range(7)
    triples = [frozenset(t) for t in combinations(pts, 3)]
    fanos = [frozenset(b) for b in combinations(triples, 7)
             if all(sum(1 for t in b if a in t and c in t) == 1 for a, c in combinations(pts, 2))]
    say(f"  标号 Fano（STS(7)）总数 {len(fanos)}")
    # F = the F2^3 line system relabelled 1..7 -> 0..6
    F = frozenset(frozenset(p - 1 for p in L) for L in LINES)
    assert F in fanos
    partners = [P for P in fanos if not (P & F)]
    say(f"  F = 𝔽₂³ 线系（点 i ↔ 向量 i+1）· 伙伴数 {len(partners)}")
    gate("P8 复算：每个 Fano 有 8 个伙伴（以 F 为例）；全体无公共块对 120",
         len(partners) == 8 and sum(1 for a, b in combinations(fanos, 2) if not (a & b)) == 120)
    # torus check
    def betti_tri(tris):
        V = sorted(set().union(*tris))
        E = sorted({frozenset(e) for t in tris for e in combinations(sorted(t), 2)}, key=sorted)
        ei = {e: i for i, e in enumerate(E)}
        vi = {v: i for i, v in enumerate(V)}

        def rk(rows):
            basis = {}
            for v in rows:
                while v:
                    p = v.bit_length() - 1
                    if p in basis:
                        v ^= basis[p]
                    else:
                        basis[p] = v
                        break
            return len(basis)
        r1 = rk([(1 << vi[a]) | (1 << vi[b]) for a, b in (sorted(e) for e in E)])
        r2 = rk([sum(1 << ei[frozenset(e)] for e in combinations(sorted(t), 2)) for t in tris])
        return (len(V) - r1, len(E) - r1 - r2, len(tris) - r2)
    tor = [betti_tri(list(F) + list(P)) for P in partners]
    gate("P8 F ∪ 每个伙伴 = 14 个三角形，β = (1,2,1)（环面 T²）", all(t == (1, 2, 1) for t in tor), f"{Counter(tor)}")
    # stabiliser of F in S7
    perms = list(permutations(range(7)))
    act = lambda g, B: frozenset(frozenset(g[x] for x in t) for t in B)
    G = [g for g in perms if act(g, F) == F]
    gate("P8 Stab_{S7}(F) 阶 168", len(G) == 168)
    idx = {P: i for i, P in enumerate(partners)}

    def orbits(group, items):
        seen, orbs = set(), []
        for it in items:
            if it in seen:
                continue
            o = {act(g, it) for g in group}
            orbs.append(o)
            seen |= o
        return orbs
    orbs = orbits(G, partners)
    gate("P8 8 个伙伴在 168 下单轨道", len(orbs) == 1 and len(orbs[0]) == 8)
    orbs_triv = orbits([tuple(range(7))], partners)
    gate("P8 证伪臂：同一轨道计数器用平凡群给 8 个轨道", len(orbs_triv) == 8)
    # 2-transitivity: orbits on ordered pairs
    pairs = [(a, b) for a in partners for b in partners if a != b]
    seenp, npo = set(), 0
    for a, b in pairs:
        if (a, b) in seenp:
            continue
        npo += 1
        seenp |= {(act(g, a), act(g, b)) for g in G}
    say(f"  168 在伙伴有序对上的轨道数 {npo}（1 ⟹ 2-可迁 ⟹ 不变相邻关系只有空图与完全图）")
    gate("P8 臂加：168 在 8 个伙伴上 2-可迁", npo == 1)
    # common blocks among partners
    cb = Counter(len(a & b) for a, b in combinations(partners, 2))
    say(f"  伙伴两两共块数分布 {dict(cb)}")
    gate("P8 臂加：伙伴两两恰共 1 个块", cb == Counter({1: 28}))
    nonF = [t for t in triples if t not in F]
    cover = Counter(sum(1 for P in partners if t in P) for t in nonF)
    gate("P8 臂加：28 个非 F 三元组各恰属 2 个伙伴（伙伴对 ↔ 非 F 三元组一一对应）", cover == Counter({2: 28}), f"{dict(cover)}")
    allcb = Counter(len(F & P) for P in fanos if P != F)
    say(f"  对照：F 与其余 29 个 Fano 的共块数分布 {dict(allcb)}")
    gate("P8 证伪臂：F 与其他 Fano 的共块数不止一种值（伙伴间恒 1 不是计数器伪影）", len(allcb) > 1)
    # forbid one partner
    cur = partners[0]
    rest = [P for P in partners if P != cur]
    still_ok = all(not (P & F) for P in rest)
    shared = Counter(len(P & cur) for P in rest)
    H = [g for g in G if act(g, cur) == cur]
    orbs_rest = orbits(H, rest)
    say(f"  禁掉伙伴 #0：余 {len(rest)} 个，皆与 F 无公共块 {still_ok}；各与被禁者共块数 {dict(shared)}；"
        f"Stab(F, 被禁者) 阶 {len(H)}，在余 {len(rest)} 个上轨道 {[len(o) for o in orbs_rest]}")
    gate("P8 禁掉当前配对后余 7 个可配", len(rest) == 7 and still_ok)
    gate("P8 臂加：Stab(F, 被禁者) = 21，在余 7 个上单轨道（无典范替补）", len(H) == 21 and len(orbs_rest) == 1)
    # A7 classes
    even = [g for g in perms if sum(1 for i in range(7) for j in range(i + 1, 7) if g[i] > g[j]) % 2 == 0]
    A7F = {act(g, F) for g in even}
    say(f"  A7 下 F 所在类大小 {len(A7F)}；8 个伙伴中与 F 同 A7 类的 {sum(1 for P in partners if P in A7F)} 个")


def main():
    p7()
    p7_order()
    p8()
    say("\n" + "=" * 100)
    say("闸汇总")
    for n, ok in GATES:
        say(f"  {'PASS' if ok else 'FAIL'}  {n}")
    with open(os.path.join(HERE, os.path.splitext(os.path.basename(__file__))[0] + "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
