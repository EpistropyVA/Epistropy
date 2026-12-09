"""do_legal_centers_change_under_orbit_length_gate.py

算什么
    `which_centers_can_the_next_cycle_read.py` 把归一化闸操作化为「S 的集稳定子中有子群在 S 上正则作用」。
    归一化闸判据现为「对称平均分母 ＝ 轨道长；以 |G| 作分母合法 ⟺ 作用自由」
    （边界层析 ⟦锚:中线分母即轨道长⟧）⟹ S 的心合法 ⟺ S 是其集稳定子的单一轨道（传递，不要求自由）。
    本脚本在同一 255 子集 × 两群（AGL(3,2) 1344 · B3 48）上按「传递」重判，逐 k 与「正则」对账。

辖域
    𝔽₂³ 的全部 255 个非空子集 × 两群，穷举。群与子集构造从原脚本逐字搬（同一编码 x ↦ (x>>2,x>>1,x)&1）。

预注册（先写后跑）
    T1  每个 k：正则合法 ⊆ 传递合法（正则 ⟹ 传递）。FAIL 格：某 S 正则合法而非传递。
    T2  合法分母素数集不变：AGL {2,3,7} · B3 {2,3} · k＝5 两群皆不合法
        （传递于 k 点 ⟹ k 整除稳定子阶，而 5 ∤ 1344、5 ∤ 48）。FAIL 格：任一不等。
    读数  逐 k 报「传递合法」与「正则合法」的计数之差，及差集样例。不设预期值。
    ARM（证伪臂）S₄ 作用于正四面体 6 条棱：传递判 True、正则判 False。
        FAIL 格：两判相同 ⟹ 对账工具分不出「传递而非正则」，差为 0 的读数无效。
结果写 do_legal_centers_change_under_orbit_length_gate_results.txt（同目录），首行为判词。
"""
import io
import os
from itertools import product, permutations, combinations
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "do_legal_centers_change_under_orbit_length_gate_results.txt")
LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


pts = list(range(8))


def vec(x): return ((x >> 2) & 1, (x >> 1) & 1, x & 1)
def num(v): return v[0] << 2 | v[1] << 1 | v[2]


def apply(M, b, x):
    v = vec(x)
    return num(tuple((sum(M[i][j] * v[j] for j in range(3)) + b[i]) % 2 for i in range(3)))


def invertible(M):
    return len({tuple(sum(M[i][j] * v[j] for j in range(3)) % 2 for i in range(3)) for v in product([0, 1], repeat=3)}) == 8


AGL = set()
for rows in product(product([0, 1], repeat=3), repeat=3):
    if not invertible(rows):
        continue
    for b in product([0, 1], repeat=3):
        AGL.add(tuple(apply(rows, b, x) for x in pts))
B3 = set()
for perm in permutations(range(3)):
    M = tuple(tuple(1 if perm[i] == j else 0 for j in range(3)) for i in range(3))
    for b in product([0, 1], repeat=3):
        B3.add(tuple(apply(M, b, x) for x in pts))
assert len(AGL) == 1344 and len(B3) == 48


def compose(g, h, dom): return tuple(g[h[x]] for x in dom)


def closure(gens, dom):
    e = tuple(dom)
    grp = {e}
    frontier = [e]
    while frontier:
        nxt = []
        for a in frontier:
            for g in gens:
                c = compose(g, a, dom)
                if c not in grp:
                    grp.add(c)
                    nxt.append(c)
        frontier = nxt
    return grp


def restricted_stab(G, S):
    Sset = set(S)
    return {tuple(g[x] for x in S) for g in G if all(g[x] in Sset for x in S)}


def is_transitive(R, S):
    # R: restrictions of the stabiliser to S, as tuples indexed like S
    return len({r[0] for r in R}) == len(S)


def has_regular_subgroup(R, S):
    k = len(S)
    idx = {s: i for i, s in enumerate(S)}
    perms = [tuple(idx[y] for y in r) for r in R]  # permutations of range(k)
    dom = list(range(k))
    reps = list(set(perms))
    seen = set()
    for gens in [(g,) for g in reps] + list(combinations(reps, 2)):
        H = frozenset(closure(gens, dom))
        if H in seen or len(H) != k:
            continue
        seen.add(H)
        if len({h[0] for h in H}) == k:
            return True
    return False


def primes(n):
    return {p for p in range(2, n + 1) if n % p == 0 and all(p % q for q in range(2, p))}


def main():
    log("Legal centers in F_2^3: transitive (orbit-length gate) vs regular (old operationalisation)")
    v = {"T1": True, "T2": True, "ARM": True}
    lp = {}
    for name, G in (("AGL(3,2)", AGL), ("B3", B3)):
        tr_c, rg_c = Counter(), Counter()
        diff = {}
        lp[name] = set()
        for mask in range(1, 256):
            S = [x for x in pts if mask >> x & 1]
            k = len(S)
            R = restricted_stab(G, S)
            tr = is_transitive(R, S)
            rg = True if k in (1, 8) and tr else has_regular_subgroup(R, S)
            if rg and not tr:
                v["T1"] = False
            tr_c[k] += tr
            rg_c[k] += rg
            if tr and not rg:
                diff.setdefault(k, []).append(S)
            if tr and k > 1:
                lp[name] |= primes(k)
        log(f"== {name}")
        for k in range(1, 9):
            ex = diff.get(k, [])
            log(f"   k={k}: transitive-legal {tr_c[k]} · regular-legal {rg_c[k]} · difference {len(ex)}"
                + (f" e.g. {ex[:3]}" if ex else ""))
        log(f"   legal denominators' primes (transitive): {sorted(lp[name])} ; k=5 legal count {tr_c[5]}")
        if name == "AGL(3,2)":
            v["T2"] &= lp[name] == {2, 3, 7} and tr_c[5] == 0
        else:
            v["T2"] &= lp[name] == {2, 3} and tr_c[5] == 0

    # ARM: S4 on the 6 edges of a tetrahedron
    verts = range(4)
    edges = list(combinations(verts, 2))
    S4 = []
    for p in permutations(verts):
        S4.append(tuple(edges.index(tuple(sorted((p[a], p[b])))) for a, b in edges))
    E = list(range(6))
    tr = is_transitive(set(S4), E)
    rg = has_regular_subgroup(set(S4), E)
    v["ARM"] = tr and not rg
    log(f"ARM S4 on tetrahedron edges: transitive {tr} · regular subgroup {rg} (must be True, False)")

    head = "VERDICT: " + ("ALL PASS" if all(v.values()) else "FAIL") + " -- " + " · ".join(
        f"{k} {'PASS' if x else 'FAIL'}" for k, x in v.items())
    log("")
    log(head)
    with io.open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join([head] + LOG) + "\n")


if __name__ == "__main__":
    main()
