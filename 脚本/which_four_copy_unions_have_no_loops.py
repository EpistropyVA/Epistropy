"""
which_four_copy_unions_have_no_loops.py

算什么：`does_the_cone_mv_boundary_equal_the_class_mv_boundary.py` M5 断口——35 种 4＋4 劈法中
        16 种取 rank[H₁(I)→H₁(C₊)⊕H₁(C₋)] ＝ 0（ε 1 ＋ 混合 15）。本脚本把该秩换成两半自身的量，
        再按拷贝组合型给 70 个 4-份并分型。

        闭式（运行前由正合性推出）：MV 列 H₁(I) → H₁(C₊)⊕H₁(C₋) → H₁(K) → H̃₀(I)，H₁(K) ＝ 0
        ⟹ 该映射满 ⟹ rank ＝ b₁(C₊) ＋ b₁(C₋)；H₁(I) ＝ dim Z/B ＋ b₁(C₊) ＋ b₁(C₋)
        （秩–零化度：核记跨类 2D 侧，像记两半 1D 侧，同 `谱序列 ⟦锚:容量桶|im两本账⟧` 的分账形状）。

        拷贝型：拷贝 b ＝ (轴 i ∈ {0..3}, 号 ±)。4-份集 S 的型 ＝ (p, 号分布)，p ＝ S 中两号俱全的轴数。

辖域：面集同上游（`is_the_class_intersection_a_sphere_with_eight_holes.py` 转手）；𝔽₂；
      4-份集全量 70 个、劈法全量 35 种。

预注册（运行前写）：
  P1 rank[H₁(I)→两侧] ＝ b₁(C₊) ＋ b₁(C₋)，35/35。
     FAIL 格：任一劈法不等（则 H₁(K) ＝ 0 读错或正合位置读错）。
     对手模型：「rank 由交界大小定」——F(I) ＝ 16 处 rank 有 0 与 2 两值，已被上游读数判死，此处不再设格。
  P2 H₁(I) ＝ dim Z/B ＋ b₁(C₊) ＋ b₁(C₋)，35/35。FAIL 格：任一不等。
  P3 b₁(并) 只依赖拷贝型 (p, 号分布)：同型内 b₁ 恒同。FAIL 格：某型内出现两个 b₁ 值
     （则 b₁ 不是组合型的函数，还依赖拷贝的具体位置）。
探索（非预注册，照报）：每型的 b₁ 与个数；rank 0 的 16 种劈法落在哪些型。
"""
import io
import itertools
import contextlib
import runpy
from collections import Counter, defaultdict

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "which_four_copy_unions_have_no_loops_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def main():
    g = runpy.run_path(BASE + "is_the_class_intersection_a_sphere_with_eight_holes.py")
    src = io.open(g["SRC"], encoding="utf-8").read()
    h = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src[:src.index("for k in range(2, 9):")], g["SRC"], "exec"), h)
    FACES_OF, lab = h["FACES_OF"], h["ns"]["lab"]
    Cx, rank = g["Cx"], g["rank"]
    AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    Z0 = next(x for x in range(8) if lab[x] == (0, 0, 0))
    sg = {}
    for b in range(8):
        d = h["ns"]["loc_B"](b, Z0)[1:]
        for i, t in enumerate(AX):
            if d == t:
                sg[b] = (i, 1)
            if tuple(-x for x in d) == t:
                sg[b] = (i, -1)
    assert sorted(sg.values()) == sorted((i, s) for i in range(4) for s in (1, -1))

    def ctype(S):
        ax = Counter(sg[b][0] for b in S)
        p = sum(1 for v in ax.values() if v == 2)
        signs = Counter(sg[b][1] for b in S)
        return (p, tuple(sorted(signs.values(), reverse=True)))

    def union(S):
        return Cx(set().union(*(FACES_OF[b] for b in S)))

    b1 = {}
    for S in itertools.combinations(range(8), 4):
        b1[S] = union(S).betti()[1]
    bytype = defaultdict(list)
    for S, v in b1.items():
        bytype[ctype(S)].append(v)
    p3 = all(len(set(v)) == 1 for v in bytype.values())
    log("4-份并按拷贝型 (p, 号分布)：")
    for t in sorted(bytype):
        log(f"  p {t[0]} · 号 {t[1]} · ×{len(bytype[t]):2d} · b₁ {sorted(set(bytype[t]))}")
    log(f"P3 b₁ 只依赖拷贝型 —— {'PASS' if p3 else 'FAIL'}")

    FK = sorted({tuple(sorted(f)) for b in range(8) for f in FACES_OF[b]})
    K = Cx(FK)
    assert K.betti()[1] == 0, "H₁(K) ≠ 0，闭式前提失效"

    p1 = p2 = True
    rows = []
    for A in itertools.combinations(range(8), 4):
        if 0 not in A:
            continue
        Bc = tuple(b for b in range(8) if b not in A)
        CA, CB = union(A), union(Bc)
        FI = sorted(set(CA.F) & set(CB.F))
        EI = sorted(set(CA.E) & set(CB.E))
        VI = sorted(set(CA.V) & set(CB.V))
        ei = {e: i for i, e in enumerate(EI)}
        vi = {v: i for i, v in enumerate(VI)}
        d1I = [(1 << vi[e[0]]) | (1 << vi[e[1]]) for e in EI]
        d2I = [sum(1 << ei[tuple(sorted(e))] for e in itertools.combinations(f, 2)) for f in FI]
        r1I, r2I = rank(d1I), rank(d2I)
        b1I = len(EI) - r1I - r2I
        Z1I, piv = [], {}
        for i, v0 in enumerate(d1I):
            v, tag = v0, 1 << i
            while v:
                hh = v.bit_length() - 1
                if hh in piv:
                    pv, pt = piv[hh]
                    v ^= pv
                    tag ^= pt
                else:
                    piv[hh] = (v, tag)
                    break
            if not v:
                Z1I.append(tag)

        def amb(ch, C):
            return sum(1 << C.ei[EI[i]] for i in range(len(EI)) if (ch >> i) & 1)

        BA = [CA.d2(f) for f in CA.F]
        BB = [CB.d2(f) for f in CB.F]
        sh = len(CA.E)
        comb = [amb(z, CA) | (amb(z, CB) << sh) for z in Z1I]
        Bc_ = BA + [x << sh for x in BB]
        rk = rank(Bc_ + comb) - rank(Bc_)          # 在 Z₁(I) 层；B₁(I) 在两侧皆为边界，不入秩
        kerdim = b1I - rk
        bA, bB = b1[A], b1[tuple(sorted(Bc))]
        # dim Z/B 直接算（独立于上式）：dim Z₂(K) − dim(Z₂(A)+Z₂(B))
        fK = {f: i for i, f in enumerate(FK)}

        def z2(C):
            out, pv2 = [], {}
            for i, v0 in enumerate(C.d2(f) for f in C.F):
                v, tag = v0, 1 << i
                while v:
                    hh = v.bit_length() - 1
                    if hh in pv2:
                        a, t = pv2[hh]
                        v ^= a
                        tag ^= t
                    else:
                        pv2[hh] = (v, tag)
                        break
                if not v:
                    out.append(sum(1 << fK[C.F[j]] for j in range(len(C.F)) if (tag >> j) & 1))
            return out

        zoverB = len(z2(K)) - rank(z2(CA) + z2(CB))
        ok1 = rk == bA + bB
        ok2 = b1I == zoverB + bA + bB
        p1 &= ok1
        p2 &= ok2
        kind = "ε" if ctype(A) == (0, (4,)) else ("轴对" if ctype(A)[0] == 2 else "混合")
        rows.append((kind, ctype(A), ctype(Bc), b1I, zoverB, bA, bB, rk))
    log(f"P1 rank ＝ b₁(C₊)＋b₁(C₋) 35/35 —— {'PASS' if p1 else 'FAIL'}")
    log(f"P2 H₁(I) ＝ Z/B ＋ b₁(C₊) ＋ b₁(C₋) 35/35 —— {'PASS' if p2 else 'FAIL'}")
    log("探索：35 种劈法按（两半拷贝型）分组：")
    for k, n in sorted(Counter(rows).items(), key=lambda kv: (kv[0][7], kv[0][0])):
        log(f"  ×{n:2d} {k[0]:3s} 型 {k[1]}｜{k[2]} · H₁(I) {k[3]} · Z/B {k[4]} · b₁ {k[5]}＋{k[6]} · rank {k[7]}")
    log(f"总判 : {'PASS' if p1 and p2 and p3 else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
