"""
do_same_sign_copies_fill_each_others_loops.py

算什么：`which_four_copy_unions_have_no_loops.py` 读数——4-份并 b₁ 只看核线号之积与对径对数 ν（号 3:1 ⟹ 2 · 号积＋
        且 ν≤1 ⟹ 0 · ν＝2 ⟹ 1），`is_two_the_three_contacts_minus_one.py` 读数 b₁(三份同号) ＝ 0（32/32），机制未判
        （W³「同号拷贝互填环面圈」按住不焊）。本脚本取 2-份、3-份并全量：
        (i) 各型 (b₀, b₁, b₂)（𝔽₂ 与 ℚ 两读）；
        (ii) 每对 A、B：包含像 rank i_*(H₁(A) → H₁(A∪B))，与交 I ＝ A∩B 的 (b₀, b₁) 及面数。

辖域：面集同 `does_the_handshake_live_in_no_single_copy.py`（FACES_OF，8 份拷贝）；复形 ＝ 面集闭包；拷贝型 ＝
      (号分布, ν, 是否含对径对)。全量：28 对、56 个三元组。

预注册（运行前写）：
  P1 同号对：i_* ＝ 0（B 把 A 的两条环面圈全填掉），12/12，ℚ 与 𝔽₂ 同读。
     FAIL 格：秩 ≥ 1。⚠ 若 FAIL，「互填」须降为三份协作（U₃ 才填满），照报。
存活闸：单份拷贝 (b₀,b₁,b₂) ＝ (1,2,1) 8/8（W³ ⑥）；A∪A 的 i_* 秩 ＝ 2。
探索（非预注册，照报）：异号对、三元组各型的 b 向量；交 I 的形状。
追加（P1 读数出来后、P2 运行前写）：
  P2 号 2:2 的 4-份并 U ＝ P ∪ Q（P、Q 为两个同号对，b₁ ＝ 0）：MV 预言 b₁(U) ＝ b₀(P∩Q) − 1；且 ν ＝ 2 ⟹ b₀(P∩Q) ＝ 2，
     ν ≤ 1 ⟹ 1。36/36。FAIL 格：任一并 b₁(U) ≠ b₀(P∩Q) − 1，或 b₀(P∩Q) 不只看 ν。
     ⟹ 推论（若 PASS）：ν ＝ 2 的圈经两接触分支，任一单份拷贝的环面圈都不是它；附测：4 份各自 i_* 之和秩 ＝ 0。
"""
import io
import itertools
from collections import Counter

import runpy
import contextlib

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "do_same_sign_copies_fill_each_others_loops_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def rank2(vs):
    piv = {}
    for v in vs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    return len(piv)


class Cx:
    def __init__(self, faces):
        self.F = sorted({tuple(sorted(f)) for f in faces})
        self.E = sorted({e for f in self.F for e in itertools.combinations(f, 2)})
        self.V = sorted({v for f in self.F for v in f})
        self.ei = {e: i for i, e in enumerate(self.E)}
        self.vi = {v: i for i, v in enumerate(self.V)}
        self.d1 = [(1 << self.vi[a]) | (1 << self.vi[b]) for a, b in self.E]
        self.d2 = [sum(1 << self.ei[e] for e in itertools.combinations(f, 2)) for f in self.F]

    def betti2(self):
        r1, r2 = rank2(self.d1), rank2(self.d2)
        return (len(self.V) - r1, len(self.E) - r1 - r2, len(self.F) - r2)

    def bettiQ(self):
        from sympy import zeros
        D1 = zeros(len(self.V), len(self.E))
        for j, (a, b) in enumerate(self.E):
            D1[self.vi[a], j] = -1
            D1[self.vi[b], j] = 1
        D2 = zeros(len(self.E), len(self.F))
        for j, (a, b, c) in enumerate(self.F):
            D2[self.ei[(b, c)], j] += 1
            D2[self.ei[(a, c)], j] -= 1
            D2[self.ei[(a, b)], j] += 1
        r1, r2 = D1.rank(), D2.rank()
        return (len(self.V) - r1, len(self.E) - r1 - r2, len(self.F) - r2), D1, D2

    def z1_basis2(self):
        """𝔽₂ 上 Z₁ 的基（边位掩码）。"""
        out, piv = [], {}
        for i, v0 in enumerate(self.d1):
            v, tag = v0, 1 << i
            while v:
                h = v.bit_length() - 1
                if h in piv:
                    pv, pt = piv[h]
                    v ^= pv
                    tag ^= pt
                else:
                    piv[h] = (v, tag)
                    break
            if not v:
                out.append(tag)
        return out


def incl_rank2(A, U):
    """rank of H₁(A;𝔽₂) → H₁(U;𝔽₂)。"""
    Z = A.z1_basis2()
    img = []
    for z in Z:
        w = 0
        for i in range(len(A.E)):
            if (z >> i) & 1:
                w |= 1 << U.ei[A.E[i]]
        img.append(w)
    BU = U.d2
    return rank2(BU + img) - rank2(BU)


def incl_rankQ(A, U):
    from sympy import Matrix, zeros
    (_, _, _), D1A, _ = A.bettiQ()
    (_, _, _), _, D2U = U.bettiQ()
    Z = D1A.nullspace()
    if not Z:
        return 0
    M = zeros(len(U.E), len(Z))
    for k, z in enumerate(Z):
        for i in range(len(A.E)):
            M[U.ei[A.E[i]], k] = z[i]
    return Matrix.hstack(D2U, M).rank() - D2U.rank()


def main():
    g0 = runpy.run_path(BASE + "is_the_class_intersection_a_sphere_with_eight_holes.py")
    src = io.open(g0["SRC"], encoding="utf-8").read()
    h = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src[:src.index("for k in range(2, 9):")], g0["SRC"], "exec"), h)
    FACES_OF, lab = h["FACES_OF"], h["ns"]["lab"]
    AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    Z0 = next(x for x in range(8) if lab[x] == (0, 0, 0))
    eps, axis = {}, {}
    for b in range(8):
        d = h["ns"]["loc_B"](b, Z0)[1:]
        for i, t in enumerate(AX):
            if d == t:
                eps[b], axis[b] = 1, i
            if tuple(-c for c in d) == t:
                eps[b], axis[b] = -1, i
    assert len(eps) == 8
    FS = {b: {tuple(sorted(f)) for f in FACES_OF[b]} for b in range(8)}

    def ctype(S):
        sc = tuple(sorted(Counter(eps[x] for x in S).values(), reverse=True))
        ax = Counter(axis[x] for x in S)
        nu = sum(1 for v in ax.values() if v == 2)
        return (f"号{sc}", f"ν{nu}")

    single = Counter(Cx(FS[b]).betti2() for b in range(8))
    A0 = Cx(FS[0])
    live = single == Counter({(1, 2, 1): 8}) and incl_rank2(A0, A0) == 2
    log(f"存活闸（单份 (1,2,1) 8/8 · 自含 i_* 秩 2）—— {'PASS' if live else 'FAIL'} · {dict(single)}")

    pair_rows = Counter()
    p1 = True
    for a, b in itertools.combinations(range(8), 2):
        U = Cx(FS[a] | FS[b])
        A, B = Cx(FS[a]), Cx(FS[b])
        bq, _, _ = U.bettiQ()
        b2 = U.betti2()
        ia2, ib2 = incl_rank2(A, U), incl_rank2(B, U)
        iaq, ibq = incl_rankQ(A, U), incl_rankQ(B, U)
        IV = set(A.V) & set(B.V)
        IE = set(A.E) & set(B.E)
        IF = set(A.F) & set(B.F)
        Icx_b0 = None
        # 交 I 的 1-骨架连通分支与圈秩（含面时按 2-复形）
        Ifaces = Cx(IF) if IF else None
        verts = sorted(IV)
        vi = {v: i for i, v in enumerate(verts)}
        d1 = [(1 << vi[x]) | (1 << vi[y]) for x, y in IE]
        r1 = rank2(d1)
        r2 = rank2([sum(1 << sorted(IE).index(e) for e in itertools.combinations(f, 2)) for f in IF]) \
            if IF else 0
        Ib = (len(verts) - r1, len(IE) - r1 - r2)
        typ = ctype((a, b))
        pair_rows[(typ, f"b𝔽₂{b2}", f"bℚ{bq}", f"i_*秩(𝔽₂){ia2},{ib2}", f"(ℚ){iaq},{ibq}",
                   f"交 V{len(IV)} E{len(IE)} F{len(IF)} (b₀,b₁){Ib}")] += 1
        if eps[a] == eps[b]:
            p1 &= ia2 == ib2 == iaq == ibq == 0
    log("2-份并：")
    for k, c in sorted(pair_rows.items(), key=str):
        log(f"  ×{c:2d} {' · '.join(k[0])} · " + " · ".join(k[1:]))
    log(f"P1 同号对 i_* ＝ 0 —— {'PASS' if p1 else 'FAIL'}")

    tri = Counter()
    for S in itertools.combinations(range(8), 3):
        U = Cx(set().union(*(FS[x] for x in S)))
        tri[(ctype(S), U.betti2())] += 1
    log("3-份并（𝔽₂）：")
    for (t, bb), c in sorted(tri.items(), key=str):
        log(f"  ×{c:2d} {' · '.join(t)} · b {bb}")
    p2rows = Counter()
    p2 = True
    for S in itertools.combinations(range(8), 4):
        sc = Counter(eps[x] for x in S)
        if sorted(sc.values()) != [2, 2]:
            continue
        P = [x for x in S if eps[x] == 1]
        Q = [x for x in S if eps[x] == -1]
        FP, FQ = FS[P[0]] | FS[P[1]], FS[Q[0]] | FS[Q[1]]
        CP, CQ = Cx(FP), Cx(FQ)
        U = Cx(FP | FQ)
        IV = sorted(set(CP.V) & set(CQ.V))
        IE = sorted(set(CP.E) & set(CQ.E))
        IF = FP & FQ
        vi = {v: i for i, v in enumerate(IV)}
        b0I = len(IV) - rank2([(1 << vi[x]) | (1 << vi[y]) for x, y in IE])
        b1U = U.betti2()[1]
        tot_incl = rank2(U.d2 + [sum(1 << U.ei[Cx(FS[x]).E[i]] for i in range(len(Cx(FS[x]).E))
                                     if (z >> i) & 1)
                                 for x in S for z in Cx(FS[x]).z1_basis2()]) - rank2(U.d2)
        nu = ctype(S)[1]
        ok = b1U == b0I - 1
        p2 &= ok and tot_incl == 0
        p2rows[(nu, f"b₁(U){b1U}", f"P∩Q V{len(IV)} E{len(IE)} F{len(IF)} b₀{b0I}",
                f"单份 i_* 合秩{tot_incl}", "MV✓" if ok else "MV✗")] += 1
    by_nu = {}
    for k in p2rows:
        by_nu.setdefault(k[0], set()).add(k[2].split("b₀")[1])
    p2 &= all(len(v) == 1 for v in by_nu.values())
    log("号 2:2 的 4-份并 ＝ 两同号对之并：")
    for k, c in sorted(p2rows.items(), key=str):
        log(f"  ×{c:2d} " + " · ".join(k))
    log(f"P2 b₁(U) ＝ b₀(P∩Q) − 1 且 b₀ 只看 ν，单份 i_* 合秩 0 —— {'PASS' if p2 else 'FAIL'}")
    log(f"总判 : {'PASS' if (live and p1 and p2) else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
