# -*- coding: utf-8 -*-
r"""Gluing two Fano planes: is the join a direct sum, and where does the data go?

THE QUESTIONS (V)
-----------------
  「你想把fano #1和fano#2放在同一个ℤ上，#1和#2之间必然有一个S⁰连接，这是加法。
    对消本身没有数据需要S⁰，但是结果数据呢？」
  「fano平面的变形张力在横向传播…张力传播不只有竖向顺着维度，也可以横向沿着本维度。」

WHAT THE CORPUS ALREADY SAYS, VERBATIM
--------------------------------------
`W² §4.5b 消歧`:
    「`PG(3,2)` 中两个不同 Fano 子平面必交于 3 点」（105 对穷举零例外）…
    真正不相交的两个 Fano 只能抽象拼，而抽象拼是直和、零对消。

`W² §4.3 面解耦原理`:
    χ=-7，21条边各属唯一面，面仅在顶点铰接。各面度规独立。

`W² §5` (H² row):
    面内张力禁止沿面传导 | 定义域: 法向

Those three lines have never been read together.  The third forbids lateral
conduction; the second gives its MECHANISM (7 faces x 3 edges = 21 = every
edge, so faces inside ONE Fano share no edge, only vertices); the first says
two DIFFERENT Fanos share three points.  In the 2-complex a Fano line is a
FACE, so if the shared 3 points are a line, two Fanos share a whole 2-simplex
and the lateral channel that is missing inside one Fano exists between two.
That asymmetry -- intra-plane lateral = 0, inter-plane lateral = a shared face
-- is not written down anywhere in the corpus.

⚠ EMPTY-GATE NOTE.  'Do the 105 pairs meet in a line?' is NOT a gate: in
PG(3,2) two distinct planes meet in a line by the projective dimension formula
(2 + 2 - 3 = 1).  The machine would be 'searching' for a theorem.  It is
computed below only as a CONTROL that the construction is the right one, and
is labelled as such, not counted as evidence.

PRE-REGISTERED PREDICTION (stated before running; I may be wrong)
-----------------------------------------------------------------
If A and B are the two Fano 2-complexes and A∩B is a single filled triangle
(hence contractible), Mayer-Vietoris gives reduced homology

    H~_n(A ∪ B) = H~_n(A) + H~_n(B)      for every n

so the union should read  H_0 = ℤ  (ONE origin, not two) and beta_1 = 8 + 8 = 16,
with no torsion.  In V's terms this would mean:

    the join IS a direct sum in degree >= 1 -- the corpus's 「零对消」 survives --
    BUT it is NOT a direct sum in degree 0: two disjoint Fanos would give
    H_0 = ℤ² (two origins, needing an S⁰ to be put on one ℤ), and the shared
    line supplies that connection FOR FREE.  The S⁰ is not created by the
    gluing; it is what the gluing SAVES.

If the measured beta_1 is not 16, or H_0 is not ℤ, or torsion appears, this
reasoning is wrong and the script must report that, not be patched.

GATES
-----
G0  LIVENESS.  A single Fano 2-complex must reproduce the corpus's own numbers:
    7/21/7, chi = -7, H = (ℤ, ℤ^8, 0), all invariant factors 1
    (`边界层析 §(d)` verbatim: Fano `7/21/7`, `rank ∂₁=6`/`rank ∂₂=7`, `χ=−7`,
     `H=(ℤ,ℤ⁸,0)`, 边界矩阵不变因子全为 1).
    If this fails nothing below is reportable.

G1  CONTROL (not evidence).  All 105 pairs of planes of PG(3,2) meet in exactly
    3 points, and those 3 points are a line of BOTH planes, hence a shared face.

G2  THE PREDICTION.  H_0, beta_1, beta_2 and torsion of A ∪ B, over ℤ and 𝔽₂,
    on all 105 pairs.  Pre-registered: (ℤ, 16, 0), no torsion, on 105/105.

G3  DESTRUCTIVE ARM, aimed at my own prediction.  Build the ABSTRACT join --
    two Fanos on DISJOINT vertex sets, no shared face -- and read it.  This is
    the corpus's 「真正不相交的两个 Fano 只能抽象拼」.  Pre-registered:
    H_0 = ℤ² (TWO origins) and beta_1 = 16.  If the abstract join and the
    PG(3,2) join agree in EVERY degree including 0, then the shared line buys
    nothing at all and V's 'the connection is an S⁰' has no referent -- report
    that outcome plainly.

G4  WHERE THE LATERAL CHANNEL IS.  Inside one Fano, count edges shared by two
    faces (mechanism check for 面解耦: must be 0).  Between two glued Fanos,
    count edges belonging to a face of A AND a face of B (must be 3, the shared
    line).  This is the intra/inter asymmetry, stated as two numbers.

G5  SECOND ARM.  Every 𝔽₂ Betti number is computed twice, hand-written bitmask
    elimination and `galois` GF(2) rank.  Disagreement voids the 𝔽₂ column.
"""

import sys
from collections import Counter
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
from sympy import Matrix
from sympy.matrices.normalforms import smith_normal_form

SEP = "=" * 78
RESULTS = []


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{'PASS' if verdict else 'FAIL'}] {name}: expected={expected} got={got}")


# ---------------------------------------------------------------------------
# PG(3,2): points = nonzero vectors of 𝔽₂⁴, planes = kernels of nonzero functionals
# ---------------------------------------------------------------------------
def pg32():
    pts = list(range(1, 16))                      # nonzero elements of 𝔽₂⁴ as bitmasks
    planes = []
    for a in range(1, 16):                        # nonzero functional
        P = tuple(p for p in pts if bin(a & p).count("1") % 2 == 0)
        planes.append(P)
    return pts, planes


def fano_lines(plane_pts):
    """Lines of the plane = triples {x, y, x^y} inside it."""
    S = set(plane_pts)
    L = set()
    for x, y in combinations(sorted(S), 2):
        z = x ^ y
        if z in S:
            L.add(tuple(sorted((x, y, z))))
    return sorted(L)


def complex_of(plane_pts):
    """The W² carrier: 7 points, 21 edges (all pairs), 7 faces (the lines)."""
    V = sorted(plane_pts)
    E = sorted(tuple(sorted(e)) for e in combinations(V, 2))
    F = fano_lines(plane_pts)
    return V, E, F


def union_complex(c1, c2):
    V = sorted(set(c1[0]) | set(c2[0]))
    E = sorted(set(c1[1]) | set(c2[1]))
    F = sorted(set(c1[2]) | set(c2[2]))
    return V, E, F


def relabel_disjoint(c, offset):
    m = lambda t: tuple(x + offset for x in t)
    return ([x + offset for x in c[0]], [m(e) for e in c[1]], [m(f) for f in c[2]])


# ---------------------------------------------------------------------------
def boundary(lo, hi):
    idx = {c: i for i, c in enumerate(lo)}
    M = np.zeros((len(lo), len(hi)), dtype=np.int64)
    for j, c in enumerate(hi):
        for k in range(len(c)):
            face = c[:k] + c[k + 1:]
            i = idx.get(face)
            if i is not None:
                M[i, j] = (-1) ** k
    return M


def rank_bitmask_f2(M):
    rows, cols = M.shape
    piv, r = {}, 0
    for j in range(cols):
        w = 0
        for i in range(rows):
            if M[i, j] % 2:
                w |= 1 << i
        while w:
            h = w.bit_length() - 1
            if h not in piv:
                piv[h] = w
                r += 1
                break
            w ^= piv[h]
    return r


def snf_factors(M):
    if M.size == 0:
        return []
    D = smith_normal_form(Matrix(M.tolist()))
    return [abs(int(D[i, i])) for i in range(min(D.rows, D.cols)) if D[i, i] != 0]


def homology(c, GF2=None):
    V, E, F = c
    v0 = [(x,) for x in V]
    d1 = boundary(v0, E) if E else np.zeros((len(v0), 0), dtype=np.int64)
    d2 = boundary(E, F) if F else np.zeros((len(E), 0), dtype=np.int64)
    r1, r2 = rank_bitmask_f2(d1), rank_bitmask_f2(d2)
    out = dict(nV=len(V), nE=len(E), nF=len(F),
               chi=len(V) - len(E) + len(F),
               b0=len(V) - r1, b1=len(E) - r1 - r2, b2=len(F) - r2,
               snf1=tuple(snf_factors(d1)), snf2=tuple(snf_factors(d2)))
    if GF2 is not None:
        g1 = int(np.linalg.matrix_rank(GF2(np.mod(d1, 2).astype(np.int64)))) if d1.size else 0
        g2 = int(np.linalg.matrix_rank(GF2(np.mod(d2, 2).astype(np.int64)))) if d2.size else 0
        out["gal_r1"], out["gal_r2"] = g1, g2
    out["r1"], out["r2"] = r1, r2
    return out


def shared_edges_between_faces(F):
    """How many edges belong to two or more faces of this face list?"""
    cnt = Counter()
    for f in F:
        for e in combinations(f, 2):
            cnt[tuple(sorted(e))] += 1
    return sum(1 for v in cnt.values() if v >= 2)


def main():
    print(SEP)
    print("Gluing two Fano planes: direct sum or not, and where the data goes")
    print(SEP)

    try:
        import galois
        GF2 = galois.GF(2)
    except Exception as e:
        GF2 = None
        print(f"!! galois unavailable ({e}) -- G5 second arm CANNOT run")

    pts, planes = pg32()
    print(f"PG(3,2): {len(pts)} points, {len(planes)} planes")
    cxs = [complex_of(P) for P in planes]

    # ---------------- G0 ----------------
    print("\n" + "-" * 78)
    print("G0 LIVENESS -- one Fano must reproduce the corpus's own numbers")
    print("-" * 78)
    h = homology(cxs[0], GF2)
    got = (h["nV"], h["nE"], h["nF"], h["chi"], h["b0"], h["b1"], h["b2"],
           set(h["snf1"]) | set(h["snf2"]))
    ok = (got[:7] == (7, 21, 7, -7, 1, 8, 0)) and (got[7] <= {1})
    print(f"  7/21/7, chi, (b0,b1,b2), invariant factors : {got}")
    record("G0 single Fano = 7/21/7, chi=-7, H=(Z, Z^8, 0), all inv factors 1",
           "(7,21,7,-7,1,8,0) and {1}", str(got), ok)
    allsame = all(homology(c)["b1"] == 8 for c in cxs)
    record("G0b all 15 planes identical reading", "b1=8 on 15/15",
           f"{'yes' if allsame else 'no'}", allsame)

    # ---------------- G1 CONTROL ----------------
    print("\n" + "-" * 78)
    print("G1 CONTROL (forced by the dimension formula -- NOT evidence)")
    print("-" * 78)
    inter_sizes, inter_is_line = Counter(), Counter()
    for i, j in combinations(range(15), 2):
        S = set(planes[i]) & set(planes[j])
        inter_sizes[len(S)] += 1
        t = tuple(sorted(S))
        isline = len(S) == 3 and (t in set(cxs[i][2])) and (t in set(cxs[j][2]))
        inter_is_line[isline] += 1
    print(f"  intersection sizes over 105 pairs : {dict(inter_sizes)}")
    print(f"  intersection is a face of BOTH    : {dict(inter_is_line)}")
    record("G1 control: 105 pairs meet in a 3-point set that is a face of both",
           "{3:105} and {True:105}",
           f"{dict(inter_sizes)} and {dict(inter_is_line)}",
           dict(inter_sizes) == {3: 105} and dict(inter_is_line) == {True: 105})

    # ---------------- G4 lateral channel ----------------
    print("\n" + "-" * 78)
    print("G4 LATERAL CHANNEL -- intra-plane vs inter-plane shared edges")
    print("-" * 78)
    intra = shared_edges_between_faces(cxs[0][2])
    inter = []
    for i, j in combinations(range(15), 2):
        ea = {tuple(sorted(e)) for f in cxs[i][2] for e in combinations(f, 2)}
        eb = {tuple(sorted(e)) for f in cxs[j][2] for e in combinations(f, 2)}
        inter.append(len(ea & eb))
    print(f"  edges shared by two faces INSIDE one Fano : {intra}")
    print(f"  edges in a face of A and a face of B      : {dict(Counter(inter))}")
    record("G4 intra-plane lateral channel is empty, inter-plane is a 3-edge line",
           "intra=0 and inter={3:105}",
           f"intra={intra} and inter={dict(Counter(inter))}",
           intra == 0 and dict(Counter(inter)) == {3: 105})

    # ---------------- G2 the prediction ----------------
    print("\n" + "-" * 78)
    print("G2 PREDICTION -- H_0, beta_1, beta_2, torsion of A U B on 105 pairs")
    print("-" * 78)
    cen = Counter()
    tors = Counter()
    disagree = 0
    for i, j in combinations(range(15), 2):
        u = union_complex(cxs[i], cxs[j])
        hu = homology(u, GF2)
        cen[(hu["nV"], hu["nE"], hu["nF"], hu["b0"], hu["b1"], hu["b2"])] += 1
        for v in set(hu["snf1"]) | set(hu["snf2"]):
            if v != 1:
                tors[v] += 1
        if GF2 is not None and (hu["gal_r1"] != hu["r1"] or hu["gal_r2"] != hu["r2"]):
            disagree += 1
    print("  (V, E, F, b0, b1, b2) census over 105 unions:")
    for k, v in sorted(cen.items()):
        print(f"    {k}  x{v}")
    print(f"  torsion (invariant factors != 1) : {dict(tors) or 'none'}")
    pred_ok = all(k[3] == 1 and k[4] == 16 for k in cen) and not tors
    record("G2 prediction: H_0 = Z (one origin) and beta_1 = 16, no torsion",
           "b0=1, b1=16, no torsion on 105/105",
           f"{sorted({(k[3], k[4]) for k in cen})}, torsion={dict(tors) or 'none'}",
           pred_ok)

    # ---------------- G3 destructive arm ----------------
    print("\n" + "-" * 78)
    print("G3 DESTRUCTIVE -- the ABSTRACT join (disjoint vertex sets, no shared face)")
    print("-" * 78)
    absj = union_complex(cxs[0], relabel_disjoint(cxs[1], 100))
    ha = homology(absj, GF2)
    print(f"  abstract join: V={ha['nV']} E={ha['nE']} F={ha['nF']} "
          f"chi={ha['chi']}  (b0,b1,b2)=({ha['b0']},{ha['b1']},{ha['b2']})")
    glued = homology(union_complex(cxs[0], cxs[1]), GF2)
    print(f"  PG(3,2) join : V={glued['nV']} E={glued['nE']} F={glued['nF']} "
          f"chi={glued['chi']}  (b0,b1,b2)=({glued['b0']},{glued['b1']},{glued['b2']})")
    differ_in_0 = ha["b0"] != glued["b0"]
    same_in_1 = ha["b1"] == glued["b1"]
    print(f"  differ in degree 0? {differ_in_0}   agree in degree 1? {same_in_1}")
    record("G3 abstract join has TWO origins, glued join has ONE, "
           "and both give the same beta_1",
           "b0: 2 vs 1, b1 equal",
           f"b0: {ha['b0']} vs {glued['b0']}, b1: {ha['b1']} vs {glued['b1']}",
           ha["b0"] == 2 and glued["b0"] == 1 and same_in_1)

    # ---------------- G5 ----------------
    print("\n" + "-" * 78)
    print("G5 SECOND ARM -- bitmask 𝔽₂ vs galois GF(2)")
    print("-" * 78)
    if GF2 is not None:
        record("G5 two independent 𝔽₂ arms agree on all 105 unions",
               "0 disagreements", f"{disagree} disagreements", disagree == 0)
    else:
        record("G5 second arm", "0 disagreements", "NOT RUN", False)

    print("\n" + SEP)
    print("SUMMARY")
    print(SEP)
    for name, exp, got_, ok_ in RESULTS:
        print(f"  [{'PASS' if ok_ else 'FAIL'}] {name}")
        print(f"         expected={exp}  got={got_}")
    nf = sum(1 for *_, o in RESULTS if not o)
    print(f"\n  {len(RESULTS) - nf} pass / {nf} fail")


if __name__ == "__main__":
    main()
