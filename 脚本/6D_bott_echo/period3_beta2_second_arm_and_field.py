# -*- coding: utf-8 -*-
r"""
Second arm for the Period-3 beta_2 = 5 reading, plus a coefficient-field split.

WHAT IS BEING TESTED
--------------------
`period3_fast_cascade_results.txt` reports, for the branch "Exclude pair {8}":

    V=25  beta = (1, 0, 5, 153)   C+ = (1,0,3,77)   C- = (0,0,2,76)
    V=27  beta = (1, 0, 5, 743)   C+ = (1,0,3,372)  C- = (0,0,2,371)
    V=29  beta = (1, 0, 5, 1897)  C+ = (1,0,3,949)  C- = (0,0,2,948)

beta_2 is constant at 5 while beta_3 grows.  Three gates were open on that reading:

  (1) construction unread          -> CLOSED by hand this session (see SCOPE)
  (2) single arm                   -> this script supplies the second arm
  (3) the "5" collides by name with `verify_sec22_sec23.py`'s computed = 5,5,5

SCOPE / UNITS -- the thing gate (3) turns on
--------------------------------------------
`period3_fast_cascade.py` computes over F_3 throughout: `rank_f3`, all matrices
reduced `% 3`, and the chiral projectors written verbatim as

    P_plus, P_minus = (2 * (I + G)) % 3, (2 * (I - G)) % 3

where the leading 2 is 1/2 in F_3.  So its beta values are mod-3 Betti numbers.

`verify_sec22_sec23.py` computes over F_2 throughout (`f2_rank`, all `% 2`).
Its "computed = 5" is a mod-2 Betti number.

Two numbers both spelled beta_2 but living in different coefficient rings are
different quantities.  Equality between them is a theorem to prove (universal
coefficients), not an observation to make.

The field choice in the Period-3 script is FORCED, not a preference: the
+/- eigenspace splitting of the involution G needs 1/2, and in characteristic 2
we have 2 == 0.  The chiral decomposition C+ / C- does not exist over F_2 at all.
Consequently the second arm for beta_2 must be GF(3) -- GF(2) would be measuring
a different object.

Base complex: `build_base_step7` and `SimplicialComplex` imported verbatim from
`period3_fast_cascade`.  The SAME object, not re-derived here.  The branch is the
module's own "Exclude pair {8}": each step cones two mirror vertices onto every
existing vertex except vertex 8.

ARMS
----
  ARM-1  hand-written mod-3 Gaussian elimination (`rank_f3`, the original routine)
  ARM-2  `galois.GF(3)` matrix rank -- different implementation, different
         algorithm, does not share a code path with ARM-1
  ARM-3  independent mod-2 rank on the SAME complex -- this is not a second arm
         for the same number, it is the measurement that splits gate (3):
         it reports what beta_2 of this complex is over F_2.

Note on the Euler identity: chi = V - E + F - T = b0 - b1 + b2 - b3 holds here,
but it is NOT an independent arm for beta_2, because beta_2 and beta_3 come out
of the same elimination.  Euler constrains only the combination (b2 - b3): an
error of +1 in both passes it.  It is used below as an internal consistency gate
on the elimination code, and labelled as such.

PRE-REGISTERED FALSIFICATION (written before running)
-----------------------------------------------------
  F-A  ARM-2 (galois GF(3)) disagrees with ARM-1 on any Betti number.
       => the single-arm reading beta_2 = 5 is not reproducible; the whole
          Period-3 table is void until the disagreement is located.

  F-B  ARM-3 gives beta_2 = 5 over F_2 as well.
       => the collision with verify_sec22_sec23's 5 is NOT dissolved by units.
          Two different constructions in two different rings both giving 5 then
          needs a mechanism, and the reading stays out of the canon.

  F-C  ARM-3 gives beta_2 != 5 over F_2.
       => the collision is an artefact of reading two rings as one quantity.
          The F_3 five and the F_2 five are unrelated numbers.

  F-D  The Euler consistency gate fails in either field.
       => the elimination itself is wrong and every arm above is void.

  F-E  dim(C+) + dim(C-) != dim(C) in some degree, or G is not an involution.
       => the chiral splitting is not a direct sum decomposition and the
          C+ = (1,0,3) / C- = (0,0,2) "3+2, differ by 1" shape is meaningless.

Expected runtime: seconds at V=25/27, under a minute at V=29.
"""

import sys
import io
import os
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from period3_fast_cascade import (      # noqa: E402
    SimplicialComplex,
    build_base_step7,
    g_map,
    perm_sign,
    rank_f3,
)

# `period3_fast_cascade` rewraps sys.stdout on import; reconfigure afterwards
# rather than wrapping a second time (the first wrapper would be closed).
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RESULTS = []


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


# ---------------------------------------------------------------------------
# independent mod-2 rank (ARM-3).  Deliberately not the mod-3 routine with a
# changed modulus: bit-packed elimination, a different algorithm.
# ---------------------------------------------------------------------------
def rank_f2_bitset(mat):
    if mat.size == 0:
        return 0
    rows, cols = mat.shape
    words = []
    for i in range(rows):
        w = 0
        row = mat[i] % 2
        for j in np.nonzero(row)[0]:
            w |= (1 << int(j))
        if w:
            words.append(w)
    rank = 0
    pivots = {}
    for w in words:
        while w:
            top = w.bit_length() - 1
            if top in pivots:
                w ^= pivots[top]
            else:
                pivots[top] = w
                rank += 1
                break
    return rank


def rank_galois_gf3(mat):
    import galois
    if mat.size == 0:
        return 0
    GF = galois.GF(3)
    return int(np.linalg.matrix_rank(GF(np.asarray(mat, dtype=int) % 3)))


# ---------------------------------------------------------------------------
# chain complex assembly -- boundary matrices and the involution matrices,
# built exactly as `analyze_homology_representation` builds them.
# ---------------------------------------------------------------------------
def chain_data(sc):
    v_list = sorted(list(sc.vertices))
    edge_list = sorted([sorted(list(e)) for e in sc.edge_idx.keys()])
    tri_list = sorted([sorted(list(t)) for t in sc.tri_idx.keys()])
    tet_list = sorted([sorted(list(t)) for t in sc.tet_idx.keys()])

    m0, m1, m2, m3 = len(v_list), len(edge_list), len(tri_list), len(tet_list)

    v_map = {v: i for i, v in enumerate(v_list)}
    edge_map = {frozenset(e): i for i, e in enumerate(edge_list)}
    tri_map = {frozenset(t): i for i, t in enumerate(tri_list)}
    tet_map = {frozenset(t): i for i, t in enumerate(tet_list)}

    d1 = np.zeros((m0, m1), dtype=int)
    for j, e in enumerate(edge_list):
        a, b = e
        d1[v_map[a], j] = -1
        d1[v_map[b], j] = 1

    d2 = np.zeros((m1, m2), dtype=int)
    for j, t in enumerate(tri_list):
        a, b, c = t
        d2[edge_map[frozenset({b, c})], j] = 1
        d2[edge_map[frozenset({a, c})], j] = -1
        d2[edge_map[frozenset({a, b})], j] = 1

    d3 = np.zeros((m2, m3), dtype=int)
    for j, t in enumerate(tet_list):
        a, b, c, d = t
        d3[tri_map[frozenset({b, c, d})], j] = 1
        d3[tri_map[frozenset({a, c, d})], j] = -1
        d3[tri_map[frozenset({a, b, d})], j] = 1
        d3[tri_map[frozenset({a, b, c})], j] = -1

    G0 = np.zeros((m0, m0), dtype=int)
    for i, v in enumerate(v_list):
        G0[v_map[g_map(v)], i] = 1

    G1 = np.zeros((m1, m1), dtype=int)
    for i, e in enumerate(edge_list):
        a, b = e
        ga, gb = g_map(a), g_map(b)
        G1[edge_map[frozenset({ga, gb})], i] = perm_sign([ga, gb])

    G2 = np.zeros((m2, m2), dtype=int)
    for i, t in enumerate(tri_list):
        a, b, c = t
        gs = [g_map(a), g_map(b), g_map(c)]
        G2[tri_map[frozenset(gs)], i] = perm_sign(gs)

    G3 = np.zeros((m3, m3), dtype=int)
    for i, t in enumerate(tet_list):
        a, b, c, d = t
        gs = [g_map(a), g_map(b), g_map(c), g_map(d)]
        G3[tet_map[frozenset(gs)], i] = perm_sign(gs)

    return {
        "dims": (m0, m1, m2, m3),
        "d": (d1, d2, d3),
        "G": (G0, G1, G2, G3),
        "verts": v_list,
    }


def betti_from_ranks(dims, r1, r2, r3):
    m0, m1, m2, m3 = dims
    return (m0 - r1, m1 - r1 - r2, m2 - r2 - r3, m3 - r3)


def betti(cd, rank_fn, mod):
    d1, d2, d3 = cd["d"]
    r1 = rank_fn(d1 % mod)
    r2 = rank_fn(d2 % mod)
    r3 = rank_fn(d3 % mod)
    return betti_from_ranks(cd["dims"], r1, r2, r3)


def build_exclude8(n_steps):
    """The module's own 'Exclude pair {8}' branch.

    n_steps = 1 -> V=25, 2 -> V=27, 3 -> V=29.
    """
    pairs = [(16, 26), (29, 39), (30, 40), (31, 41), (32, 42)]
    sc = build_base_step7()
    for k in range(n_steps):
        a, b = pairs[k]
        existing = sorted(list(sc.vertices))
        nb = [v for v in existing if v != 8]
        sc.insert_vertex_with_cone(a, nb)
        sc.insert_vertex_with_cone(b, nb)
    return sc


DOC_READINGS = {
    25: (1, 0, 5, 153),
    27: (1, 0, 5, 743),
    29: (1, 0, 5, 1897),
}


def main():
    print("=" * 78)
    print("Period-3 beta_2 second arm  +  coefficient-field split")
    print("=" * 78)

    try:
        import galois  # noqa: F401
        have_galois = True
    except ImportError:
        have_galois = False
        print("\n!! galois not importable -- ARM-2 cannot run.")
        print("   Reporting ARM-1 and ARM-3 only; gate F-A stays OPEN.\n")

    for n_steps in (1, 2, 3):
        sc = build_exclude8(n_steps)
        cd = chain_data(sc)
        m0, m1, m2, m3 = cd["dims"]
        print("\n" + "-" * 78)
        print(f"Exclude pair {{8}}, {n_steps} step(s): V={m0} E={m1} T={m2} Tet={m3}")
        print("-" * 78)

        # ---- F-E: involution + projector sanity -------------------------
        ok_inv = all(
            np.array_equal((Gk @ Gk) % 3, np.eye(Gk.shape[0], dtype=int))
            for Gk in cd["G"]
        )
        record(f"V={m0} F-E: G is an involution in every degree (mod 3)",
               True, ok_inv, "PASS" if ok_inv else "FAIL")

        dims_ok = True
        for k, Gk in enumerate(cd["G"]):
            n = Gk.shape[0]
            I = np.eye(n, dtype=int)
            Pp = (2 * (I + Gk)) % 3
            Pm = (2 * (I - Gk)) % 3
            if rank_f3(Pp) + rank_f3(Pm) != n:
                dims_ok = False
        record(f"V={m0} F-E: dim(C+) + dim(C-) == dim(C) in every degree",
               True, dims_ok, "PASS" if dims_ok else "FAIL")

        # ---- ARM-1: original mod-3 elimination --------------------------
        t0 = time.time()
        b_arm1 = betti(cd, rank_f3, 3)
        t1 = time.time() - t0
        print(f"  ARM-1 (hand mod-3)  beta = {b_arm1}   [{t1:.2f}s]")

        doc = DOC_READINGS[m0]
        record(f"V={m0} ARM-1 reproduces the archived F_3 reading",
               doc, b_arm1, "PASS" if b_arm1 == doc else "FAIL")

        # ---- ARM-2: galois GF(3) ---------------------------------------
        if have_galois:
            t0 = time.time()
            b_arm2 = betti(cd, rank_galois_gf3, 3)
            t2 = time.time() - t0
            print(f"  ARM-2 (galois GF3)  beta = {b_arm2}   [{t2:.2f}s]")
            record(f"V={m0} F-A: ARM-2 agrees with ARM-1 (independent impl.)",
                   b_arm1, b_arm2, "PASS" if b_arm1 == b_arm2 else "FAIL")

        # ---- ARM-3: independent mod-2 ----------------------------------
        t0 = time.time()
        b_arm3 = betti(cd, rank_f2_bitset, 2)
        t3 = time.time() - t0
        print(f"  ARM-3 (bitset mod-2) beta = {b_arm3}   [{t3:.2f}s]")

        if b_arm3[2] == 5:
            record(f"V={m0} F-B/F-C: beta_2 over F_2 -- does the '5' survive "
                   f"the field change?",
                   "!= 5 would dissolve the collision", b_arm3[2],
                   "ANOMALY -> F-B: collision NOT dissolved by units")
        else:
            record(f"V={m0} F-B/F-C: beta_2 over F_2 -- does the '5' survive "
                   f"the field change?",
                   "!= 5 dissolves the collision", b_arm3[2],
                   "PASS -> F-C: the F_3 five and the F_2 five are different "
                   "quantities")

        # ---- F-D: Euler consistency (NOT an independent arm) ------------
        chi = m0 - m1 + m2 - m3
        for tag, b in (("F_3", b_arm1), ("F_2", b_arm3)):
            alt = b[0] - b[1] + b[2] - b[3]
            record(f"V={m0} F-D: Euler consistency over {tag} "
                   f"(gate on the elimination, not an arm)",
                   chi, alt, "PASS" if chi == alt else "FAIL")

    print("\n" + "=" * 78)
    n_pass = sum(1 for *_, v in RESULTS if v.startswith("PASS"))
    n_fail = sum(1 for *_, v in RESULTS if v.startswith("FAIL"))
    n_anom = sum(1 for *_, v in RESULTS if v.startswith("ANOMALY"))
    print(f"PASS: {n_pass} | FAIL: {n_fail} | ANOMALY: {n_anom} | "
          f"TOTAL: {len(RESULTS)}")
    print("=" * 78)
    for name, exp, got, verdict in RESULTS:
        print(f"  {verdict} | {name} | expected={exp} got={got}")


if __name__ == "__main__":
    main()
