# -*- coding: utf-8 -*-
"""
where_does_f2_curvature_live_whitney_chain.py

WHAT IT COMPUTES
  An F2 definition of "angle defect" that needs no metric and no division.

  W := sum of ALL codim-2 simplices of the first barycentric subdivision sd(K).
  A k-simplex of sd(K) is a chain sigma_0 < ... < sigma_k of faces of K.

  W is pushed back to K by a vertex CHOICE c(sigma) in sigma, one per face
  (every such choice is a simplicial approximation of the identity
  sd(K) -> K). This is "pick one of the |sigma| vertices" in place of
  "divide by |sigma|": over Q, the combinatorial curvature
  kappa(v) = 1 - deg(v)/2 + sum 1/|f| AVERAGES over these choices; over F2
  2 is not invertible, so one choice is committed instead.

  Literature claim under test (Whitney 1940 announced, Halperin-Toledo 1972
  proved; NOT reproduced locally before this script):
      [W] is a mod-2 cycle and is Poincare dual to w_2.

READ-OUT
  [g_* W] != 0 in H_{n-2}(K; F2)   <=>   w_2 != 0.
  Membership of g_* W in im(boundary_{n-1}) is decided by two independent
  F2 rank arms: hand-written bitmask elimination, and galois.GF(2).
  No cup product is used anywhere in this arm.

PRE-REGISTERED (w_2 values, from the product formula w(RP^2) = 1 + a + a^2
and w(S^2) = 1, independent of the framework's Wu table):
  2D  RP^2 (6 vertices)            w_2 = a^2 != 0   (chi odd)
  2D  T^2  (7 vertices, Mobius)    w_2 = 0          (chi even)
  4D  S^2 x S^2   (octahedron^2)   w_2 = 0
  4D  RP^2 x S^2                   w_2 = a^2 != 0
  4D  RP^2 x RP^2                  w_2 = a^2 + ab + b^2 != 0
  4D  (S^2 x S^2)/diag antipodal   w_2 = v_2 + v_1^2 = v_2.  The framework
      reading v_2 = 1 comes from ONE run of ONE file
      (run_arm4_with_validated_code_results.txt). Prediction: nonzero.
      A zero here is a real reading: either the literature claim is
      misremembered or that single-run v_2 is wrong. Reported either way.

GATES
  G0 liveness   : pseudomanifold (every codim-1 face in exactly 2 tops), chi.
  G1 cycle      : boundary(g_* W) = 0 for every object and every choice.
     G1c control: a random chain of equal support is NOT a cycle
                  (the detector can fire).
  G2 main       : [g_* W] != 0 matches the pre-registered w_2 column.
  G3 choice     : SEARCH over 5 choice functions per object. Reports how many
                  distinct chains arise (non-canonical expected, either
                  answer reportable) and checks all pairwise differences are
                  boundaries (class independent of the choice).
  G4 naive      : 2D only. The hinge-concentrated naive defect
                  sum_v (6 - deg v) v  reduces mod 2 to boundary(sum of edges),
                  so its class is 0 even on RP^2 where chi is odd.
  G5 second arm : galois rank agrees with bitmask rank on every membership test.

AUDIT NOTE (external audit, same day; temp scripts in .agent/data/audit_whitney_chain_max_min*)
  - 2D G2 does NOT test the Whitney theorem: for k=0 the push-forward never
    degenerates, so [g_*W] in H_0 is V+E+F mod 2 = chi mod 2 by counting.
    Evidence for the theorem comes from the four 4D objects only.
  - G4 is an algebraic identity (boundary(all edges) = sum deg(v) v on any graph),
    cannot fail; it confirms the identity, it is not a measurement.
  - G5 arms share B and z bitmasks; independent only in the elimination step.
    G1, G3 run on the bitmask arm only.
  - G3 max-order == min-order is STRUCTURAL, not coincidence: chain(order) =
    chain(reversed order) whenever links are mod-2 homology spheres (mod-2
    Alexander duality on the link for even k; identical sets for odd k).
    Audit: 0 duality failures over 5683 k-faces; a non-manifold control
    (edge in 3 triangles) gives max != min. Hence 4 distinct chains, not 5.
  - Quotient w_2 != 0 has an independent derivation: M = S(3L) over RP^2,
    TM + R = pi*(T RP^2 + 3L), w = pi*(1+a)^6 = pi*(1+a^2); Gysin with
    e mod 2 = a^3 = 0 makes pi* injective, so w_2 = pi* a^2 != 0, w_1 = 0.
    This script's reading is a method-independent arm on the SAME built complex.

SCOPE
  F2 coefficients, simplicial complexes, exact integer arithmetic, no floats
  in the read-out (icosahedron coordinates are used only to build the object,
  inside quotient_resolution_axis.py). n in {2, 4}.
"""

import random
import sys
import time
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, ".")

import numpy as np
import galois

from wu_classes_four_arms import flatten, simplicial_product
from quotient_resolution_axis import icosahedron, antipodal_map, quotient

GF2 = galois.GF(2)
RESULTS = []


def gate(name, ok, expected, got):
    RESULTS.append((name, ok, expected, got))
    print("[%s] %s: expected=%s got=%s" % ("PASS" if ok else "FAIL", name, expected, got))


# ---------------------------------------------------------------- complex

def closure(top):
    faces = set()
    for s in top:
        s = tuple(sorted(s))
        for k in range(1, len(s) + 1):
            for f in combinations(s, k):
                faces.add(f)
    by_dim = {}
    for f in faces:
        by_dim.setdefault(len(f) - 1, []).append(f)
    for d in by_dim:
        by_dim[d].sort()
    return by_dim


def pseudomanifold(top, n):
    count = {}
    for s in top:
        s = tuple(sorted(s))
        for f in combinations(s, n):
            count[f] = count.get(f, 0) + 1
    return set(count.values()) == {2}


def boundary_cols(by_dim, idx, d):
    """boundary_d : C_d -> C_{d-1}; one bitmask per d-face over (d-1)-faces."""
    cols = []
    for s in by_dim[d]:
        m = 0
        for k in range(len(s)):
            m ^= 1 << idx[d - 1][s[:k] + s[k + 1:]]
        cols.append(m)
    return cols


# ---------------------------------------------------------------- F2 arm 1: bitmask

def bitmask_rank(cols):
    piv = {}
    r = 0
    for c in cols:
        while c:
            h = c.bit_length() - 1
            if h in piv:
                c ^= piv[h]
            else:
                piv[h] = c
                r += 1
                break
    return r


def boundary_of_chain(chain_mask, faces_d, idx_dm1):
    out = 0
    i = 0
    m = chain_mask
    while m:
        if m & 1:
            s = faces_d[i]
            for k in range(len(s)):
                out ^= 1 << idx_dm1[s[:k] + s[k + 1:]]
        m >>= 1
        i += 1
    return out


# ---------------------------------------------------------------- F2 arm 2: galois

def galois_rank(cols, nrows):
    if not cols:
        return 0
    A = np.zeros((nrows, len(cols)), dtype=np.uint8)
    for j, c in enumerate(cols):
        i = 0
        while c:
            if c & 1:
                A[i, j] = 1
            c >>= 1
            i += 1
    return int(np.linalg.matrix_rank(GF2(A)))


# ---------------------------------------------------------------- Whitney chain

def chains_of_length(face, L):
    """all chains s_0 < ... < s_{L-1} = face of nonempty faces, strictly increasing"""
    if L == 1:
        yield (face,)
        return
    for r in range(L - 1, len(face)):
        for sub in combinations(face, r):
            for ch in chains_of_length(sub, L - 1):
                yield ch + (face,)


def pushed_whitney(by_dim, idx, n, choice):
    """g_* of (sum of all (n-2)-simplices of sd K), as a bitmask on (n-2)-faces of K"""
    k = n - 2
    L = k + 1
    out = 0
    for d in by_dim:
        if d < k:
            continue
        for face in by_dim[d]:
            for ch in chains_of_length(face, L):
                img = tuple(sorted({choice[s] for s in ch}))
                if len(img) == L:
                    out ^= 1 << idx[k][img]
    return out


def make_choices(by_dim):
    all_faces = [f for d in sorted(by_dim) for f in by_dim[d]]
    ch = {"max-order": {f: max(f) for f in all_faces},
          "min-order": {f: min(f) for f in all_faces}}
    for seed in (1, 2, 3):
        rng = random.Random(seed)
        ch["random-%d" % seed] = {f: rng.choice(f) for f in all_faces}
    return ch


# ---------------------------------------------------------------- one object

def run(name, top, n, w2_pred, expected_chi):
    t0 = time.time()
    top = [tuple(sorted(s)) for s in top]
    assert len(set(top)) == len(top), "repeated top simplex: not a simplicial complex"
    by_dim = closure(top)
    idx = {d: {s: i for i, s in enumerate(by_dim[d])} for d in by_dim}
    fv = [len(by_dim[d]) for d in sorted(by_dim)]
    chi = sum((-1) ** d * f for d, f in enumerate(fv))
    k = n - 2

    print("")
    print("=" * 78)
    print("  %s   (n=%d, f=%s, chi=%d)" % (name, n, fv, chi))
    print("=" * 78)
    gate("G0 %s pseudomanifold + chi" % name,
         pseudomanifold(top, n) and chi == expected_chi,
         "True and chi=%d" % expected_chi, "%s and chi=%d" % (pseudomanifold(top, n), chi))

    B = boundary_cols(by_dim, idx, k + 1)          # im boundary_{k+1} inside C_k
    rB1 = bitmask_rank(B)
    rB2 = galois_rank(B, len(by_dim[k]))

    choices = make_choices(by_dim)
    zs = {}
    for cname, c in choices.items():
        zs[cname] = pushed_whitney(by_dim, idx, n, c)

    # G1 cycle
    if k >= 1:
        bad = [c for c, z in zs.items() if boundary_of_chain(z, by_dim[k], idx[k - 1]) != 0]
        gate("G1 %s boundary(g_*W)=0 for all 5 choices" % name, not bad, "[]", bad)
        # Control: uniform random chain (each face with prob 1/2).
        # A first version sampled "a random chain of the same support as g_*W";
        # on S^2 x S^2 that support is ALL 832 two-faces, so the sample was the
        # full set -- itself a cycle -- and the control could not fire
        # (value range pinned to one point by the support size).
        z0 = zs["max-order"]
        support = bin(z0).count("1")
        rng = random.Random(99)
        ctrl = 0
        for p in range(len(by_dim[k])):
            if rng.random() < 0.5:
                ctrl ^= 1 << p
        fired = boundary_of_chain(ctrl, by_dim[k], idx[k - 1]) != 0
        gate("G1c %s uniform random chain is NOT a cycle" % name, fired, True, fired)
        print("  support of g_*W (max-order) : %d of %d faces" % (support, len(by_dim[k])))
    else:
        print("  (k=0: every 0-chain is a cycle; G1 vacuous by dimension, not by measurement)")

    # G2 + G5 : membership of g_*W in im boundary_{k+1}
    member = {}
    arm_agree = True
    for cname, z in zs.items():
        r1 = bitmask_rank(B + [z])
        r2 = galois_rank(B + [z], len(by_dim[k]))
        arm_agree &= (r1 - rB1) == (r2 - rB2)
        member[cname] = (r1 == rB1)
    nonzero = {c: not m for c, m in member.items()}
    print("  [g_*W] != 0 per choice : %s" % nonzero)
    vals = set(nonzero.values())
    reading = vals.pop() if len(vals) == 1 else "CHOICE-DEPENDENT"
    gate("G2 %s [W]!=0 matches w_2 prediction (%s)" % (name, w2_pred),
         reading == w2_pred, w2_pred, reading)
    gate("G5 %s galois rank == bitmask rank (%d vs %d, all augmented)" % (name, rB1, rB2),
         arm_agree and rB1 == rB2, True, arm_agree and rB1 == rB2)

    # G3 choice : distinct chains, same class
    distinct = len(set(zs.values()))
    names = list(zs)
    same_class = True
    for a, b in combinations(names, 2):
        d = zs[a] ^ zs[b]
        if bitmask_rank(B + [d]) != rB1:
            same_class = False
    print("  distinct chains among 5 choices : %d   (SEARCH: non-canonical iff > 1)" % distinct)
    coincide = [(a, b) for a, b in combinations(names, 2) if zs[a] == zs[b]]
    print("  coinciding choice pairs : %s" % coincide)
    gate("G3 %s all 5 choices give the SAME class" % name, same_class, True, same_class)

    # G4 naive hinge defect, 2D only
    if n == 2:
        deg = {}
        for e in by_dim[1]:
            for v in e:
                deg[v] = deg.get(v, 0) + 1
        naive = 0
        for v, dv in deg.items():
            if (6 - dv) % 2:
                naive ^= 1 << idx[0][(v,)]
        all_edges = (1 << len(by_dim[1])) - 1
        is_bd_of_edges = naive == boundary_of_chain(all_edges, by_dim[1], idx[0])
        naive_class = bitmask_rank(B + [naive]) != rB1
        print("  naive defect sum (6-deg v) v mod 2 : class %s ; Whitney class %s ; chi mod 2 = %d"
              % (int(naive_class), int(reading is True), chi % 2))
        gate("G4 %s naive mod-2 defect == boundary(sum of all edges)" % name,
             is_bd_of_edges, True, is_bd_of_edges)
    print("  wall time %.1f s" % (time.time() - t0))
    return reading


# ---------------------------------------------------------------- objects

RP2_6 = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
         (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
OCTA = [(1, 3, 5), (1, 5, 4), (1, 4, 6), (1, 6, 3),
        (2, 5, 3), (2, 4, 5), (2, 6, 4), (2, 3, 6)]
T2_7 = [tuple(sorted(((i) % 7, (i + 1) % 7, (i + 3) % 7))) for i in range(7)] + \
       [tuple(sorted(((i) % 7, (i + 2) % 7, (i + 3) % 7))) for i in range(7)]


if __name__ == "__main__":
    print("F2 angle defect = Whitney chain of sd(K), pushed back by one vertex choice per face.")
    print("Pre-registration is in the module docstring.")
    print("AUDIT NOTE: 2D G2 = chi mod 2 by counting (not Whitney evidence); G4 is an")
    print("identity; G5 arms share inputs; max==min in G3 is structural (link duality).")
    print("Full note in the module docstring.")

    run("RP^2", RP2_6, 2, True, 1)
    run("T^2", T2_7, 2, False, 0)
    run("S^2 x S^2", flatten(simplicial_product(OCTA, OCTA)), 4, False, 4)
    run("RP^2 x S^2", flatten(simplicial_product(RP2_6, OCTA)), 4, True, 2)
    run("RP^2 x RP^2", flatten(simplicial_product(RP2_6, RP2_6)), 4, True, 1)

    iv, ifac = icosahedron()
    ia = antipodal_map(iv)
    qt, degen = quotient(simplicial_product(ifac, ifac), lambda uv: (ia[uv[0]], ia[uv[1]]))
    print("")
    print("quotient build: %d top simplices, %d degenerate" % (len(qt), degen))
    run("(S^2 x S^2)/diag antipodal", flatten(qt), 4, True, 2)

    print("")
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    for name, ok, e, g in RESULTS:
        print("  [%s] %s" % ("PASS" if ok else "FAIL", name))
        if not ok:
            print("         expected=%s  got=%s" % (e, g))
    npass = sum(1 for r in RESULTS if r[1])
    print("")
    print("  %d pass / %d fail" % (npass, len(RESULTS) - npass))
