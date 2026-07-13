#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bcc_fiber_chirality_probe.py -- v420: fiber 2D native-scale probe (chirality conjecture)

CONTEXT (narrow gate, v419 closure):
  Six impossible classes closed; remaining possible class = coherent tours
  (bare T-hops, no mid-measurement) + terminal single T0 settlement +
  continuum-limit kernel measure. Readout may need STATE level, not trace.
  Prerequisite on critical path: native 2D unit on the flat fiber
  (S3-transparent, T0-transparent, 58/21 doublet unresolved -- Sec 2.8).

CONJECTURE (flash-point):
  The fiber 2D resolver is chirality. Flat holonomy P_xP_yP_zP_x=(1/27)P_x is
  the MEASURED transport (rule II: measurement legs kill orientation). The BARE
  coherent tour compressed onto the 2D fiber may carry a genuine signed
  rotation angle theta:
    - trace reads 2cos(theta): sign-blind  (rule I, state-level refinement)
    - measurement insertion kills it        (rule II)
    - lives only in bare hops, +/- with parity (rule III, the +/-1/6)

PREREGISTERED GATES:
  P1: compression of bare tour T_xT_yT_z onto fiber im(B_x/9) has a complex
      eigenvalue pair (disc = tr^2 - 4det < 0)  => genuine rotation, theta != 0.
      disc >= 0 => P1 FAIL => conjecture dead as stated (NEGATIVE as-is).
  P2: sign of the skew invariant Pf flips with permutation parity across the
      six ordered triples (6/6), and flips under transpose-reversal.
  P3: sign(Pf(w_sigma)) == sign(<A1, w_sigma>/48) for all six orderings
      (consistency with the known +/-1/6 orientation content).
  P4: same compression on the 58/21 doublet (T0-eigenspace inside im S')
      has a complex pair => chirality eigenvectors e^{+/-i theta} RESOLVE the
      doublet (the Sec 2.8 resolver).
  P5: arithmetic dichotomy of the angle. cos^2(theta) = tr^2/(4 det) is exact
      rational here. Niven: theta in pi*Q and cos(2theta) rational forces
      cos^2(theta) in {0, 1/4, 1/2, 3/4, 1}. Outside that set => theta is an
      IRRATIONAL angle (theta/pi irrational) -- theorem-grade, no PSLQ needed.

SENTINELS (pipeline gate; all must PASS or results are diagnostic only):
  S1: B_i^2 = 9 B_i (exact, all i)             [Sec 2.1 bounce identity]
  S2: rank(B_x) = 2 (exact, sympy over ZZ)
  S3: <A1, T_xT_yT_z>/48 = +/-1/6 across 6 orderings  [v419 known value]
  S4 (AMENDED after first run -- route mismatch disclosed): the documented
      {58/21 (x2), -2/3 (x4)} is the OBLIQUE diagonal-block spectrum in the
      adapted direct-sum basis of Sec 2.4, NOT the orthogonal compression.
      The orthogonal compression P T0 P on im S' has its own independently
      documented exact value: Tr = 36/5 (t0_bias_provenance_audit, v419).
      S4' := Tr(T0 orthogonally compressed to im S') == 36/5, and the
      spectrum must show a (2,4) multiplicity split (the same doublet in its
      orthogonal incarnation). First-run spectrum: {18/5 x2, 0 x4} --
      2*(18/5) = 36/5 exact, cross-validated. Doublet := eigenspace(18/5).

CONSTRUCTIONS: T blocks / to_exact_int / inner / norm2 imported from
  bcc_diagonal_channel_composition.py (same chain as bcc_oriented_volume_pairing).
  P_x := B_x/9, B_i := T_i T_{-i} (positive-letter bounce family; family choice
  disclosed -- primed family B'_i = T_{-i} T_i not probed in this pass).

DIGIT DISCIPLINE: no target constants anywhere in this script; all gates are
  structural (sign patterns, discriminant signs, exact set membership).
  NEGATIVE results recorded as-is.

Results -> bcc_fiber_chirality_probe_results.txt (same dir)
"""

import io
import importlib.util
import itertools
import sys
from fractions import Fraction

import numpy as np
import sympy as sp

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_fiber_chirality_probe_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


# ---------------------------------------------------------------------------
# Load exact constructions (reused verbatim, no reinvention)
# ---------------------------------------------------------------------------
log("=" * 78)
log("bcc_fiber_chirality_probe : bare-tour rotation on the 2D flat fiber")
log("=" * 78)

_spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)

tei = prevmod.to_exact_int
inner = prevmod.inner

_Td = prevmod.ref.build_T_matrices()
T = {
    'x': tei(_Td[(1, 0, 0)]), 'X': tei(_Td[(-1, 0, 0)]),
    'y': tei(_Td[(0, 1, 0)]), 'Y': tei(_Td[(0, -1, 0)]),
    'z': tei(_Td[(0, 0, 1)]), 'Z': tei(_Td[(0, 0, -1)]),
    '0': tei(_Td[(0, 0, 0)]),
}
REV = dict(zip('xyzXYZ', 'XYZxyz'))
T0 = T['0']
Tx, Ty, Tz = T['x'], T['y'], T['z']
Bpos = {i: T[i] @ T[REV[i]] for i in 'xyz'}
Bx, By, Bz = Bpos['x'], Bpos['y'], Bpos['z']
Sprime = Bx + By + Bz

perms3 = list(itertools.permutations('xyz'))
axmat = {'x': Tx, 'y': Ty, 'z': Tz}
triple = {w: axmat[w[0]] @ axmat[w[1]] @ axmat[w[2]] for w in perms3}


def perm_sign(w, base=('x', 'y', 'z')):
    idx = [base.index(c) for c in w]
    inv = sum(1 for a in range(3) for b in range(a + 1, 3) if idx[a] > idx[b])
    return -1 if inv % 2 else 1


A1 = np.zeros_like(Tx)
for w in perms3:
    A1 = A1 + perm_sign(w) * triple[w]

log("\n[LOAD] T blocks, B_i, S' = B_x+B_y+B_z, A1 built (exact int).")

# ---------------------------------------------------------------------------
# SENTINELS
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("SENTINELS")
log("=" * 78)

sentinel_pass = True

ok = all(np.array_equal(Bpos[i] @ Bpos[i], 9 * Bpos[i]) for i in 'xyz')
sentinel_pass &= ok
log(f"  S1  B_i^2 == 9*B_i (all i): {'PASS' if ok else 'FAIL'}")

rank_Bx = sp.Matrix(Bx.tolist()).rank()
ok = (rank_Bx == 2)
sentinel_pass &= ok
log(f"  S2  rank(B_x) = {rank_Bx} (expect 2): {'PASS' if ok else 'FAIL'}")

s3_vals = [Fraction(int(inner(A1, triple[w])), 48) for w in perms3]
ok = all(v == perm_sign(w) * Fraction(1, 6) for v, w in zip(s3_vals, perms3))
sentinel_pass &= ok
log(f"  S3  <A1,T_sigma>/48 = sgn(sigma)/6 across 6 orderings: {'PASS' if ok else 'FAIL'}")
log(f"      values: {[str(v) for v in s3_vals]}")


# ---------------------------------------------------------------------------
# Exact linear algebra helpers
# ---------------------------------------------------------------------------
def integer_column_basis(Mint, expected_rank):
    """Greedy integer column basis of an exact-int matrix, rank certified by
    positive Gram determinant (exact int via python ints)."""
    cols = []
    for j in range(Mint.shape[1]):
        c = [int(v) for v in Mint[:, j]]
        cand = cols + [c]
        G = [[sum(a * b for a, b in zip(u, v)) for v in cand] for u in cand]
        if sp.Matrix(G).det() > 0:
            cols.append(c)
        if len(cols) == expected_rank:
            break
    assert len(cols) == expected_rank, "column basis extraction failed"
    return sp.Matrix(list(map(list, zip(*cols))))  # 20 x r, exact int


def compress(V, W):
    """Compression of 20x20 W onto span(V): returns (C, M, G) with
    C = G^{-1} V^T W V (the operator matrix in basis V, exact Rational),
    M = V^T W V (the associated bilinear form), G = V^T V (the metric)."""
    Vs = V
    Ws = sp.Matrix(W.tolist()) if isinstance(W, np.ndarray) else W
    M = Vs.T * Ws * Vs
    G = Vs.T * Vs
    C = G.inv() * M
    return C, M, G


NIVEN_SET = {sp.Rational(0), sp.Rational(1, 4), sp.Rational(1, 2),
             sp.Rational(3, 4), sp.Rational(1)}


def rotation_invariants(C, M, label):
    """Extract (trace, det, disc, Pf, cos^2) and report. All exact."""
    t = sp.nsimplify(C.trace())
    d = sp.nsimplify(C.det())
    disc = sp.simplify(t ** 2 - 4 * d)
    pf = sp.nsimplify((M[0, 1] - M[1, 0]) / 2)   # skew invariant of the form, fixed basis orientation
    log(f"\n  {label}")
    log(f"    tr = {t}   det = {d}   disc = tr^2-4det = {disc}   Pf(skew) = {pf}")
    if C == sp.zeros(2, 2):
        log("    DEGENERATE: compression is exactly zero.")
        return dict(t=t, d=d, disc=disc, pf=pf, kind='zero', cos2=None)
    if disc < 0:
        cos2 = sp.simplify(t ** 2 / (4 * d))
        r2 = d
        in_niven = cos2 in NIVEN_SET
        log(f"    COMPLEX PAIR: lambda = r e^{{+/-i theta}},  r^2 = {r2},  cos^2(theta) = {cos2}")
        log(f"    P5 dichotomy: cos^2 in {{0,1/4,1/2,3/4,1}} ? {in_niven}"
            f"  => theta/pi {'RATIONAL-compatible' if in_niven else 'IRRATIONAL (Niven, theorem-grade)'}")
        return dict(t=t, d=d, disc=disc, pf=pf, kind='complex', cos2=cos2)
    log("    REAL SPECTRUM: no rotation (disc >= 0).")
    return dict(t=t, d=d, disc=disc, pf=pf, kind='real', cos2=None)


# ---------------------------------------------------------------------------
# STAGE A -- fiber at x: im(B_x/9), exact integer basis
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("STAGE A -- compression of bare tours onto the 2D fiber im(B_x/9)")
log("=" * 78)

Vfib = integer_column_basis(Bx, 2)
log(f"  integer basis of im(B_x): 2 columns extracted, Gram det = {(Vfib.T*Vfib).det()}")

resA = {}
for w in perms3:
    C, M, G = compress(Vfib, triple[w])
    resA[w] = rotation_invariants(C, M, f"A/{''.join(w)} : bare tour T_{w[0]}T_{w[1]}T_{w[2]}")

# P1 gate
p1 = resA[('x', 'y', 'z')]['kind'] == 'complex'
log(f"\n  P1 (complex pair for xyz on fiber): {'PASS' if p1 else 'FAIL -- NEGATIVE as-is'}")

# P2 gate: Pf sign vs permutation parity (among nonzero Pf)
signs = {w: (1 if resA[w]['pf'] > 0 else (-1 if resA[w]['pf'] < 0 else 0)) for w in perms3}
nonzero = [w for w in perms3 if signs[w] != 0]
if nonzero:
    ref_w = nonzero[0]
    align = all(signs[w] * perm_sign(w) == signs[ref_w] * perm_sign(ref_w) for w in nonzero)
    p2a = align and len(nonzero) == 6
else:
    p2a = False
# transpose-reversal: reversal(w) = T_{-c}T_{-b}T_{-a} = (T_aT_bT_c)^T
w0 = ('x', 'y', 'z')
Wt = triple[w0].T.copy()
Ct, Mt, Gt = compress(Vfib, Wt)
inv_t = rotation_invariants(Ct, Mt, "A/rev(xyz) : transpose word T_ZT_YT_X = (T_xT_yT_z)^T")
p2b = (inv_t['pf'] == -resA[w0]['pf']) and (inv_t['t'] == resA[w0]['t']) and (inv_t['d'] == resA[w0]['d'])
log(f"\n  P2a (Pf sign tracks permutation parity, 6/6 nonzero): {'PASS' if p2a else 'FAIL'}")
log(f"  P2b (transpose flips Pf, keeps tr/det): {'PASS' if p2b else 'FAIL'}")

# P3 gate: Pf sign vs <A1, w>/48 sign
p3 = all(signs[w] == (1 if s3_vals[k] > 0 else -1) for k, w in enumerate(perms3)) if all(signs[w] != 0 for w in perms3) else False
log(f"  P3 (Pf sign == sign(<A1,w>/48), 6/6): {'PASS' if p3 else 'FAIL'}")
if all(signs[w] != 0 for w in perms3):
    ratios = [sp.nsimplify(resA[w]['pf'] / sp.Rational(s3_vals[k].numerator, s3_vals[k].denominator))
              for k, w in enumerate(perms3)]
    log(f"      Pf / (<A1,w>/48) ratios: {ratios}"
        f"  {'(CONSTANT)' if len(set(ratios)) == 1 else '(non-constant -- observation only)'}")

# T0-terminated tours (terminal single settlement, both attachment orders)
log("\n  -- T0-terminated tours on the fiber (terminal single settlement) --")
for tag, Wm in (("T0.(xyz)", T0 @ triple[w0]), ("(xyz).T0", triple[w0] @ T0)):
    C, M, G = compress(Vfib, Wm)
    rotation_invariants(C, M, f"A/{tag}")

# ---------------------------------------------------------------------------
# STAGE B -- the 58/21 doublet inside im S'
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("STAGE B -- the 58/21 T0-doublet inside im S' (the Sec 2.8 unresolved pair)")
log("=" * 78)

V6 = integer_column_basis(Sprime, 6)
log(f"  integer basis of im(S'): 6 columns, Gram det = {(V6.T*V6).det()}")

C6, M6, G6 = compress(V6, T0)
cp = C6.charpoly()
factored = sp.factor(cp.as_expr())
log(f"  charpoly of T0|im S': {factored}")

eigs = dict(C6.eigenvals())
tr6 = sp.nsimplify(C6.trace())
mults = sorted(eigs.values())
ok = (tr6 == sp.Rational(36, 5)) and (mults == [2, 4])
sentinel_pass &= ok
log(f"  S4' Tr(T0|im S' orth) == 36/5 and (2,4) split: {'PASS' if ok else 'FAIL'}"
    f"   Tr = {tr6}, spectrum = {eigs}")
log("      [route note] doc's {58/21, -2/3} = OBLIQUE block spectrum (Sec 2.4"
    " adapted basis); this is the orthogonal compression, cross-validated by"
    " the independent exact Tr(PT0P) = 36/5 (v419 audit).")

doublet_ev = [ev for ev, m in eigs.items() if m == 2][0]
log(f"  doublet eigenvalue (orthogonal route): {doublet_ev}")

# doublet basis inside im S', lifted to 20D (exact Rational)
K = (C6 - doublet_ev * sp.eye(6)).nullspace()
assert len(K) == 2, f"doublet nullspace dim = {len(K)}"
U = V6 * sp.Matrix.hstack(*K)   # 20 x 2, exact Rational
log(f"  doublet basis lifted to 20D: 2 exact-rational columns, Gram det = {sp.nsimplify((U.T*U).det())}")

resB = {}
for w in perms3:
    C, M, G = compress(U, triple[w])
    resB[w] = rotation_invariants(C, M, f"B/{''.join(w)} : bare tour on 58/21 doublet")

p4 = resB[('x', 'y', 'z')]['kind'] == 'complex'
log(f"\n  P4 (complex pair on the 58/21 doublet => chirality resolves it): "
    f"{'PASS' if p4 else 'FAIL -- NEGATIVE as-is'}")

signsB = {w: (1 if resB[w]['pf'] > 0 else (-1 if resB[w]['pf'] < 0 else 0)) for w in perms3}
if all(signsB[w] != 0 for w in perms3):
    parity_ok = all(signsB[w] == signsB[('x', 'y', 'z')] * perm_sign(w) for w in perms3)
    log(f"  B-side parity tracking (Pf sign = sgn(sigma) x ref): {'YES' if parity_ok else 'NO'}")

# T0-terminated on doublet (T0 acts as 58/21 * I here -- identity up to scale; report anyway)
C, M, G = compress(U, T0 @ triple[w0])
rotation_invariants(C, M, "B/T0.(xyz) : settled tour on doublet (T0 = 58/21 on this subspace)")

# ---------------------------------------------------------------------------
# STAGE C -- scope of the skew annihilation (post-run extension, disclosed)
# ---------------------------------------------------------------------------
# First run: ALL 14 probed compressions had Pf(skew) == 0 exactly. Mechanism
# suspicion: P_x = B_x/9 is itself a bounce = measurement (Sec 2.6a), so the
# sandwich IS rule II acting at operator level. But operator-level vanishing
# for ALL M is impossible (K = uv^T - vu^T restricted to the fiber is nonzero),
# so the vanishing has a nontrivial scope. Map it:
#   C1: Pf of A1 itself on the fiber (does the fiber see ANY skew object?)
#   C2: all 6^3 = 216 signed-letter L=3 words -- count nonzero Pf
#   C3: words with T0 insertions and L=2 words -- count nonzero Pf
#   C4: generic non-algebra skew sanity check (must be nonzero, else the
#       fiber-restriction map itself is broken -- pipeline gate)
log("\n" + "=" * 78)
log("STAGE C -- scope of the fiber skew annihilation")
log("=" * 78)

Vnp = np.array(Vfib.tolist(), dtype=object)   # 20x2 exact int, object to avoid overflow


def pf_on_fiber(Wnp):
    Mf = Vnp.T @ Wnp @ Vnp
    return (Mf[0, 1] - Mf[1, 0])


# C4 first (pipeline gate): a generic skew matrix must have nonzero Pf on fiber
u = np.array([int(v) for v in Vnp[:, 0]], dtype=object)
v = np.array([int(v) for v in Vnp[:, 1]], dtype=object)
Kgen = np.outer(u, v) - np.outer(v, u)
pf_gen = pf_on_fiber(Kgen)
ok = (pf_gen != 0)
log(f"\n  C4  generic skew K=uv^T-vu^T on fiber: Pf = {pf_gen}  (must be nonzero): "
    f"{'PASS' if ok else 'FAIL -- restriction map broken'}")
sentinel_pass &= ok

# C1: A1 on the fiber
pf_A1 = pf_on_fiber(A1.astype(object))
log(f"  C1  Pf(A1 restricted to fiber) = {pf_A1}"
    f"  ({'fiber sees A1 skew content' if pf_A1 != 0 else 'A1 invisible to fiber -- EXACT ZERO'})")

# C2: all 216 signed-letter L=3 words
letters6 = ['x', 'y', 'z', 'X', 'Y', 'Z']
Tobj = {k: T[k].astype(object) for k in letters6 + ['0']}
nonzero_words = []
for a in letters6:
    for b in letters6:
        for c in letters6:
            W3 = Tobj[a] @ Tobj[b] @ Tobj[c]
            pf = pf_on_fiber(W3)
            if pf != 0:
                nonzero_words.append((a + b + c, pf))
log(f"\n  C2  L=3 signed-letter words with nonzero fiber Pf: {len(nonzero_words)} / 216")
for wname, pf in nonzero_words[:40]:
    log(f"        {wname}: Pf = {pf}")
if len(nonzero_words) > 40:
    log(f"        ... ({len(nonzero_words) - 40} more)")

# C3: L=2 words and T0-inserted L=3 words (mid-insertion, the rule-II shape)
nonzero_L2 = [(a + b, pf_on_fiber(Tobj[a] @ Tobj[b]))
              for a in letters6 for b in letters6
              if pf_on_fiber(Tobj[a] @ Tobj[b]) != 0]
log(f"\n  C3a L=2 words with nonzero fiber Pf: {len(nonzero_L2)} / 36")
for wname, pf in nonzero_L2[:20]:
    log(f"        {wname}: Pf = {pf}")
nonzero_T0 = []
for a in letters6:
    for b in letters6:
        for c in letters6:
            Wm = Tobj[a] @ Tobj['0'] @ Tobj[b] @ Tobj[c]
            pf = pf_on_fiber(Wm)
            if pf != 0:
                nonzero_T0.append((a + '0' + b + c, pf))
log(f"  C3b L=3 words with one mid T0 insertion, nonzero fiber Pf: {len(nonzero_T0)} / 216")
for wname, pf in nonzero_T0[:20]:
    log(f"        {wname}: Pf = {pf}")
if len(nonzero_T0) > 20:
    log(f"        ... ({len(nonzero_T0) - 20} more)")

# ---------------------------------------------------------------------------
# VERDICT
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("VERDICT")
log("=" * 78)
log(f"  SENTINELS: {'ALL PASS' if sentinel_pass else 'FAIL -- diagnostic only'}")
for gate, val in (("P1 fiber rotation", p1), ("P2a parity of Pf", p2a),
                  ("P2b transpose flip", p2b), ("P3 sign match with A1 pairing", p3),
                  ("P4 doublet resolved by chirality", p4)):
    log(f"  {gate}: {'PASS' if val else 'FAIL'}")
log("  P5: see per-word cos^2 dichotomy lines above (exact, Niven theorem-grade).")

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n[WRITTEN] {OUT_PATH}")
