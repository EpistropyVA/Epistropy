# -*- coding: utf-8 -*-
"""
t0_bias_provenance_audit.py -- provenance audit for the doc claim:

  "分支T0偏置: Tr(T0) = 0, but Tr(P T0 P) = +4 (P为6维承重投影,即
   rank(B_x+B_y+B_z)=6的承重), 正交补为-4: 分支携带正T0记录,全局账面守恒."

  (B_i := T_{-i} T_i bounce operators, 20x20 integer transfer algebra.)

CONTRADICTION under test: bounce_record_fraction_sieve.py's fresh exact
computation of Tr(P T0 P) with P = spectral orthogonal projector onto
im(B_x+B_y+B_z) (a genuine rank-6 projector, Tr(P)=6 confirmed) gives
36/5 = 7.2, not 4 (sentinel logged as FAIL there).

This script does NOT re-derive from scratch -- it reuses the exact
constructions verbatim (imported as modules):
  - bcc_diagonal_channel_composition.py : to_exact_int, norm2, inner,
    ref.build_T_matrices()  (7 hopping blocks incl. on-site T0)
  - bcc_bounce_projector_anatomy.py's A5 pattern: P = B_x/9 (single-axis,
    rank-2, idempotent since B_x^2=9B_x) -- this is the ORIGINAL source of
    the "+4" number (bcc_bounce_projector_anatomy_results.txt line 31:
    "Tr(P T0 P) = 4"), rebuilt here from the same T matrices.
  - bounce_record_fraction_sieve.py's sentinel pattern: spectral rational
    orthogonal projector onto im(S), S = B_x+B_y+B_z (rank 6) -- this is
    the projector the DOC TEXT describes ("6维承重投影, rank(Bx+By+Bz)=6").

Candidates for P T0 P, computed exactly (sympy Rational / exact rational
Gaussian elimination for nullspaces, no floats):

  (a) P = spectral orthogonal projector onto im(S), S = B_x+B_y+B_z
      (genuine rank-6 projector; this is what the doc SAYS P is)
  (b) P = B_x/9  (single-axis rank-2 idempotent; this is what the ORIGINAL
      A5 computation in bcc_bounce_projector_anatomy.py actually used)
      -- also By/9, Bz/9 by symmetry
  (c) P = spectral orthogonal projector onto im(S'), S' = sum_i T_i^T T_i
      (a DIFFERENT operator from S = sum_i T_i T_i^T = sum_i B_i; per
      bcc_doc_audit_three_claims.py's own C1, S and S' are NOT the same
      matrix -- S' is "Sp" there). NOTE: since T_{-i} = T_i^T in this
      algebra (confirmed in bcc_doc_audit_three_claims.py line 47:
      T['X'] = T['x'].T), B_i = T_i T_{-i} = T_i T_i^T, so S = sum B_i is
      the "outer" Gram sum; S' = sum T_i^T T_i is the "inner" Gram sum --
      genuinely different matrices in general (non-normal T_i).
  (d) P_non_orth = S/9 itself used AS-IS in Tr(P T0 P) even though A2
      already showed S^2 is NOT proportional to S (S is not idempotent,
      not a genuine projector) -- included only because the doc's "6维"
      phrase might sloppily mean "the raw S/9 operator" rather than a
      true spectral projector. Reported for completeness, not endorsed.
  (e) 6-dim "bearing" projector interpreted as the DIRECT SUM of the three
      individual rank-2 image spaces of B_x, B_y, B_z, built via the union
      of their (A1-listed) exact integer column-space bases and the exact
      rational Gram-projector formula P = V(V^T V)^{-1} V^T. If rank(S)=6
      with S=sum B_i and the three images are independent (rank additive:
      2+2+2=6), this must coincide with (a); computed independently as a
      cross-check that (a) is not an artifact of the spectral eigenbasis
      construction route.

For each candidate: Tr(P), Tr(P T0 P) exact, and (Tr(T0) - Tr(PT0P)) as
the "orthogonal complement" trace the doc claims is -4.

Results -> t0_bias_provenance_audit_results.txt (same dir)
"""

import io
import importlib.util
import itertools
import sys
from fractions import Fraction

import numpy as np
from sympy import Matrix, eye

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/t0_bias_provenance_audit_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


log("=" * 78)
log("t0_bias_provenance_audit : which P reproduces the doc's Tr(P T0 P) = +4 ?")
log("=" * 78)

# ---------------------------------------------------------------------------
# Load exact constructions (reused verbatim, no reinvention)
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)

tei = prevmod.to_exact_int
_Td = prevmod.ref.build_T_matrices()
T = {
    'x': tei(_Td[(1, 0, 0)]), 'X': tei(_Td[(-1, 0, 0)]),
    'y': tei(_Td[(0, 1, 0)]), 'Y': tei(_Td[(0, -1, 0)]),
    'z': tei(_Td[(0, 0, 1)]), 'Z': tei(_Td[(0, 0, -1)]),
    '0': tei(_Td[(0, 0, 0)]),
}
REV = dict(zip('xyzXYZ', 'XYZxyz'))
T0 = T['0']
n = 20

trT0 = int(sum(int(T0[i, i]) for i in range(n)))
log(f"\n[prep] Tr(T0) = {trT0} (doc claim: 0)")

# confirm T_{-i} = T_i^T (algebra fact used to distinguish S vs S')
for i in 'xyz':
    ok = np.array_equal(T[REV[i]], T[i].T)
    log(f"  T_{REV[i]} == T_{i}^T : {'PASS' if ok else 'FAIL'}")

B = {i: T[i] @ T[REV[i]] for i in 'xyz'}   # B_i = T_i T_{-i} = T_i T_i^T
S = B['x'] + B['y'] + B['z']               # "outer" Gram sum
Sprime = T['x'].T @ T['x'] + T['y'].T @ T['y'] + T['z'].T @ T['z']  # "inner" Gram sum

for i in 'xyz':
    ok = np.array_equal(B[i] @ B[i], 9 * B[i])
    log(f"  B_{i}^2 == 9*B_{i} : {'PASS' if ok else 'FAIL'}")

T0_sym = Matrix(n, n, lambda r, c: int(T0[r, c]))


def eigenspace_basis(Msym, lam):
    return (Msym - eye(Msym.shape[0]) * lam).nullspace()


def rational_projector(basis_vectors):
    V = Matrix.hstack(*basis_vectors)
    G = V.T * V
    return V * G.inv() * V.T


def report(cid, desc, P):
    trP = P.trace()
    PT0P = P * T0_sym * P
    tr = PT0P.trace()
    comp = trT0 - tr
    log(f"\n  [{cid}] {desc}")
    log(f"        Tr(P) = {trP}")
    log(f"        Tr(P T0 P) = {tr}")
    log(f"        Tr(T0) - Tr(PT0P)  [claimed 'orthogonal complement'] = {comp}")
    return tr, trP


results = []

# ---------------------------------------------------------------------------
# (a) spectral orthogonal projector onto im(S), S = B_x+B_y+B_z  -- rank 6
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("(a) P = spectral orthogonal projector onto im(S), S = B_x+B_y+B_z")
log("    [this is what the DOC TEXT describes: 'P为6维承重投影, rank(Bx+By+Bz)=6']")
log("=" * 78)
S_sym = Matrix(n, n, lambda r, c: int(S[r, c]))
rkS = S_sym.rank()
log(f"  rank(S) = {rkS} (expect 6)")
basis_S15 = eigenspace_basis(S_sym, 15)
basis_S6 = eigenspace_basis(S_sym, 6)
log(f"  dim V_15(S) = {len(basis_S15)}, dim V_6(S) = {len(basis_S6)} (expect 2, 4)")
P_a = rational_projector(basis_S15 + basis_S6)
tr_a, trP_a = report("a", "spectral orthogonal projector onto im(S), rank 6", P_a)
results.append(("a", "spectral proj onto im(B_x+B_y+B_z), rank 6", trP_a, tr_a))

# ---------------------------------------------------------------------------
# (b) P = B_i/9, single axis, rank 2 -- the ORIGINAL source of "+4"
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("(b) P = B_i/9, single-axis rank-2 idempotent projector (i = x,y,z)")
log("    [this is what bcc_bounce_projector_anatomy.py's A5 ACTUALLY used --")
log("     see bcc_bounce_projector_anatomy_results.txt line 31: 'Tr(P T0 P) = 4']")
log("=" * 78)
for i in 'xyz':
    Bi_sym = Matrix(n, n, lambda r, c, i=i: int(B[i][r, c]))
    Pi = Bi_sym / 9
    # idempotency check
    idem = (Pi * Pi - Pi)
    is_idem = all(v == 0 for v in idem)
    log(f"\n  axis {i}: B_{i}/9 idempotent: {is_idem}")
    tr_b, trP_b = report(f"b_{i}", f"P = B_{i}/9, single-axis rank-2 idempotent projector", Pi)
    results.append((f"b_{i}", f"single-axis P = B_{i}/9, rank 2", trP_b, tr_b))

# ---------------------------------------------------------------------------
# (c) spectral orthogonal projector onto im(S'), S' = sum T_i^T T_i
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("(c) P = spectral orthogonal projector onto im(S'), S' = sum_i T_i^T T_i")
log("    [S' is a DIFFERENT matrix from S = sum B_i; per bcc_doc_audit_")
log("     three_claims.py's own C1 test, 3M == 2S'^2 - 10S' (S' version), while")
log("     the S version of the SAME identity FAILS at 152/400 entries --")
log("     confirming S and S' are structurally distinct objects here.]")
log("=" * 78)
Sprime_sym = Matrix(n, n, lambda r, c: int(Sprime[r, c]))
rkSp = Sprime_sym.rank()
log(f"  rank(S') = {rkSp}")
eigSp = Sprime_sym.eigenvals()
log(f"  eigenvalues of S': { {str(k): int(v) for k, v in eigSp.items()} }")
basis_Sp_all = []
for lam in sorted({k for k in eigSp.keys() if k != 0}, key=lambda x: float(x)):
    bv = eigenspace_basis(Sprime_sym, lam)
    basis_Sp_all.extend(bv)
    log(f"    eigenspace at {lam}: dim {len(bv)}")
P_c = rational_projector(basis_Sp_all)
tr_c, trP_c = report("c", "spectral orthogonal projector onto im(S'), rank = rank(S')", P_c)
results.append(("c", "spectral proj onto im(sum T_i^T T_i)", trP_c, tr_c))

# ---------------------------------------------------------------------------
# (d) non-orthogonal P_raw = S/9 used as-is (NOT idempotent -- A2 already
#     showed S^2 is not proportional to S; included for completeness only)
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("(d) P_raw = S/9 used AS-IS (non-idempotent, NOT a genuine projector --")
log("    included only in case doc's '6维' meant the raw un-normalized S/9)")
log("=" * 78)
S2_sym = S_sym * S_sym
is_idem_S = (S2_sym == 9 * S_sym)
log(f"  (S/9)^2 == S/9 (i.e. S^2 == 9S): {is_idem_S}  (A2 already found this False)")
Praw = S_sym / 9
tr_d, trP_d = report("d", "P_raw = S/9 (non-idempotent, reported for completeness)", Praw)
results.append(("d", "non-orthogonal P_raw = S/9 (not a real projector)", trP_d, tr_d))

# ---------------------------------------------------------------------------
# (e) direct-sum cross-check: union of individual B_i image bases -> should
#     coincide with (a) if rank additive (2+2+2=6)
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("(e) direct-sum cross-check: P built from union of exact integer column-")
log("    space bases of B_x, B_y, B_z (A1-style), NOT via spectral eigenbasis")
log("    of S -- verifies (a) is not an eigenbasis-route artifact")
log("=" * 78)
cols = []
for i in 'xyz':
    Bi_sym = Matrix(n, n, lambda r, c, i=i: int(B[i][r, c]))
    cols.extend(Bi_sym.columnspace())
log(f"  total basis vectors collected: {len(cols)} (expect 6 if independent)")
P_e = rational_projector(cols)
tr_e, trP_e = report("e", "direct-sum union of im(B_x), im(B_y), im(B_z)", P_e)
results.append(("e", "union of individual B_i column spaces, rank 6", trP_e, tr_e))
log(f"\n  P_e == P_a (same projector as spectral route (a))? "
    f"{(P_e - P_a).equals(Matrix.zeros(n, n))}")

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("SUMMARY TABLE")
log("=" * 78)
log(f"\n{'cand':>6} | {'Tr(P)':>6} | {'Tr(PT0P)':>10} | {'matches +4?':>12} | description")
log("-" * 78)
for cid, desc, trP, tr in results:
    match = "YES" if tr == 4 else "no"
    log(f"{cid:>6} | {str(trP):>6} | {str(tr):>10} | {match:>12} | {desc}")

log("\n" + "=" * 78)
log("VERDICT")
log("=" * 78)
matches_4 = [r for r in results if r[3] == 4]
matches_6dim_and_4 = [r for r in matches_4 if r[2] == 6]
log(f"\nCandidates reproducing Tr(PT0P)=4: {[r[0] for r in matches_4]}")
log(f"Of those, candidates that are ALSO rank-6 (Tr(P)=6, matching the doc's")
log(f"'6维承重投影' description): {[r[0] for r in matches_6dim_and_4]}")

if matches_6dim_and_4:
    log("\n=> DOC-CORRECT-UNDER-DEFINITION-X: a rank-6 projector reproducing +4 exists.")
elif matches_4:
    log("\n=> DOC-ROT: Tr(PT0P)=4 IS reproducible, but only under projector(s) "
        f"{[r[0] for r in matches_4]} which are NOT rank 6 (they are rank "
        f"{[r[2] for r in matches_4]}). The doc's own description of P as "
        "'6维承重投影, rank(Bx+By+Bz)=6' does NOT match the object that "
        "actually produces +4 (that object is the single-axis P=B_i/9, rank 2, "
        "from bcc_bounce_projector_anatomy.py's A5). The genuine rank-6 "
        "projector onto im(B_x+B_y+B_z) gives 36/5 = 7.2, not 4 (candidate a). "
        "36/5 is CORRECT under the doc's own stated definition of P; the "
        "doc's numeral '+4' is a carried-over number from a DIFFERENT "
        "(single-axis, rank-2) object, mislabeled as the rank-6 object.")
else:
    log("\n=> DOC-ROT: no tested definition of P reproduces +4 at all.")

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(_LOG) + '\n')
log(f"\n[results written to {OUT_PATH}]")
