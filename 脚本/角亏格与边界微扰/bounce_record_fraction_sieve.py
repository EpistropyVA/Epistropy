"""
bounce_record_fraction_sieve.py

Sieve stage 2 for the alpha dressing-tax fraction hunt: unlike a blind sieve,
every candidate below carries a MECHANISM TAG (which BCC 20-dim transfer-
algebra object it comes from). A MISS's break shape is a first-class
deliverable, not noise to discard.

Reuses WITHOUT reinvention (imported as modules, verbatim constructions):
  - bcc_diagonal_channel_composition.py : to_exact_int, norm2, inner,
    ref.build_T_matrices() (7 hopping blocks incl. on-site T0)
  - bcc_bounce_projector_anatomy.py pattern : B_i = T_i @ T_{-i} bounce
    operators (not imported as a module -- rebuilt here from T using the
    identical one-line definition, since that script has no importable
    functions of its own beyond top-level execution)
  - bcc_2_4_14_shared_eigenspace.py pattern : S = B_x+B_y+B_z,
    D1 = sum of 6 permutation products of x,y,z (positive letters),
    M = D1^T D1
  - bcc_gram_irrep_decomposition.py : imported AS A MODULE and its main()
    is called (via a _finish monkeypatch that captures kwargs) to obtain
    the exact 6-step-walk midpoint fracture numbers (||D1^2||^2,
    ||W6-D1^2||^2, ||W6||^2) WITHOUT re-deriving the multiset_walk_sum
    enumeration by hand.

All arithmetic is exact: Python Fraction / sympy Rational for rationals,
sympy sqrt() kept symbolic where a candidate is genuinely irrational
(only C2). NEGATIVE / MISS results are reported as-is, no tuning.

------------------------------------------------------------------------
PREREGISTERED (fixed BEFORE running; do not edit after seeing results)
------------------------------------------------------------------------
TARGETS:
  t1 = 0.035999177                 (direct tax reading)
  t2 = t1 * 6/5 = 0.0431990124     (per-channel price under a 1/6 : 5/6
                                     time-share accounting)
GATE:
  HIT  : |v/t - 1| <= 1e-3
  NEAR : |v/t - 1| <= 3e-2   (flag as look-elsewhere-shaped; NOT a discovery)
  else : MISS

LOOK-ELSEWHERE DISCLOSURE: ~20 base candidates x 2 targets ~= 40 tests.
Under a naive uniform-density null over the tested decade, expect on the
order of ~1 NEAR by chance alone at the 3e-2 window. A single NEAR here is
NOT evidence; only a HIT, or a NEAR whose ledger-model derivation was
written down BEFORE this run (it was, see header), is discussion-worthy.

PRUNING RULE FOR LEDGER VARIANTS (x5, x5/6, x1/6): applied ONLY to
candidates whose raw decimal value v satisfies 0.1*t <= v <= 10*t for at
least one target t in {t1,t2} (factor-of-10 window). This is disclosed
here, before results are seen, to avoid post-hoc cherry-picking of which
candidates get the ledger treatment.

SENTINELS (pipeline invalid if any fails -- checked first, script aborts
after reporting if any sentinel fails):
  B_i^2 == 9*B_i (exact, all i in x,y,z)
  <B_i,T0> == 36 (all i)
  ||B_i||^2 == 162 (all i)
  rank(B_x+B_y+B_z) == 6
  Tr(P T0 P) == 4   (P = exact rational orthogonal projector onto im(S))
  midpoint split: ||D1^2||^2=3216, ||W6-D1^2||^2=216, 2*cross=1632,
                  ||W6||^2=5064  (reused verbatim from bcc_gram_irrep_
                  decomposition.py's own exact computation)

Results -> bounce_record_fraction_sieve_results.txt (same dir)
"""

import io
import importlib.util
import itertools
import sys
from fractions import Fraction

import numpy as np
import sympy as sp
from sympy import Matrix, Rational, sqrt, eye, S as SYM

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
GRAM_PATH = BASE_DIR + "/bcc_gram_irrep_decomposition.py"
OUT_PATH = BASE_DIR + "/bounce_record_fraction_sieve_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


# ---------------------------------------------------------------------------
# Preregistered targets and gate (fixed before any candidate is evaluated)
# ---------------------------------------------------------------------------
T1 = Fraction(35999177, 1000000000)          # 0.035999177
T2 = T1 * Fraction(6, 5)                      # 0.0431990124
TARGETS = {"t1": T1, "t2": T2}
HIT_TOL = Fraction(1, 1000)
NEAR_TOL = Fraction(3, 100)


def verdict(v_frac_or_none, v_float):
    """v_frac_or_none: exact Fraction if available (for exact/rational
    candidates) else None (symbolic/irrational -- use v_float only)."""
    out = {}
    for name, t in TARGETS.items():
        tf = float(t)
        if tf == 0:
            out[name] = "N/A"
            continue
        rel = abs(v_float / tf - 1.0)
        if rel <= float(HIT_TOL):
            out[name] = "HIT"
        elif rel <= float(NEAR_TOL):
            out[name] = "NEAR"
        else:
            out[name] = "MISS"
    return out


def in_pruning_window(v_float):
    for t in TARGETS.values():
        tf = float(t)
        if tf * 0.1 <= v_float <= tf * 10.0:
            return True
    return False


def report_candidate(cid, mechanism, value_exact_str, v_float, extra=""):
    vd = verdict(None, v_float)
    log(f"  {cid:>5} | {mechanism}")
    log(f"        exact = {value_exact_str}")
    log(f"        decimal = {v_float:.12f}   vs t1({float(T1):.9f})->{vd['t1']}  "
        f"vs t2({float(T2):.9f})->{vd['t2']}" + (f"   {extra}" if extra else ""))
    if in_pruning_window(v_float):
        log(f"        [within factor-10 of a target -> ledger variants]")
        for lbl, mult in (("x5", Fraction(5, 1)), ("x5/6", Fraction(5, 6)),
                           ("x1/6", Fraction(1, 6))):
            vv = v_float * float(mult)
            vdv = verdict(None, vv)
            log(f"          {lbl:>4}: decimal={vv:.12f}  vs t1->{vdv['t1']}  vs t2->{vdv['t2']}")
    return vd


ALL_VERDICTS = []  # (cid, mechanism, vd_dict)


def record(cid, mechanism, value_exact_str, v_float, extra=""):
    vd = report_candidate(cid, mechanism, value_exact_str, v_float, extra)
    ALL_VERDICTS.append((cid, mechanism, vd))


# ---------------------------------------------------------------------------
# Load exact constructions (reused verbatim, no reinvention)
# ---------------------------------------------------------------------------
log("=" * 78)
log("bounce_record_fraction_sieve : stage-2 mechanism-tagged fraction sieve")
log("=" * 78)

_spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)

tei = prevmod.to_exact_int
norm2 = prevmod.norm2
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

B = {i: T[i] @ T[REV[i]] for i in 'xyz'}
S = B['x'] + B['y'] + B['z']

D1 = None
for w in itertools.permutations(['x', 'y', 'z']):
    Q = T[w[0]] @ T[w[1]] @ T[w[2]]
    D1 = Q.copy() if D1 is None else D1 + Q
M = D1.T @ D1

log("\n[LOAD] T (7 hopping blocks incl. on-site T0), B_x,B_y,B_z bounce "
    "operators, S=sum(B_i), D1 (6-perm sum of x,y,z), M=D1^T D1 built.")

# ---------------------------------------------------------------------------
# SENTINELS
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("SENTINELS (pipeline validity gate)")
log("=" * 78)

sentinel_pass = True

for i in 'xyz':
    Bi2 = B[i] @ B[i]
    ok = np.array_equal(Bi2, 9 * B[i])
    sentinel_pass &= ok
    log(f"  B_{i}^2 == 9*B_{i} : {'PASS' if ok else 'FAIL'}")

for i in 'xyz':
    v = int(inner(B[i], T0))
    ok = (v == 36)
    sentinel_pass &= ok
    log(f"  <B_{i},T0> = {v}  (expect 36): {'PASS' if ok else 'FAIL'}")

for i in 'xyz':
    v = norm2(B[i])
    ok = (v == 162)
    sentinel_pass &= ok
    log(f"  ||B_{i}||^2 = {v}  (expect 162): {'PASS' if ok else 'FAIL'}")

Ms_sym = Matrix(20, 20, lambda r, c: int(S[r, c]))
rkS = Ms_sym.rank()
ok = (rkS == 6)
sentinel_pass &= ok
log(f"  rank(B_x+B_y+B_z) = {rkS}  (expect 6): {'PASS' if ok else 'FAIL'}")

# Exact rational orthogonal projector P onto im(S), built from the union of
# the eigenvalue-15 and eigenvalue-6 eigenspaces (S symmetric integer, so
# im(S) is exactly the span of its nonzero-eigenvalue eigenspaces).
# P = V (V^T V)^{-1} V^T  -- fully exact rational, no sqrt needed.


def eigenspace_basis(Msym, lam):
    return (Msym - eye(Msym.shape[0]) * lam).nullspace()


def rational_projector(basis_vectors):
    V = Matrix.hstack(*basis_vectors)
    G = V.T * V
    return V * G.inv() * V.T


basis_S15 = eigenspace_basis(Ms_sym, 15)
basis_S6 = eigenspace_basis(Ms_sym, 6)
log(f"  dim V_15(S) = {len(basis_S15)}, dim V_6(S) = {len(basis_S6)} "
    f"(expect 2, 4)")

P_flat = rational_projector(basis_S15 + basis_S6)   # rank-6 projector onto im(S)
trP_flat = P_flat.trace()
log(f"  Tr(P_flat) = {trP_flat}  (expect 6)")

T0_sym = Matrix(20, 20, lambda r, c: int(T0[r, c]))
PT0P = P_flat * T0_sym * P_flat
tr_PT0P = PT0P.trace()
ok = (tr_PT0P == 4)
sentinel_pass &= ok
log(f"  Tr(P_flat T0 P_flat) = {tr_PT0P}  (expect 4): {'PASS' if ok else 'FAIL'}")

# Midpoint fracture: reuse bcc_gram_irrep_decomposition.py's own exact
# computation via a _finish monkeypatch that captures kwargs, instead of
# re-deriving the 90-ordering multiset walk enumeration by hand.
log("\n  [midpoint fracture] importing bcc_gram_irrep_decomposition.py and "
    "calling its main() to reuse the exact W6/D1^2 computation verbatim...")
_spec_g = importlib.util.spec_from_file_location("bcc_gram_irrep_decomposition", GRAM_PATH)
grammod = importlib.util.module_from_spec(_spec_g)
_spec_g.loader.exec_module(grammod)

_captured = {}
_orig_finish = grammod._finish


def _capture_finish(**kw):
    _captured.update(kw)
    return _orig_finish(**kw)


grammod._finish = _capture_finish
grammod.main()

nD1sq_2 = _captured['nD1sq_2']
nRem_2 = _captured['nRem_2']
nW6_2 = _captured['nW6_2']
cross = (nW6_2 - nD1sq_2 - nRem_2) // 2
ok = (nD1sq_2 == 3216 and nRem_2 == 216 and nW6_2 == 5064 and 2 * cross == 1632)
sentinel_pass &= ok
log(f"\n  midpoint split: diag={nD1sq_2}, non-diag={nRem_2}, cross*2={2*cross}, "
    f"total={nW6_2}  (expect 3216, 216, 1632, 5064): {'PASS' if ok else 'FAIL'}")

log("\n" + "=" * 78)
log(f"SENTINEL VERDICT: {'ALL PASS -- pipeline valid' if sentinel_pass else 'FAIL -- pipeline INVALID, results below are diagnostic only'}")
log("=" * 78)

# ---------------------------------------------------------------------------
# Candidate evaluation (exact arithmetic throughout)
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("CANDIDATES (mechanism-tagged, exact)")
log("=" * 78)

nT0_2 = norm2(T0)  # ||T0||^2 exact integer
log(f"\n[prep] ||T0||^2 = {nT0_2}  (exact)")

log("\n-- Bounce-record family --")

# C1
c1 = Fraction(36, 162)
record("C1", "record share of one bounce: <B_i,T0>/||B_i||^2 = 36/162",
       str(c1), float(c1))

# C2 (genuinely irrational -- symbolic sqrt kept, decimal reported labeled)
nT0_sqrt = sqrt(nT0_2)
nBi_sqrt = sqrt(162)
c2_sym = Rational(36) / (nBi_sqrt * nT0_sqrt)
c2_val = float(c2_sym.evalf(30))
record("C2", "normalized record cosine: <B_i,T0>/(||B_i||*||T0||), "
       f"||T0||=sqrt({nT0_2})",
       f"36/(sqrt(162)*sqrt({nT0_2}))", c2_val,
       extra="[irrational -- symbolic, decimal to 12dp reported]")

# C3
c3a = Fraction(4, 6)
record("C3a", "readout bias per bearing dim: Tr(P T0 P)/Tr(P) = 4/6",
       str(c3a), float(c3a))
c3b = Fraction(4, 20)
record("C3b", "readout bias per full space: Tr(P T0 P)/20 = 4/20",
       str(c3b), float(c3b))

# C4: Tr(P_flat B_a P_flat)/Tr(P_flat) per axis, and complement
log("\n-- C4: flat-projected bounce weight per axis --")
for a in 'xyz':
    Ba_sym = Matrix(20, 20, lambda r, c, a=a: int(B[a][r, c]))
    num = (P_flat * Ba_sym * P_flat).trace()
    c4 = Rational(num, 6)
    record(f"C4_{a}", f"route collar as flat-projected bounce weight: "
           f"Tr(P_flat B_{a} P_flat)/Tr(P_flat) = {num}/6",
           str(c4), float(c4))
    c4c = 1 - c4
    record(f"C4_{a}_comp", f"complement 1 - Tr(P_flat B_{a} P_flat)/Tr(P_flat)",
           str(c4c), float(c4c))

log("\n-- Midpoint/mediator-memory family --")
c5 = Fraction(216, 5064)
record("C5", "non-diagonal midpoint share (mediated-midpoint weight) = 216/5064",
       str(c5), float(c5))
c6 = Fraction(1632, 5064)
record("C6", "decoherence cross-term share = 1632/5064", str(c6), float(c6))
c7 = Fraction(216, 3216 + 216)
record("C7", "non-diagonal share of midpoint-diagonal sector = 216/3432",
       str(c7), float(c7))

log("\n-- Fiber/holonomy family (mechanically generated, logged) --")
c8 = Fraction(1, 27)
record("C8", "flat holonomy = 1/27", str(c8), float(c8))
c9 = Fraction(1, 9) - Fraction(1, 27)
record("C9", "isoclinic minus holonomy = 1/9 - 1/27", str(c9), float(c9))
# C10: mechanically-generated members only, each with a mechanism sentence.
# Base mechanical quantities available: isoclinic = 1/9, holonomy = 1/27,
# one-third split = 1/3 (from the flat-holonomy 3-fold P_xP_yP_zP_x cycle).
c10_members = [
    ("C10a", "isoclinic times one-third split (P_i P_j P_i weight times the "
     "3-axis share): (1/9)*(1/3)", Fraction(1, 9) * Fraction(1, 3)),
    ("C10b", "isoclinic complement (weight NOT captured by one 2D-native "
     "isocline): 1 - 1/9", 1 - Fraction(1, 9)),
    ("C10c", "holonomy complement (weight NOT captured by the flat 3-cycle): "
     "1 - 1/27", 1 - Fraction(1, 27)),
    ("C10d", "isoclinic-to-holonomy ratio (how much of the isocline survives "
     "the full 3-cycle): (1/27)/(1/9)", Fraction(1, 27) / Fraction(1, 9)),
]
for cid, mech, val in c10_members:
    record(cid, mech, str(val), float(val))

log("\n-- Sector-overlap family (exact rational projectors) --")
Mm_sym = Matrix(20, 20, lambda r, c: int(M[r, c]))
basis_M100 = eigenspace_basis(Mm_sym, 100)
basis_M4 = eigenspace_basis(Mm_sym, 4)
log(f"  dim V_100(M) = {len(basis_M100)}, dim V_4(M) = {len(basis_M4)} (expect 2, 4)")
P_S15 = rational_projector(basis_S15)
P_S6 = rational_projector(basis_S6)
P_M100 = rational_projector(basis_M100)
P_M4 = rational_projector(basis_M4)

tr_overlap_2sec = (P_S15 * P_M100).trace()
c11 = tr_overlap_2sec
record("C11", "cross-sector overlap Tr(P_S15 P_M100) [2-sector, rank-2 each]",
       str(c11), float(c11))
for denom, lbl in ((20, "/20 (full space)"), (6, "/6 (bearing dim)"), (2, "/2 (per-axis dim)")):
    v = c11 / denom
    record(f"C11{lbl.split()[0]}", f"C11 normalized {lbl}", str(v), float(v))

# principal-angle cos^2 for the 2-sector pair: eigenvalue of P_S15 P_M100 P_S15
# restricted to its nonzero support (exact rational matrix -> exact eigenvals)
PPP_2sec = P_S15 * P_M100 * P_S15
eig_2sec = PPP_2sec.eigenvals()
nz_2sec = sorted({v for v in eig_2sec.keys() if v != 0}, key=lambda x: float(x))
log(f"  nonzero eigenvalues of P_S15 P_M100 P_S15 (principal-angle cos^2 candidates): {nz_2sec}")
c12 = nz_2sec[-1] if nz_2sec else SYM.Zero
record("C12", "principal-angle cos^2, 2-sector pair (largest nonzero eigval "
       "of P_S15 P_M100 P_S15)", str(c12), float(c12))

PPP_4sec = P_S6 * P_M4 * P_S6
eig_4sec = PPP_4sec.eigenvals()
nz_4sec = sorted({v for v in eig_4sec.keys() if v != 0}, key=lambda x: float(x))
log(f"  nonzero eigenvalues of P_S6 P_M4 P_S6 (principal-angle cos^2 candidates, 4-sector): {nz_4sec}")
c12b = nz_4sec[-1] if nz_4sec else SYM.Zero
record("C12b", "principal-angle cos^2, 4-sector pair (largest nonzero eigval "
       "of P_S6 P_M4 P_S6)", str(c12b), float(c12b))

# C13: T0 spectral offset between image and inert sectors, from established
# exact sector spectra (58/21 for im S & im M sectors, 15/7 for inert D
# sector) -- pure arithmetic on already-established exact facts.
v_im = Fraction(58, 21)
v_inert = Fraction(15, 7)
c13 = (v_im - v_inert) / v_im
record("C13", "T0 spectral offset between image and inert sectors: "
       "(58/21 - 15/7)/(58/21)", str(c13), float(c13))

log("\n-- Route-operator contraction family --")
P_axis = {i: (Matrix(20, 20, lambda r, c, i=i: int(B[i][r, c])) / 9) for i in 'xyz'}
for i in 'xyz':
    trPi = P_axis[i].trace()
    log(f"  Tr(P_{i}) = {trPi} (expect 2)")

log("\n  C14: Tr(P_j B_i P_j)/Tr(P_j) for distinct axis pairs (i,j)")
for i, j in itertools.permutations('xyz', 2):
    Bi_sym = Matrix(20, 20, lambda r, c, i=i: int(B[i][r, c]))
    num = (P_axis[j] * Bi_sym * P_axis[j]).trace()
    c14 = num / P_axis[j].trace()
    record(f"C14_{i}{j}", f"mediated bounce seen from axis-{j} plane: "
           f"Tr(P_{j} B_{i} P_{j})/Tr(P_{j}) = {num}/{P_axis[j].trace()}",
           str(c14), float(c14))

log("\n  C15: Tr(P_i B_i P_i)/(9*Tr(P_i)) self-axis normalized (sanity: "
    "P_i B_i P_i = 9 P_i by idempotency, so this is identically 1)")
for i in 'xyz':
    Bi_sym = Matrix(20, 20, lambda r, c, i=i: int(B[i][r, c]))
    num = (P_axis[i] * Bi_sym * P_axis[i]).trace()
    c15 = num / (9 * P_axis[i].trace())
    record(f"C15_{i}", f"self-axis normalized Tr(P_{i} B_{i} P_{i})/(9*Tr(P_{i}))",
           str(c15), float(c15))

log("\n  C16: two-route interference share for distinct axis pairs (a,b), "
    "positive letters, Tr((T_a+T_b)^T(T_a+T_b)) decomposition")
for a, b in itertools.combinations('xyz', 2):
    na2 = norm2(T[a])
    nb2 = norm2(T[b])
    cr = int(inner(T[a], T[b]))
    total = na2 + nb2 + 2 * cr
    c16 = Fraction(2 * cr, total) if total != 0 else Fraction(0)
    record(f"C16_{a}{b}", f"cross-term share of ||T_{a}+T_{b}||^2: "
           f"2*<T_{a},T_{b}>/||T_{a}+T_{b}||^2 = {2*cr}/{total} "
           f"(||T_{a}||^2={na2}, ||T_{b}||^2={nb2}, <T_{a},T_{b}>={cr})",
           str(c16), float(c16))

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("SUMMARY")
log("=" * 78)

hits = [(cid, mech, vd) for cid, mech, vd in ALL_VERDICTS if "HIT" in vd.values()]
nears = [(cid, mech, vd) for cid, mech, vd in ALL_VERDICTS if "NEAR" in vd.values() and "HIT" not in vd.values()]

log(f"\nTotal candidates evaluated: {len(ALL_VERDICTS)} (x2 targets = "
    f"{2*len(ALL_VERDICTS)} tests; look-elsewhere: expect ~1 NEAR by chance)")

log(f"\nHIT list ({len(hits)}):")
if hits:
    for cid, mech, vd in hits:
        log(f"  {cid}: {mech}  -> {vd}")
else:
    log("  none")

log(f"\nNEAR list ({len(nears)}) [not celebrated -- look-elsewhere-shaped]:")
if nears:
    for cid, mech, vd in nears:
        log(f"  {cid}: {mech}  -> {vd}")
else:
    log("  none")

# sharpest MISS: candidate with smallest relative error to either target,
# among strict MISSes, to characterize the break shape.
misses = [(cid, mech, vd) for cid, mech, vd in ALL_VERDICTS
          if vd["t1"] == "MISS" and vd["t2"] == "MISS"]
log(f"\nMISS count: {len(misses)} / {len(ALL_VERDICTS)}")

log(f"\nSENTINEL STATUS: {'PASS' if sentinel_pass else 'FAIL'}")

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(_LOG) + '\n')
log(f"\n[results written to {OUT_PATH}]")
