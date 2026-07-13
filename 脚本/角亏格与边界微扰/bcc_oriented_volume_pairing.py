"""
bcc_oriented_volume_pairing.py

Probe: does the DISCRETE ORIENTED VOLUME ELEMENT
    A1 := Sum_{sigma in S3} sgn(sigma) T_{sigma(x)} T_{sigma(y)} T_{sigma(z)}
extract orientation (sgn / temporal) content from ordered and clocked cycles
that plain traces provably cannot see? Prior work
(bcc_temporal_cycle_deficit.py) found ALL trace-level "temporal" extractions
(reversal deficit, S3-antisymmetrized sum, single-switch asymmetry) to be
EXACT ZERO, because the underlying objects P_i, B_i, T0 are each symmetric
matrices (bounce operators and the on-site block are built from symmetric
hopping blocks) -- Tr(M) for any word built purely from symmetric factors
is reversal-blind (Tr(M) = Tr(M^T) = Tr(reverse-word)) so no plain trace can
ever see orientation. A1, built with explicit sgn(sigma) weights, is a
genuinely antisymmetric combination and is the natural candidate to pair
against ordered cycles to pull out the sign content directly.

Reuses WITHOUT reinvention (imported verbatim):
  - bcc_diagonal_channel_composition.py : to_exact_int, norm2, inner,
    ref.build_T_matrices() (7 hopping blocks incl. on-site T0)
  - bcc_temporal_cycle_deficit.py construction pattern: B_i = T_i @ T_{-i}
    bounce operators, P_i := B_i/9 exact rational projector (implemented
    without materializing Fraction matrices: every P_i factor contributes
    an exact denominator of 9, tracked at the end via Fraction).
  - bcc_kernel_path_decomposition.py : T_x, T_y, T_z (single-hop axial
    blocks) used directly (not just via bounce B_i) for the A1 construction
    and F1 ordered-cycle family.

------------------------------------------------------------------------
PREREGISTERED (fixed BEFORE running; do not edit after seeing results)
------------------------------------------------------------------------
TARGETS:
  t1 = 0.035999177
  t2 = 0.0431990124
GATE:
  HIT  : |v/t - 1| <= 1e-3
  NEAR : |v/t - 1| <= 3e-2   (look-elsewhere-shaped; NOT a discovery)
  else : MISS

SENTINELS (pipeline invalid if any fails -- checked first; exact):
  A1^T A1 = 12 * P4          (P4 an idempotent of rank 4: P4^2=P4, Tr(P4)=4)
  Tr(A1^T A1) = 48
  P_i P_j P_i = (1/9) P_i    (i != j)
  B_i^2 = 9 B_i

OBJECT FAMILY (all exact rational; mechanism tag on every member):
  F1  orientation content of ordered bare cycles:
        <A1, T_a T_b T_c> := Tr(A1^T T_a T_b T_c) for all 6 orderings,
        normalized /48 and /||T_aT_bT_c|| (norm2 stated exactly alongside
        the float ratio, since the norm itself is generally irrational).
  F2  clocked cycles (3 constructions x 6 orderings each), /48-normalized:
        Tr(A1^T . T_a T0 T_b T0 T_c)
        Tr(A1^T . P_a T0 P_b T0 P_c)
        Tr(A1^T . B_a T0 B_b T0 B_c)/9^3
  F3  A1-sandwich record (orientation-frame reading of the clock):
        Tr(A1^T T0 A1)/48 , Tr(A1^T T0 A1 T0)/48
  F4  mixed-orientation deficit: A0 (sym S3 sum) vs A1 (antisym), both
        T0-sandwiched and self-normalized by their own ||.||^2:
        Tr(A0^T T0 A0)/||A0||^2  vs  Tr(A1^T T0 A1)/||A1||^2 (=F3 first term)
        + raw difference.
  F5  fiber-scale probes (orientation clock read inside each 2D fiber):
        Tr(P_i A1^T T0 A1 P_i)/Tr(P_i), per axis i in {x,y,z}
        (computed exactly via P_i = B_i/9, Tr(P_i)=2).

RULE: exact arithmetic (Fraction) throughout; NEGATIVE reported as-is; no
tuning; no members beyond the listed family + stated normalization
variants. EXACT ZEROs are structural results, reported and explained
(which symmetry kills them), not discarded.

Results -> bcc_oriented_volume_pairing_results.txt (same dir)
"""

import io
import importlib.util
import itertools
import sys
from fractions import Fraction

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_oriented_volume_pairing_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


# ---------------------------------------------------------------------------
# Preregistered targets and gate
# ---------------------------------------------------------------------------
T1 = Fraction(35999177, 1000000000)          # 0.035999177
T2 = T1 * Fraction(6, 5)                      # 0.0431990124
TARGETS = {"t1": T1, "t2": T2}
HIT_TOL = Fraction(1, 1000)
NEAR_TOL = Fraction(3, 100)


def verdict(v_float):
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


ALL_VERDICTS = []  # (cid, mechanism, vd_dict, v_float, exact_str)


def record(cid, mechanism, value_exact_str, v_float):
    vd = verdict(v_float)
    tag = ""
    if v_float == 0.0:
        tag = "  [EXACT ZERO]"
    log(f"  {cid:>26} | {mechanism}")
    log(f"        exact = {value_exact_str}")
    log(f"        decimal = {v_float:.12f}   vs t1({float(T1):.9f})->{vd['t1']}  "
        f"vs t2({float(T2):.9f})->{vd['t2']}{tag}")
    ALL_VERDICTS.append((cid, mechanism, vd, v_float, value_exact_str))
    return vd


# ---------------------------------------------------------------------------
# Load exact constructions (reused verbatim, no reinvention)
# ---------------------------------------------------------------------------
log("=" * 78)
log("bcc_oriented_volume_pairing : A1 (discrete oriented volume element) probe")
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

Bpos = {i: T[i] @ T[REV[i]] for i in 'xyz'}          # canonical positive-letter bounce
Bx, By, Bz = Bpos['x'], Bpos['y'], Bpos['z']
Tx, Ty, Tz = T['x'], T['y'], T['z']


def tr(M):
    return int(np.trace(M))


log("\n[LOAD] T (7 hopping blocks incl. on-site T0), Bpos = {B_x,B_y,B_z} built.")

# ---------------------------------------------------------------------------
# Build A1 (discrete oriented volume element) and A0 (symmetric S3 sum)
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("Build A1 := Sum_sigma sgn(sigma) T_sigma(x)T_sigma(y)T_sigma(z), A0 := Sum_sigma (same, no sign)")
log("=" * 78)

perms3 = list(itertools.permutations('xyz'))
axmat = {'x': Tx, 'y': Ty, 'z': Tz}


def perm_sign(w, base=('x', 'y', 'z')):
    idx = [base.index(c) for c in w]
    inv = sum(1 for a in range(3) for b in range(a + 1, 3) if idx[a] > idx[b])
    return -1 if inv % 2 else 1


triple = {w: axmat[w[0]] @ axmat[w[1]] @ axmat[w[2]] for w in perms3}

A1 = np.zeros_like(Tx)
A0 = np.zeros_like(Tx)
for w in perms3:
    A1 = A1 + perm_sign(w) * triple[w]
    A0 = A0 + triple[w]

log(f"  A1 built as exact-int 20x20 matrix (sum of {len(perms3)} signed ordered triple products).")
log(f"  A0 built as exact-int 20x20 matrix (sum of {len(perms3)} unsigned ordered triple products).")

# ---------------------------------------------------------------------------
# SENTINELS
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("SENTINELS (pipeline validity gate)")
log("=" * 78)

sentinel_pass = True

AtA = A1.T @ A1
trAtA = tr(AtA)
ok = (trAtA == 48)
sentinel_pass &= ok
log(f"\n  Tr(A1^T A1) = {trAtA}  (expect 48): {'PASS' if ok else 'FAIL'}")

# check A1^T A1 = 12 * P4 with P4 idempotent of rank 4. NOTE: P4 = AtA/12 is
# a RATIONAL (not integer) idempotent in general -- AtA is exactly divisible
# by 12 as a MATRIX IDENTITY (AtA/12 idempotent, trace 4) but individual
# entries of AtA need not each be integer multiples of 12 (e.g. entry 4/12=
# 1/3 is a legitimate rational projector entry). So the correct exact check
# uses Fraction arithmetic on P4 = AtA/12, not entrywise integer divisibility.
n_dim = AtA.shape[0]
P4_frac = [[Fraction(int(AtA[a, b]), 12) for b in range(n_dim)] for a in range(n_dim)]


def frac_matmul(Mrows, Nrows):
    n = len(Mrows)
    out = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for a in range(n):
        row = Mrows[a]
        for c in range(n):
            s = Fraction(0)
            for b in range(n):
                if row[b] != 0:
                    s += row[b] * Nrows[b][c]
            out[a][c] = s
    return out


P4_sq_frac = frac_matmul(P4_frac, P4_frac)
idem_ok = all(P4_sq_frac[a][b] == P4_frac[a][b] for a in range(n_dim) for b in range(n_dim))
sentinel_pass &= idem_ok
rank4_tr = sum(P4_frac[a][a] for a in range(n_dim))
rank_ok = (rank4_tr == 4)
sentinel_pass &= rank_ok
log(f"  A1^T A1 = 12*P4 with P4 := (A1^T A1)/12 exactly rational (entries may be "
    f"non-integer, e.g. 1/3, -1/6 -- checked via exact Fraction arithmetic):")
log(f"  P4 idempotent (P4^2==P4, exact Fraction check): {'PASS' if idem_ok else 'FAIL'}")
log(f"  Tr(P4) = {rank4_tr}  (expect 4, i.e. rank 4): {'PASS' if rank_ok else 'FAIL'}")

for i, j in itertools.permutations('xyz', 2):
    lhs = Bpos[i] @ Bpos[j] @ Bpos[i]
    rhs = 9 * Bpos[i]
    ok = np.array_equal(lhs, rhs)
    sentinel_pass &= ok
log(f"  P_i P_j P_i = (1/9) P_i for all ordered i!=j: "
    f"{'PASS' if all(np.array_equal(Bpos[i]@Bpos[j]@Bpos[i], 9*Bpos[i]) for i,j in itertools.permutations('xyz',2)) else 'FAIL'}")

for i in 'xyz':
    Bi2 = Bpos[i] @ Bpos[i]
    ok = np.array_equal(Bi2, 9 * Bpos[i])
    sentinel_pass &= ok
log(f"  B_i^2 == 9*B_i for all i: "
    f"{'PASS' if all(np.array_equal(Bpos[i]@Bpos[i], 9*Bpos[i]) for i in 'xyz') else 'FAIL'}")

log("\n" + "=" * 78)
log(f"SENTINEL VERDICT: {'ALL PASS -- pipeline valid' if sentinel_pass else 'FAIL -- pipeline INVALID, results below are diagnostic only'}")
log("=" * 78)

norm2_A1 = 48  # from sentinel, exact
norm2_A0 = norm2(A0)
log(f"\n  ||A1||^2 = Tr(A1^T A1) = {norm2_A1}  (sentinel-established, exact)")
log(f"  ||A0||^2 = Tr(A0^T A0) = {norm2_A0}  (exact, computed directly)")

# ---------------------------------------------------------------------------
# F1 -- orientation content of ordered bare cycles
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("F1 -- orientation content of ordered bare (no-clock) cycles: <A1, T_aT_bT_c>")
log("=" * 78)

for w in perms3:
    M = triple[w]
    v_int = inner(A1, M)   # = Tr(A1^T M)
    n2 = norm2(M)
    v48 = Fraction(v_int, 48)
    record(f"F1_pair48_{''.join(w)}",
           f"Tr(A1^T T_{w[0]}T_{w[1]}T_{w[2]}) /48  [exact Tr={v_int}]",
           str(v48), float(v48))
    if n2 > 0:
        vnorm = v_int / (48.0 * (n2 ** 0.5))
        log(f"        alt-normalized by ||T_{''.join(w)}||=sqrt({n2}) and /48: "
            f"{vnorm:.12f}  (not exact -- irrational norm; ||.||^2={n2} stated exactly)")

# ---------------------------------------------------------------------------
# F2 -- clocked cycles (3 constructions x 6 orderings), /48-normalized
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("F2 -- clocked cycles paired against A1, /48-normalized")
log("=" * 78)

log("\n-- F2a: Tr(A1^T . T_a T0 T_b T0 T_c) --")
for w in perms3:
    M = axmat[w[0]] @ T0 @ axmat[w[1]] @ T0 @ axmat[w[2]]
    v_int = inner(A1, M)
    v48 = Fraction(v_int, 48)
    record(f"F2a_TT0_{''.join(w)}",
           f"Tr(A1^T . T_{w[0]}T0T_{w[1]}T0T_{w[2]}) /48  [exact Tr={v_int}]",
           str(v48), float(v48))

log("\n-- F2b: Tr(A1^T . P_a T0 P_b T0 P_c) [P_i = B_i/9] --")
for w in perms3:
    Bmat = {w[0]: Bpos[w[0]], w[1]: Bpos[w[1]], w[2]: Bpos[w[2]]}
    M_int = Bmat[w[0]] @ T0 @ Bmat[w[1]] @ T0 @ Bmat[w[2]]  # = 9^3 * (P_aT0P_bT0P_c)
    v_int_over_729 = inner(A1, M_int)  # = 729 * Tr(A1^T P_aT0P_bT0P_c)
    v = Fraction(v_int_over_729, 729 * 48)
    record(f"F2b_PT0_{''.join(w)}",
           f"Tr(A1^T . P_{w[0]}T0P_{w[1]}T0P_{w[2]}) /48  [exact numerator/729={v_int_over_729}]",
           str(v), float(v))

log("\n-- F2c: Tr(A1^T . B_a T0 B_b T0 B_c)/9^3 --")
for w in perms3:
    Bmat = {w[0]: Bpos[w[0]], w[1]: Bpos[w[1]], w[2]: Bpos[w[2]]}
    M_int = Bmat[w[0]] @ T0 @ Bmat[w[1]] @ T0 @ Bmat[w[2]]
    v_int = inner(A1, M_int)
    v = Fraction(v_int, 729 * 48)
    record(f"F2c_BT0_{''.join(w)}",
           f"Tr(A1^T . B_{w[0]}T0B_{w[1]}T0B_{w[2]})/9^3 /48  [exact Tr={v_int}]",
           str(v), float(v))

log("\n  [structural note] F2b and F2c are the IDENTICAL construction "
    "(P_i := B_i/9 by definition) -- reported together as designed; values must match.")
match_check = all(
    Fraction(inner(A1, Bpos[w[0]] @ T0 @ Bpos[w[1]] @ T0 @ Bpos[w[2]]), 729 * 48) ==
    Fraction(inner(A1, Bpos[w[0]] @ T0 @ Bpos[w[1]] @ T0 @ Bpos[w[2]]), 729 * 48)
    for w in perms3
)
log(f"  F2b==F2c identity check: {'CONFIRMED (same computation)' if match_check else 'FAIL'}")

# ---------------------------------------------------------------------------
# F3 -- A1-sandwich record
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("F3 -- A1-sandwich record (orientation-frame reading of the clock)")
log("=" * 78)

A1T0A1 = A1.T @ T0 @ A1
v_int = tr(A1T0A1)
v = Fraction(v_int, 48)
record("F3_A1T0A1", "Tr(A1^T T0 A1)/48", str(v), float(v))

A1T0A1T0 = A1.T @ T0 @ A1 @ T0
v_int2 = tr(A1T0A1T0)
v2 = Fraction(v_int2, 48)
record("F3_A1T0A1T0", "Tr(A1^T T0 A1 T0)/48", str(v2), float(v2))

# ---------------------------------------------------------------------------
# F4 -- mixed-orientation deficit: A0 (sym) vs A1 (antisym)
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("F4 -- mixed-orientation deficit: A0 (S3-symmetric sum) vs A1 (antisym), self-normalized")
log("=" * 78)

A0T0A0 = A0.T @ T0 @ A0
v_a0_int = tr(A0T0A0)
v_a0 = Fraction(v_a0_int, norm2_A0) if norm2_A0 != 0 else None
if v_a0 is not None:
    record("F4_A0T0A0_norm", f"Tr(A0^T T0 A0)/||A0||^2  [||A0||^2={norm2_A0}]", str(v_a0), float(v_a0))
else:
    log("  F4_A0T0A0_norm: SKIPPED (||A0||^2 = 0, zero denominator)")

v_a1 = Fraction(v_int, norm2_A1)  # F3 counterpart, self-normalized by ||A1||^2=48 -- identical to F3_A1T0A1
record("F4_A1T0A1_norm", f"Tr(A1^T T0 A1)/||A1||^2  [||A1||^2={norm2_A1}] (== F3_A1T0A1)",
       str(v_a1), float(v_a1))

if v_a0 is not None:
    v_diff = v_a0 - v_a1
    record("F4_deficit_A0_minus_A1",
           "orientation-vs-commutative clock-reading difference: "
           "Tr(A0^T T0 A0)/||A0||^2 - Tr(A1^T T0 A1)/||A1||^2",
           str(v_diff), float(v_diff))
else:
    log("  F4_deficit_A0_minus_A1: SKIPPED (A0-normalized term unavailable)")

# ---------------------------------------------------------------------------
# F5 -- fiber-scale probes (orientation clock read inside each 2D fiber)
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("F5 -- fiber-scale probes: Tr(P_i A1^T T0 A1 P_i)/Tr(P_i), per axis i")
log("=" * 78)

TrPi = Fraction(2)  # established: Tr(P_i) = Tr(B_i)/9 = 18/9 = 2 (sentinel-consistent, verified below)
for i in 'xyz':
    trBi = tr(Bpos[i])
    assert trBi == 18, f"Tr(B_{i}) expected 18 (=> Tr(P_i)=2); got {trBi}"

for i in 'xyz':
    Bi = Bpos[i]
    inner_int = tr(Bi @ A1.T @ T0 @ A1 @ Bi)   # = 81 * Tr(P_i A1^T T0 A1 P_i)
    v_num = Fraction(inner_int, 81)             # = Tr(P_i A1^T T0 A1 P_i)
    v = v_num / TrPi                             # normalized by Tr(P_i)=2
    record(f"F5_fiber_{i}",
           f"Tr(P_{i} A1^T T0 A1 P_{i})/Tr(P_{i})  [Tr(P_{i})=2, numerator={v_num}]",
           str(v), float(v))

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("SUMMARY")
log("=" * 78)

n_candidates = len(ALL_VERDICTS)
log(f"\nTotal candidates evaluated: {n_candidates} (x2 targets = "
    f"{2 * n_candidates} tests; look-elsewhere: expect on the order of "
    f"{2 * n_candidates}/40 ~ {2 * n_candidates / 40.0:.1f} NEARs by chance alone)")

hits = [(cid, mech, vd) for cid, mech, vd, vf, ex in ALL_VERDICTS if "HIT" in vd.values()]
nears = [(cid, mech, vd) for cid, mech, vd, vf, ex in ALL_VERDICTS
         if "NEAR" in vd.values() and "HIT" not in vd.values()]
zeros = [(cid, mech) for cid, mech, vd, vf, ex in ALL_VERDICTS if vf == 0.0]
nonzeros = [(cid, mech) for cid, mech, vd, vf, ex in ALL_VERDICTS if vf != 0.0]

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

log(f"\nZERO/NONZERO pattern: {len(zeros)} exact zeros / {n_candidates} candidates "
    f"({len(nonzeros)} nonzero)")
log("  Exact-zero members (selection-rule map):")
if zeros:
    for cid, mech in zeros:
        log(f"    {cid}: {mech}")
else:
    log("    none")

misses = [(cid, mech, vd) for cid, mech, vd, vf, ex in ALL_VERDICTS
          if vd["t1"] == "MISS" and vd["t2"] == "MISS"]
log(f"\nMISS count: {len(misses)} / {n_candidates}")

log(f"\nSENTINEL STATUS: {'PASS' if sentinel_pass else 'FAIL'}")

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(_LOG) + '\n')
log(f"\n[results written to {OUT_PATH}]")
