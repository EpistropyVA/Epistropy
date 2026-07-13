"""
bcc_temporal_cycle_deficit.py

First SEQUENTIAL-class computation in the alpha dressing-tax hunt. Prior
work (bounce_record_fraction_sieve.py, 4 layers) exhaustively sieved
STATIC invariants of the 20x20 BCC transfer algebra with 0 hits. This
script switches mechanism: the tax candidate is now sought in
ORDERED-CYCLE (temporal) invariants -- a time-shared handshake tour
modeled as an ordered sequence of measurement/bounce legs with T0
(clock/readout, on-site block) insertions at each switch. The physical
picture: does visiting axes x,y,z IN ORDER with a clock tick at each
switch differ from the axis-symmetrized (static) average? That
non-commutativity deficit is the candidate.

Reuses WITHOUT reinvention (imported as a module, verbatim construction):
  - bcc_diagonal_channel_composition.py : to_exact_int, norm2, inner,
    ref.build_T_matrices() (7 hopping blocks incl. on-site T0)
  - bounce_record_fraction_sieve.py pattern: B_i = T_i @ T_{-i} bounce
    operators (rebuilt here verbatim, one-line definition); P_i := B_i/9
    exact rational projector (implemented WITHOUT materializing Fraction
    matrices: since P_i always appears as a chain product, each P_i
    factor contributes an exact denominator of 9, so every cycle trace
    is computed as an INTEGER matrix trace divided by a power of 9 at
    the very end -- exact and fast).
  - established STATIC constants reused as comparators (not re-derived):
    C1 = <B_i,T0>/||B_i||^2 = 36/162  (record share, prior sieve)
    C3a = Tr(P_flat T0 P_flat)/Tr(P_flat) = 4/6  (flat readout bias, prior sieve)

All arithmetic is exact: Python Fraction for every reported ratio; the
underlying matrix products are exact Python-int numpy object arrays
(no floats anywhere in the pipeline; floats appear only at report time
for the decimal display and gate comparison).

------------------------------------------------------------------------
PREREGISTERED (fixed BEFORE running; do not edit after seeing results)
------------------------------------------------------------------------
TARGETS:
  t1 = 0.035999177
  t2 = t1 * 6/5 = 0.0431990124
GATE:
  HIT  : |v/t - 1| <= 1e-3
  NEAR : |v/t - 1| <= 3e-2   (look-elsewhere-shaped; NOT a discovery)
  else : MISS

LOOK-ELSEWHERE DISCLOSURE: the object family below generates on the
order of ~45-55 reported candidates x 2 targets ~= 90-110 tests.
Under a naive uniform-density null over the tested decade, expect on
the order of N/40 NEARs by chance alone at the 3e-2 window (disclosed
here, before results are seen).

SENTINELS (pipeline invalid if any fails -- checked first; exact):
  P_i P_j P_i = (1/9) P_i        for all ordered i != j in {x,y,z}
                (equiv. integer identity B_i B_j B_i = 9 B_i)
  P_x P_y P_z P_x = (1/27) P_x
                (equiv. integer identity B_x B_y B_z B_x = 27 B_x)
  B_i^2 = 9 B_i                  for i in {x,y,z}
  Tr(B_i^T T0) = 36               for i in {x,y,z}
  Tr(T0) = 0

OBJECT FAMILY (all exact rational; mechanism tag on every member):
  A1  baseline (no-clock) 3-cycles, all 6 orderings, + normalizations
      + 4-return member (doubles as sentinel-derived check)
  A2/A3 clocked 3-cycles (T0 at every switch) -- projector-normalized
      (A2) and bounce/9^3-normalized (A3) are shown to be the IDENTICAL
      construction (P_i := B_i/9), reported together
  A4  temporal antisymmetry extraction: reversal deficit, S3
      antisymmetrized sum, S3 symmetrized mean, sequential-minus-mean
      deficit
  A5  single-switch minimal asymmetry: Tr(P_a T0 P_b) - Tr(P_b T0 P_a)
      for all axis pairs
  A6  duty-cycle weighted strobe deficit: 6-direction clocked tour
      average minus two independently-established STATIC comparators

RULE: NEGATIVE / MISS reported as-is. No members beyond the listed
family + stated normalization variants. No tuning. If a value is
exactly 0, that is a structural (selection-rule) result, reported and
explained, not discarded.

Results -> bcc_temporal_cycle_deficit_results.txt (same dir)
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
OUT_PATH = BASE_DIR + "/bcc_temporal_cycle_deficit_results.txt"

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
    log(f"  {cid:>22} | {mechanism}")
    log(f"        exact = {value_exact_str}")
    log(f"        decimal = {v_float:.12f}   vs t1({float(T1):.9f})->{vd['t1']}  "
        f"vs t2({float(T2):.9f})->{vd['t2']}{tag}")
    ALL_VERDICTS.append((cid, mechanism, vd, v_float, value_exact_str))
    return vd


# ---------------------------------------------------------------------------
# Load exact constructions (reused verbatim, no reinvention)
# ---------------------------------------------------------------------------
log("=" * 78)
log("bcc_temporal_cycle_deficit : sequential/time-sharing invariant family")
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
B6 = {a: T[a] @ T[REV[a]] for a in 'xyzXYZ'}          # all six directions

Bx, By, Bz = Bpos['x'], Bpos['y'], Bpos['z']


def tr(M):
    return int(np.trace(M))


log("\n[LOAD] T (7 hopping blocks incl. on-site T0), Bpos = {B_x,B_y,B_z} "
    "(positive letters), B6 = bounce for all six +-{x,y,z} built.")

# ---------------------------------------------------------------------------
# SENTINELS
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("SENTINELS (pipeline validity gate)")
log("=" * 78)

sentinel_pass = True

log("\n  P_i P_j P_i = (1/9) P_i  <=>  B_i B_j B_i = 9 B_i  (i != j):")
for i, j in itertools.permutations('xyz', 2):
    lhs = Bpos[i] @ Bpos[j] @ Bpos[i]
    rhs = 9 * Bpos[i]
    ok = np.array_equal(lhs, rhs)
    sentinel_pass &= ok
    log(f"    i={i},j={j}: {'PASS' if ok else 'FAIL'}")

lhs4 = Bx @ By @ Bz @ Bx
rhs4 = 27 * Bx
ok = np.array_equal(lhs4, rhs4)
sentinel_pass &= ok
log(f"\n  P_x P_y P_z P_x = (1/27) P_x  <=>  B_xB_yB_zB_x = 27 B_x: "
    f"{'PASS' if ok else 'FAIL'}")

for i in 'xyz':
    Bi2 = Bpos[i] @ Bpos[i]
    ok = np.array_equal(Bi2, 9 * Bpos[i])
    sentinel_pass &= ok
    log(f"  B_{i}^2 == 9*B_{i} : {'PASS' if ok else 'FAIL'}")

for i in 'xyz':
    v = int(inner(Bpos[i], T0))
    ok = (v == 36)
    sentinel_pass &= ok
    log(f"  <B_{i},T0> = Tr(B_{i}^T T0) = {v}  (expect 36): {'PASS' if ok else 'FAIL'}")

trT0 = tr(T0)
ok = (trT0 == 0)
sentinel_pass &= ok
log(f"  Tr(T0) = {trT0}  (expect 0): {'PASS' if ok else 'FAIL'}")

log("\n" + "=" * 78)
log(f"SENTINEL VERDICT: {'ALL PASS -- pipeline valid' if sentinel_pass else 'FAIL -- pipeline INVALID, results below are diagnostic only'}")
log("=" * 78)

# structural check: does the negative-letter bounce equal the positive one?
log("\n[structural] B6[X] == B6[x]? " +
    ("YES (bounce is letter-direction-independent)" if np.array_equal(B6['X'], B6['x'])
     else "NO (bounce differs by traversal direction -- genuine temporal content)"))
for i in 'xyz':
    same = np.array_equal(B6[REV[i]], B6[i])
    log(f"    B6[{REV[i]}] == B6[{i}]: {same}")

# ---------------------------------------------------------------------------
# A1 -- baseline (no-clock) cycles
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("A1 -- baseline (no-clock) 3-cycles")
log("=" * 78)

perms3 = list(itertools.permutations('xyz'))
h3_raw = {}
for w in perms3:
    M = Bpos[w[0]] @ Bpos[w[1]] @ Bpos[w[2]]
    h3_raw[w] = tr(M)

for w in perms3:
    val = Fraction(h3_raw[w], 729)
    record(f"A1_h3_{''.join(w)}",
           f"baseline 3-cycle, no clock: Tr(P_{w[0]}P_{w[1]}P_{w[2]})",
           str(val), float(val))

rep = ('x', 'y', 'z')
base_rep = Fraction(h3_raw[rep], 729)
for denom, lbl in ((2, "Tr(Px)=2"), (6, "bearing-dim=6"), (20, "full-space=20")):
    v = base_rep / denom
    record(f"A1_h3_norm_{lbl.split('=')[0]}",
           f"A1 h3(xyz) normalized by {lbl}", str(v), float(v))

r4_raw = tr(Bx @ By @ Bz @ Bx)
r4 = Fraction(r4_raw, 9 ** 4)
record("A1_r4", "4-return baseline: Tr(P_xP_yP_zP_x)", str(r4), float(r4))
r4n = r4 / 2
record("A1_r4_norm",
       "A1 r4 normalized by Tr(P_x)=2 (sentinel-derived identity: expect exactly 1/27)",
       str(r4n), float(r4n))

# ---------------------------------------------------------------------------
# A2 / A3 -- clocked 3-cycles (T0 inserted at each switch)
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("A2/A3 -- clocked 3-cycles (T0 at every switch)")
log("A2 'projector-normalized' Tr(P_x T0 P_y T0 P_z T0) and A3 'bounce/9^3'")
log("Tr(B_x T0 B_y T0 B_z T0)/9^3 are the IDENTICAL construction, since")
log("P_i := B_i/9 by definition. Reported together as one family.")
log("=" * 78)

c3_raw = {}
for w in perms3:
    M = Bpos[w[0]] @ T0 @ Bpos[w[1]] @ T0 @ Bpos[w[2]] @ T0
    c3_raw[w] = tr(M)

for w in perms3:
    val = Fraction(c3_raw[w], 729)
    record(f"A2A3_c3_{''.join(w)}",
           f"clocked 3-cycle: Tr(P_{w[0]}T0 P_{w[1]}T0 P_{w[2]}T0) [==A3 bounce/9^3]",
           str(val), float(val))

trT0sq = tr(T0 @ T0)
log(f"\n  Tr(T0^2) = {trT0sq}  (closed-total used as a normalization denominator)")
rep_c3 = Fraction(c3_raw[rep], 729)
norm_denoms = [("Tr(T0^2)", trT0sq), ("Tr(Px)=2", 2), ("bearing-dim=6", 6), ("full-space=20", 20)]
for lbl, denom in norm_denoms:
    if denom == 0:
        log(f"  [skip norm by {lbl}: zero denominator]")
        continue
    v = rep_c3 / denom
    record(f"A2A3_c3_norm_{lbl.split('=')[0].replace('(', '').replace(')', '')}",
           f"A2/A3 c3(xyz) normalized by {lbl}", str(v), float(v))

# ---------------------------------------------------------------------------
# A4 -- temporal antisymmetry extraction
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("A4 -- temporal antisymmetry extraction (the pure sequential/S3 content)")
log("=" * 78)

C = {w: Fraction(c3_raw[w], 729) for w in perms3}

delta_rev = C[('x', 'y', 'z')] - C[('z', 'y', 'x')]
record("A4_delta_rev_xyz_zyx",
       "reversal deficit: C(x,y,z) - C(z,y,x)", str(delta_rev), float(delta_rev))


def perm_sign(w, base=('x', 'y', 'z')):
    idx = [base.index(c) for c in w]
    inv = sum(1 for a in range(3) for b in range(a + 1, 3) if idx[a] > idx[b])
    return -1 if inv % 2 else 1


asym = sum(perm_sign(w) * C[w] for w in perms3)
record("A4_antisym_sum",
       "S3-antisymmetrized sum: sum_sigma sgn(sigma) C(sigma)", str(asym), float(asym))

symmean = sum(C[w] for w in perms3) / 6
record("A4_sym_mean",
       "S3-symmetrized mean: (1/6) sum_sigma C(sigma)", str(symmean), float(symmean))

delta_seq = C[rep] - symmean
record("A4_delta_seq",
       "sequential-minus-symmetrized deficit: C(x,y,z) - mean_sigma C(sigma)",
       str(delta_seq), float(delta_seq))

# ---------------------------------------------------------------------------
# A5 -- single-switch minimal asymmetry
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("A5 -- single-switch minimal asymmetry")
log("=" * 78)

pairs2 = list(itertools.permutations('xyz', 2))
raw5 = {}
for a, b in pairs2:
    M = Bpos[a] @ T0 @ Bpos[b]
    raw5[(a, b)] = tr(M)
val5 = {k: Fraction(v, 81) for k, v in raw5.items()}

for a, b in pairs2:
    record(f"A5_{a}{b}", f"single-switch: Tr(P_{a}T0P_{b})", str(val5[(a, b)]), float(val5[(a, b)]))

for a, b in itertools.combinations('xyz', 2):
    d = val5[(a, b)] - val5[(b, a)]
    record(f"A5_delta_{a}{b}",
           f"single-switch asymmetry: Tr(P_{a}T0P_{b}) - Tr(P_{b}T0P_{a})",
           str(d), float(d))

# ---------------------------------------------------------------------------
# A6 -- duty-cycle weighted strobe deficit
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("A6 -- duty-cycle weighted strobe deficit (time-share 1/6 explicit)")
log("=" * 78)

leg_raw = {a: tr(B6[a] @ T0) for a in 'xyzXYZ'}
leg_val = {a: Fraction(v, 9) for a, v in leg_raw.items()}
for a in 'xyzXYZ':
    record(f"A6_leg_{a}", f"clocked single-leg: Tr(B_{a}T0)/9", str(leg_val[a]), float(leg_val[a]))

tour_avg = sum(leg_val.values()) / 6
record("A6_tour_avg",
       "duty-cycle tour average: (1/6) sum_{a in +-x,+-y,+-z} Tr(B_a T0)/9",
       str(tour_avg), float(tour_avg))

static1 = Fraction(36, 162)  # reused established static invariant (prior sieve C1, record share)
strobe_deficit1 = tour_avg - static1
record("A6_strobe_deficit_v1",
       "strobe deficit vs static record-share comparator (reused prior-sieve C1=36/162): "
       "tour_avg - 36/162", str(strobe_deficit1), float(strobe_deficit1))

static2 = Fraction(4, 6)  # reused established static invariant (prior sieve C3a, flat readout bias)
strobe_deficit2 = tour_avg - static2
record("A6_strobe_deficit_v2",
       "strobe deficit vs static flat-readout-bias comparator (reused prior-sieve C3a=4/6): "
       "tour_avg - 4/6", str(strobe_deficit2), float(strobe_deficit2))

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
