#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bcc_endpoint_grading_census.py -- exhaustive "endpoint grading law" census
on the 7-letter word algebra (x,X,y,Y,z,Z,0), lengths L=1..5.

CONSTRUCTION: T['x'],T['X'],T['y'],T['Y'],T['z'],T['Z'],T['0'] as exact-int
  numpy object arrays, imported via the same chain as
  bcc_fiber_chirality_probe.py (importlib -> bcc_diagonal_channel_composition.py,
  prevmod.to_exact_int, prevmod.inner, prevmod.ref.build_T_matrices()).

For a word w (letter sequence), M(w) = T[w0] @ T[w1] @ ... (left-to-right
product, same convention as triple[w] in the source file).
n_dir(w) := count of letters in w that are NOT '0'.

SENTINELS (must all PASS before census; STOP+report FAIL otherwise):
  S1: trace(T['0']) == 0
  S2: trace(T[i].T @ T['0']) == 0 for i in 'xyzXYZ'
  S3: trace((T['x']@T['X']).T @ T['0']) == 36   (B_x := T['x']@T['X'])
  S4: B_x is exactly symmetric

CENSUS over all words of length L=1..5 (7+49+343+2401+16807 = 19607 words),
built incrementally (length-L matrices from length-(L-1) matrices).
Per word, three boolean properties:
  P_sym : M(w) == M(w).T elementwise (exact)
  P_tr  : trace(M(w)) != 0
  P_t0  : trace(M(w).T @ T['0']) != 0
Tabulated by (L, n_dir parity, property).

PREREGISTERED GATES:
  E1: every word with P_tr  TRUE has n_dir even.
  E2: every word with P_sym TRUE has n_dir even.
  E3: every word with P_t0  TRUE has n_dir even.
  E4: at every L where combinatorially possible, exist words with n_dir even
      AND P_sym TRUE beyond the trivial all-'0' word; list up to 10 examples/L.
  E5: for every word w of length<=4 and each insertion position, inserting '0'
      into w never changes truth value of (n_dir parity); report counts of how
      often inserting '0' changes P_tr / P_t0 / P_sym (pure census, no prediction).

NEGATIVE results recorded as-is; no retuning, no explaining away.

Results -> bcc_endpoint_grading_census_results.txt (same dir)
"""

import io
import importlib.util
import itertools
import sys

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_endpoint_grading_census_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


log("=" * 78)
log("bcc_endpoint_grading_census : exhaustive endpoint grading law census")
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
# ensure python-int object dtype (avoid int64 overflow at L=5)
for k in T:
    T[k] = T[k].astype(object)

LETTERS = 'xXyYzZ0'
DIRECTIONAL = set('xXyYzZ')

T0 = T['0']

log("\n[LOAD] T blocks loaded as exact python-int object arrays.")
log(f"[LOAD] letters = {list(LETTERS)}, T0 shape = {T0.shape}")

# ---------------------------------------------------------------------------
# SENTINELS
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("SENTINELS")
log("=" * 78)

sentinel_pass = True


def tr(M):
    return int(sum(M[i, i] for i in range(M.shape[0])))


# S1
s1_val = tr(T0)
s1_ok = (s1_val == 0)
log(f"S1: trace(T['0']) = {s1_val}  -> {'PASS' if s1_ok else 'FAIL'}")
sentinel_pass &= s1_ok

# S2
log("S2: trace(T[i].T @ T['0']) for i in xyzXYZ:")
s2_ok_all = True
for i in 'xyzXYZ':
    val = tr(T[i].T @ T0)
    ok = (val == 0)
    s2_ok_all &= ok
    log(f"    i={i}: {val}  -> {'PASS' if ok else 'FAIL'}")
log(f"S2 overall -> {'PASS' if s2_ok_all else 'FAIL'}")
sentinel_pass &= s2_ok_all

# S3
Bx = T['x'] @ T['X']
s3_val = tr(Bx.T @ T0)
s3_ok = (s3_val == 36)
log(f"S3: trace(B_x.T @ T0) = {s3_val}  -> {'PASS' if s3_ok else 'FAIL'}")
sentinel_pass &= s3_ok

# S4
s4_ok = bool(np.array_equal(Bx, Bx.T))
log(f"S4: B_x exactly symmetric -> {'PASS' if s4_ok else 'FAIL'}")
sentinel_pass &= s4_ok

log(f"\nSENTINEL BLOCK: {'ALL PASS' if sentinel_pass else 'FAIL -- STOPPING'}")

if not sentinel_pass:
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(_LOG) + "\n")
    log("\nVERDICT: SENTINEL FAIL -- census not run.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# CENSUS -- build incrementally length L from L-1
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("CENSUS  (L=1..5, incremental construction)")
log("=" * 78)

MAXLEN = 5

# level[L] : dict word(str) -> matrix (object dtype)
level = {0: {'': None}}  # placeholder, not used directly
counts = {}  # (L, parity) -> dict(prop -> count)
examples = {}  # for E4: L -> list of example words

prev_level = {'': np.eye(T0.shape[0], dtype=object)}  # length 0 identity (helper only)

all_levels = {}
cur = prev_level
for L in range(1, MAXLEN + 1):
    nxt = {}
    for w, M in cur.items():
        for c in LETTERS:
            nw = w + c
            nxt[nw] = M @ T[c]
    all_levels[L] = nxt
    cur = nxt
    log(f"[BUILD] length {L}: {len(nxt)} words constructed.")

# ---------------------------------------------------------------------------
# Tabulate properties
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("PROPERTY TABLE  counts by (L, n_dir parity)")
log("=" * 78)

# storage for gate checking
counterexamples = {'E1': [], 'E2': [], 'E3': []}
E4_examples = {L: [] for L in range(1, MAXLEN + 1)}
E5_parity_violations = []
E5_change_counts = {'P_tr': 0, 'P_t0': 0, 'P_sym': 0}
E5_total_insertions = 0

table = {}  # (L, parity) -> {'P_sym':0,'P_tr':0,'P_t0':0,'total':0}

# AMENDED storage: zero-matrix analysis
nz_table = {}          # (L, parity) -> same columns, NONZERO words only
odd_sym_zero = {L: 0 for L in range(1, MAXLEN + 1)}
odd_sym_nonzero = {L: 0 for L in range(1, MAXLEN + 1)}
odd_sym_nonzero_examples = []   # up to 20 letter strings (with data for first 3)
E2prime_counterexamples = []    # NONZERO symmetric words with odd n_dir


def is_zero_matrix(M):
    return all(v == 0 for v in M.flat)


for L in range(1, MAXLEN + 1):
    words = all_levels[L]
    for w, M in words.items():
        n_dir = sum(1 for c in w if c in DIRECTIONAL)
        parity = n_dir % 2
        key = (L, parity)
        if key not in table:
            table[key] = {'P_sym': 0, 'P_tr': 0, 'P_t0': 0, 'total': 0}
        table[key]['total'] += 1

        P_sym = bool(np.array_equal(M, M.T))
        trM = tr(M)
        P_tr = (trM != 0)
        t0val = tr(M.T @ T0)
        P_t0 = (t0val != 0)

        # AMENDED: zero-matrix bookkeeping
        M_zero = is_zero_matrix(M)
        if not M_zero:
            if key not in nz_table:
                nz_table[key] = {'P_sym': 0, 'P_tr': 0, 'P_t0': 0, 'total': 0}
            nz_table[key]['total'] += 1
            if P_sym:
                nz_table[key]['P_sym'] += 1
            if P_tr:
                nz_table[key]['P_tr'] += 1
            if P_t0:
                nz_table[key]['P_t0'] += 1
        if P_sym and parity == 1:
            if M_zero:
                odd_sym_zero[L] += 1
            else:
                odd_sym_nonzero[L] += 1
                if len(odd_sym_nonzero_examples) < 20:
                    odd_sym_nonzero_examples.append((w, trM, t0val))
                if len(E2prime_counterexamples) < 20:
                    E2prime_counterexamples.append(w)

        if P_sym:
            table[key]['P_sym'] += 1
        if P_tr:
            table[key]['P_tr'] += 1
        if P_t0:
            table[key]['P_t0'] += 1

        # gate checks
        if P_tr and parity != 0:
            if len(counterexamples['E1']) < 20:
                counterexamples['E1'].append((w, trM))
        if P_sym and parity != 0:
            if len(counterexamples['E2']) < 20:
                counterexamples['E2'].append((w, None))
        if P_t0 and parity != 0:
            if len(counterexamples['E3']) < 20:
                counterexamples['E3'].append((w, t0val))

        # E4: n_dir even, P_sym True, word != all-'0'
        if parity == 0 and P_sym and any(ch != '0' for ch in w):
            if len(E4_examples[L]) < 10:
                E4_examples[L].append(w)

log(f"{'L':>2} {'parity':>7} {'total':>8} {'P_sym':>8} {'P_tr':>8} {'P_t0':>8}")
for L in range(1, MAXLEN + 1):
    for parity in (0, 1):
        key = (L, parity)
        if key in table:
            d = table[key]
            log(f"{L:>2} {parity:>7} {d['total']:>8} {d['P_sym']:>8} {d['P_tr']:>8} {d['P_t0']:>8}")

# ---------------------------------------------------------------------------
# E5: '0' insertion neutrality, words length <= 4
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("E5 : '0'-insertion census (words length <= 4, all insertion positions)")
log("=" * 78)

for L in range(1, 5):  # base word length 1..4 (insert -> length L+1 <=5)
    words = all_levels[L]
    for w, M in words.items():
        base_n_dir_parity = (sum(1 for c in w if c in DIRECTIONAL)) % 2
        base_trM = tr(M)
        base_t0 = tr(M.T @ T0)
        base_sym = bool(np.array_equal(M, M.T))
        for pos in range(L + 1):
            nw = w[:pos] + '0' + w[pos:]
            nM = all_levels[L + 1][nw]
            E5_total_insertions += 1
            n_dir_parity_new = (sum(1 for c in nw if c in DIRECTIONAL)) % 2
            if n_dir_parity_new != base_n_dir_parity:
                if len(E5_parity_violations) < 20:
                    E5_parity_violations.append((w, nw))
            new_trM = tr(nM)
            new_t0 = tr(nM.T @ T0)
            new_sym = bool(np.array_equal(nM, nM.T))
            if (new_trM != 0) != (base_trM != 0):
                E5_change_counts['P_tr'] += 1
            if (new_t0 != 0) != (base_t0 != 0):
                E5_change_counts['P_t0'] += 1
            if new_sym != base_sym:
                E5_change_counts['P_sym'] += 1

log(f"Total insertions examined: {E5_total_insertions}")
log(f"Parity violations (n_dir parity changed by '0' insertion): {len(E5_parity_violations)}")
log(f"P_tr truth-value changed by insertion:  {E5_change_counts['P_tr']}")
log(f"P_t0 truth-value changed by insertion:  {E5_change_counts['P_t0']}")
log(f"P_sym truth-value changed by insertion: {E5_change_counts['P_sym']}")

# ---------------------------------------------------------------------------
# GATE VERDICTS
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("GATE VERDICTS")
log("=" * 78)

E1_pass = (len(counterexamples['E1']) == 0)
log(f"\nE1 (P_tr TRUE => n_dir even): {'PASS' if E1_pass else 'FAIL'}")
if not E1_pass:
    log(f"  counterexamples (up to 20): {counterexamples['E1']}")

E2_pass = (len(counterexamples['E2']) == 0)
log(f"\nE2 (P_sym TRUE => n_dir even): {'PASS' if E2_pass else 'FAIL'}")
if not E2_pass:
    log(f"  counterexamples (up to 20): {[c[0] for c in counterexamples['E2']]}")

E3_pass = (len(counterexamples['E3']) == 0)
log(f"\nE3 (P_t0 TRUE => n_dir even): {'PASS' if E3_pass else 'FAIL'}")
if not E3_pass:
    log(f"  counterexamples (up to 20): {counterexamples['E3']}")

log(f"\nE4 (existence of nontrivial n_dir-even P_sym-TRUE words per L):")
E4_pass = True
for L in range(1, MAXLEN + 1):
    exs = E4_examples[L]
    has_any = len(exs) > 0
    # a NONTRIVIAL word (at least one non-'0' letter) with n_dir even requires
    # n_dir >= 2 (n_dir=0 forces the all-'0' word, which is excluded by definition),
    # hence requires L >= 2. At L=1 no nontrivial example is combinatorially possible.
    combinatorially_possible = (L >= 2)
    log(f"  L={L}: found {len(exs)} example(s): {exs}"
        f"{'  (L=1: nontrivial n_dir-even impossible by construction)' if L == 1 else ''}")
    if combinatorially_possible and not has_any:
        E4_pass = False
        log(f"    -> L={L}: NO nontrivial example found -- E4 FAIL at this L")

log(f"E4 overall -> {'PASS' if E4_pass else 'FAIL'}")

log(f"\nE5 (pure census, no prediction) -- reported above.")
E5_parity_pass = (len(E5_parity_violations) == 0)
log(f"E5 parity-invariance sub-check: {'PASS' if E5_parity_pass else 'FAIL (see violations above)'}")
if not E5_parity_pass:
    log(f"  violations (up to 20): {E5_parity_violations}")

# ---------------------------------------------------------------------------
# AMENDED SECTION: zero-matrix analysis of E2 counterexamples
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("AMENDED : E2 zero-matrix analysis + nonzero-restricted census")
log("=" * 78)

log("\nOdd-n_dir symmetric words: ZERO vs NONZERO per L")
log(f"{'L':>2} {'ZERO':>8} {'NONZERO':>8}")
for L in range(1, MAXLEN + 1):
    log(f"{L:>2} {odd_sym_zero[L]:>8} {odd_sym_nonzero[L]:>8}")

if odd_sym_nonzero_examples:
    log(f"\nNONZERO odd-n_dir symmetric words (up to 20): "
        f"{[e[0] for e in odd_sym_nonzero_examples]}")
    log("Detail for first 3:")
    for w, trM, t0val in odd_sym_nonzero_examples[:3]:
        M = all_levels[len(w)][w]
        sym_confirm = bool(np.array_equal(M, M.T))
        log(f"  word={w}: trace={trM}, trace(M^T T0)={t0val}, "
            f"exactly symmetric={sym_confirm}")
else:
    log("\nNo NONZERO odd-n_dir symmetric words found.")

E2prime_pass = (len(E2prime_counterexamples) == 0)
log(f"\nE2' (every NONZERO exactly-symmetric word has n_dir even): "
    f"{'PASS' if E2prime_pass else 'FAIL'}")
if not E2prime_pass:
    log(f"  counterexamples (up to 20): {E2prime_counterexamples}")

log("\nNONZERO-restricted count table (living algebra, zero ideal excluded):")
log(f"{'L':>2} {'parity':>7} {'total':>8} {'P_sym':>8} {'P_tr':>8} {'P_t0':>8}")
for L in range(1, MAXLEN + 1):
    for parity in (0, 1):
        key = (L, parity)
        if key in nz_table:
            d = nz_table[key]
            log(f"{L:>2} {parity:>7} {d['total']:>8} {d['P_sym']:>8} {d['P_tr']:>8} {d['P_t0']:>8}")
        else:
            log(f"{L:>2} {parity:>7} {0:>8} {0:>8} {0:>8} {0:>8}")

# ---------------------------------------------------------------------------
# FINAL VERDICT
# ---------------------------------------------------------------------------
overall = (sentinel_pass and E1_pass and E2_pass and E3_pass and E4_pass
           and E5_parity_pass and E2prime_pass)
log("\n" + "=" * 78)
log(f"VERDICT: SENTINELS={'PASS' if sentinel_pass else 'FAIL'} | "
    f"E1={'PASS' if E1_pass else 'FAIL'} | E2={'PASS' if E2_pass else 'FAIL'} | "
    f"E2'={'PASS' if E2prime_pass else 'FAIL'} | "
    f"E3={'PASS' if E3_pass else 'FAIL'} | E4={'PASS' if E4_pass else 'FAIL'} | "
    f"E5_parity={'PASS' if E5_parity_pass else 'FAIL'} | OVERALL={'PASS' if overall else 'FAIL'}")
log("=" * 78)

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write("\n".join(_LOG) + "\n")

log(f"\n[WRITE] results -> {OUT_PATH}")
