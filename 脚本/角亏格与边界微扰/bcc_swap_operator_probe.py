#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bcc_swap_operator_probe.py -- who implements the swap of the two Mat(10)
worlds?  Follow-up to bcc_step_capping_four_gates.py (v422 finding:
transpose fixes each block = per-block Clifford conjugation, NOT the swap).

CRITERION: any algebra (anti-)automorphism phi of A that swaps the two
blocks must send the non-scalar centre element Zc (eigenvalues +-72/11)
to -Zc (up to adding a scalar: phi(Zc) = a I + b Zc with b = -1, a = 0
since tr Zc = 0 is preserved by all candidates below).

CANDIDATES (geometric):
  C1  point inversion    -- letter map x<->X, y<->Y, z<->Z, 0->0, word order
                            preserved (automorphism candidate).
  C2  time reversal      -- word order reversed, letters unchanged
                            (anti-automorphism candidate).
  C3  inversion+reversal -- both (composition).

METHOD: Zc = sum_i c_i * M(word_i) with exact rational c_i (recovered by
two-prime CRT + rational reconstruction of the canonical RREF nullspace,
same as parent script).  phi(Zc) := sum_i c_i * M(phi(word_i)) computed in
exact integer arithmetic.  For each candidate: (a) is phi(Zc) central?
(b) solve phi(Zc) = a I + b Zc and verify exactly.  b = -1 => swap found.
If phi(Zc) is not even central, the word-wise map is not a homomorphism
on A -- candidate dies (NEGATIVE-as-is).

Results -> bcc_swap_operator_probe_results.txt (same dir)
"""

import io
import importlib.util
import sys
from fractions import Fraction

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PARENT_PATH = BASE_DIR + "/bcc_step_capping_four_gates.py"
OUT_PATH = BASE_DIR + "/bcc_swap_operator_probe_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


log("=" * 78)
log("bcc_swap_operator_probe : who swaps the two Mat(10) worlds?")
log("=" * 78)
log("\n[loading parent script -- reruns sentinel + centre extraction]")

_spec = importlib.util.spec_from_file_location("bcc_step_capping_four_gates", PARENT_PATH)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

N = base.N
P1, P2 = base.P1, base.P2
T = base.T
basis_words = base.basis_words
basis_mats = base.basis_mats
Zc = base.Zc                       # Fraction matrix, tr = 0, eigenvalues +-72/11
IF = base.IF

log("\n[parent loaded: sentinel and centre already verified]")

# ---------------------------------------------------------------------------
# Recover the exact rational coefficient vector of Zc over the word basis.
# Identify which canonical nullspace vector built Zc by rebuilding both.
# ---------------------------------------------------------------------------
NB = len(basis_mats)
Mmod = P1 * P2
coeff_vecs = []
for k in range(2):
    cs = []
    for i in range(NB):
        c = base.rational_reconstruct(
            base.crt_lift(int(base.null1[k][i]), int(base.null2[k][i])) % Mmod, Mmod)
        cs.append(c)
    coeff_vecs.append(cs)

zc_coeffs = None
for k in range(2):
    Mk = np.zeros((N, N), dtype=object)
    for i, c in enumerate(coeff_vecs[k]):
        if c != 0:
            Mk = Mk + np.array([[c * int(x) for x in row] for row in basis_mats[i]],
                               dtype=object)
    if all(Fraction(Mk[i, j]) == Zc[i, j] for i in range(N) for j in range(N)):
        zc_coeffs = coeff_vecs[k]
        log(f"  Zc = canonical nullspace vector {k}; "
            f"nonzero coefficients: {sum(1 for c in zc_coeffs if c)} / {NB}")
        break
if zc_coeffs is None:
    log("  [FAIL] could not match Zc to a canonical nullspace vector -- abort.")
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(_LOG) + "\n")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Candidate word maps.
# ---------------------------------------------------------------------------
SWAPCASE = {'x': 'X', 'X': 'x', 'y': 'Y', 'Y': 'y', 'z': 'Z', 'Z': 'z', '0': '0'}


def word_matrix(word):
    """Exact product matrix of a letter word ('(I)' = identity)."""
    if word == '(I)':
        return np.array(np.eye(N, dtype=int), dtype=object)
    M = np.array(np.eye(N, dtype=int), dtype=object)
    for letter in word:
        M = M @ T[letter]
    return M


# sanity: word basis reproduces itself
_chk = word_matrix(basis_words[5])
assert all(int(_chk[i, j]) == int(basis_mats[5][i, j]) for i in range(N) for j in range(N)), \
    "word order convention mismatch"
log("  word-order convention check: PASS (word string = left-to-right product)")

CANDIDATES = {
    'C1 inversion (x<->X, order kept)':
        lambda w: ''.join(SWAPCASE[l] for l in w),
    'C2 time reversal (order flipped)':
        lambda w: w[::-1],
    'C3 inversion + reversal':
        lambda w: ''.join(SWAPCASE[l] for l in w)[::-1],
}


def analyse(name, wmap):
    log("\n" + "-" * 78)
    log(name)
    Zphi = np.zeros((N, N), dtype=object)
    for word, c in zip(basis_words, zc_coeffs):
        if c == 0:
            continue
        w2 = word if word == '(I)' else wmap(word)
        Zphi = Zphi + np.array([[c * Fraction(int(x)) for x in row]
                                for row in word_matrix(w2)], dtype=object)
    # (a) centrality
    central = True
    for letter in base.LETTERS:
        Cm = T[letter].astype(object) @ Zphi - Zphi @ T[letter].astype(object)
        if any(Fraction(x) != 0 for x in Cm.reshape(-1)):
            central = False
            break
    log(f"  phi(Zc) central: {central}")
    if not central:
        log("  -> word-wise map is NOT a homomorphism on A; candidate dies "
            "(NEGATIVE-as-is).")
        return None
    # (b) solve phi(Zc) = a I + b Zc from two independent positions
    pos = None
    for i in range(N):
        for j in range(N):
            if i != j and Zc[i, j] != 0:
                pos = (i, j)
                break
        if pos:
            break
    if pos:
        b = Fraction(Zphi[pos[0], pos[1]]) / Zc[pos[0], pos[1]]
    else:
        b = (Fraction(Zphi[1, 1]) - Fraction(Zphi[0, 0])) / (Zc[1, 1] - Zc[0, 0])
    a = Fraction(Zphi[0, 0]) - b * Zc[0, 0]
    resid = Zphi - (a * IF + b * Zc)
    exact = all(Fraction(x) == 0 for x in resid.reshape(-1))
    log(f"  phi(Zc) = a I + b Zc with a={a}, b={b} -- exact: {exact}")
    if exact and b == -1 and a == 0:
        log("  -> *** SWAP FOUND: this map exchanges the two worlds. ***")
    elif exact and b == 1 and a == 0:
        log("  -> fixes Zc: per-block symmetry, not the swap.")
    elif exact:
        log(f"  -> centre action (a,b)=({a},{b}) -- unexpected, record as finding.")
    return (a, b) if exact else None


results = {}
for name, wmap in CANDIDATES.items():
    results[name] = analyse(name, wmap)

log("\n" + "=" * 78)
log("VERDICT")
log("=" * 78)
for name, r in results.items():
    if r is None:
        log(f"  {name}: NOT a homomorphism (dies)")
    else:
        a, b = r
        tag = 'SWAP' if (b == -1 and a == 0) else ('block-fixing' if b == 1 else 'other')
        log(f"  {name}: phi(Zc) = {a} I + {b} Zc  [{tag}]")

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n[WRITTEN] {OUT_PATH}")
