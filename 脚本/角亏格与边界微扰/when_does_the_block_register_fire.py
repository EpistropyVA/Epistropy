#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
when_does_the_block_register_fire.py

Fifth in the series on the 20-face space of one body-centred cell.

Established so far (exact arithmetic, previous scripts in this folder):
  - 20 = im e1(10) + im e2(10), e_i the central primitive idempotents of
    the letter algebra A;  e1 = (I + z/2)/2 with z^2 = 4I.
  - the only scalar found separating the blocks is tr(e_i D1 e_i) = +-6,
    D1 = sum over the six orderings of T_x T_y T_z.
  - that +-6 is ORDER-BLIND: each of the six orderings contributes
    exactly +1 on e1 and -1 on e2.
  - it sits entirely in the symmetric ("messenger") half of D1; the
    antisymmetric ("pure time-order") half contributes 0.

The block-discriminating readout of any operator w is therefore

    delta(w) := tr(e1 w e1) - tr(e2 w e2) = tr((e1 - e2) w) = (1/2) tr(z w)

(using tr(e w e) = tr(e w) for an idempotent e, and e1 - e2 = z/2).
delta is what "which block" means as a number.  This script measures
delta on every word up to a bounded length and asks when it first fires.

PRE-REGISTERED (written before the run):
  V1  delta(w) = 0 for EVERY word of length 1 and 2, and some word of
      length 3 has delta != 0.
      FAIL CELL: any length-1 or length-2 word fires, or no length-3
      word fires.
  V2  firing requires all three axes to be present: a length-3 word over
      only one or two axes (xxy, xyx, xxx, ...) has delta = 0.
      FAIL CELL: some word on <= 2 distinct axes fires.
  V3  T_0 is grading-neutral for delta: inserting T_0 anywhere into a
      word does not change whether delta fires.
      FAIL CELL: some word fires only with, or only without, an inserted
      T_0.

GATES:
  G1  delta is well defined and integral-valued on integer words: report
      the denominator actually seen.  0 bits if it is always 1 or 2, but
      recorded because the whole table is read off it.
  G2  the measurement can return nonzero -- at least one word in the
      scanned set has delta != 0.  Without this the scan is a constant
      and V1/V2 carry nothing.
  G3  consistency with the previous script: the six orderings of xyz must
      each give delta = +2 (since tr(e1 Q e1) = +1 and tr(e2 Q e2) = -1).
      This is a re-derivation of a known number by a different route
      (delta via z, rather than two separate block traces).
      FAIL CELL: any of the six differs.

ALSO MEASURED (no prediction attached):
  A1  the full profile of delta by (length, number of distinct axes).
  A2  whether delta is periodic in length in any sense a "carry" reading
      would need: the set of delta values at lengths 3, 4, 5, 6 and
      whether longer words give the same value set, a scaled one, or an
      unrelated one.  Reported as a table; no periodicity is asserted.
  A3  reversal: delta(w) vs delta(reverse of w), and delta(w) vs
      delta(w with every letter replaced by its opposite direction).

Alphabet: the six axial letters for the main scan; a separate smaller
scan includes T_0 for V3.  Exact integer arithmetic (numpy int64 on
integer matrices; z has integer entries so tr(z w) is an integer and
delta = that / 2).

Results -> when_does_the_block_register_fire_results.txt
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
REF_PATH = BASE_DIR + "/bcc_image_method_test.py"
OUT_PATH = BASE_DIR + "/when_does_the_block_register_fire_results.txt"

N = 20
AXIAL = ['x', 'X', 'y', 'Y', 'z', 'Z']
ALL7 = AXIAL + ['0']
DISP = {'x': (1, 0, 0), 'X': (-1, 0, 0), 'y': (0, 1, 0), 'Y': (0, -1, 0),
        'z': (0, 0, 1), 'Z': (0, 0, -1), '0': (0, 0, 0)}
AXIS_OF = {'x': 0, 'X': 0, 'y': 1, 'Y': 1, 'z': 2, 'Z': 2}
OPPOSITE = {'x': 'X', 'X': 'x', 'y': 'Y', 'Y': 'y', 'z': 'Z', 'Z': 'z', '0': '0'}
MAXLEN = 6
MAXLEN7 = 5

_LOG = []


def log(msg=""):
    _LOG.append(str(msg))
    print(str(msg), flush=True)


def flush_log():
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(_LOG) + "\n")


_spec = importlib.util.spec_from_file_location("bcc_image_method_test", REF_PATH)
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


def to_int_np(M):
    Mf = np.asarray(M, dtype=np.float64)
    Mi = np.rint(Mf).astype(np.int64)
    assert np.array_equal(Mf, Mi.astype(np.float64))
    return Mi


def main():
    log("=" * 78)
    log("when does the block register fire?")
    log("  delta(w) := tr(e1 w e1) - tr(e2 w e2) = (1/2) tr(z w)")
    log("  PRE-REGISTERED V1: delta = 0 for all words of length 1 and 2;")
    log("                     some length-3 word fires.")
    log("  PRE-REGISTERED V2: firing requires all THREE axes present.")
    log("  PRE-REGISTERED V3: inserting T_0 does not change firing.")
    log("=" * 78)
    log("")

    _Td = ref.build_T_matrices()
    T = {a: to_int_np(_Td[DISP[a]]) for a in ALL7}

    # centre, rebuilt from the commutant (sympy for exactness, then to int)
    I20 = eye(N)
    rows = []
    for a in ALL7:
        Ta = T[a]
        rows.append(Matrix(np.kron(Ta, np.eye(N, dtype=np.int64))
                           - np.kron(np.eye(N, dtype=np.int64), Ta.T)))
    ns = Matrix.vstack(*rows).nullspace()
    assert len(ns) == 2, "centre is not 2-dimensional"
    cent = [Matrix(N, N, list(v)) for v in ns]
    zsym = [B for B in cent
            if any(B[i, j] != 0 for i in range(N) for j in range(N) if i != j)
            or len({B[i, i] for i in range(N)}) > 1][0]
    assert zsym * zsym == 4 * I20, "z not normalised to z^2 = 4I"
    dens = {Fraction(str(zsym[i, j])).denominator
            for i in range(N) for j in range(N)}
    log("== G1: delta's arithmetic ==")
    log("  denominators in z            : %s" % sorted(dens))
    z = np.array([[int(zsym[i, j]) for j in range(N)] for i in range(N)],
                 dtype=np.int64)
    log("  z is integral                : %s" % (dens == {1}))
    log("  delta(w) = tr(z w) / 2, so delta is a half-integer at worst")
    log("")

    def delta_of(Mat):
        """delta(w) as a Fraction."""
        return Fraction(int(np.trace(z @ Mat)), 2)

    # ---- G3 --------------------------------------------------------------
    log("== G3: re-derive the six orderings by the delta route ==")
    g3_ok = True
    for sg in itertools.permutations('xyz'):
        W = T[sg[0]] @ T[sg[1]] @ T[sg[2]]
        d = delta_of(W)
        if d != 2:
            g3_ok = False
        log("    %-5s  delta = %s   (expected 2)" % (''.join(sg), d))
    log("  G3 : %s" % ("PASS" if g3_ok else "FAIL"))
    log("")

    # ---- main scan -------------------------------------------------------
    log("== main scan: all words over the six axial letters, length <= %d =="
        % MAXLEN)
    # profile[(length, n_distinct_axes)] = dict(delta -> count)
    profile = {}
    firing_examples = {}
    nonzero_total = 0
    total = 0

    def walk(word, Mat):
        nonlocal nonzero_total, total
        if word:
            total += 1
            d = delta_of(Mat)
            nax = len({AXIS_OF[c] for c in word})
            key = (len(word), nax)
            bucket = profile.setdefault(key, {})
            bucket[d] = bucket.get(d, 0) + 1
            if d != 0:
                nonzero_total += 1
                if key not in firing_examples:
                    firing_examples[key] = (''.join(word), d)
        if len(word) == MAXLEN:
            return
        for a in AXIAL:
            walk(word + [a], Mat @ T[a] if word else T[a])

    walk([], np.eye(N, dtype=np.int64))
    log("  words scanned : %d" % total)
    log("  with delta != 0 : %d" % nonzero_total)
    G2 = nonzero_total > 0
    log("  G2 (scan can return nonzero) : %s"
        % ("PASS" if G2 else "FAIL -- everything below is a constant"))
    log("")

    log("  A1: profile by (length, number of distinct axes)")
    log("    len  axes   #words   delta values (value:count)   example")
    for key in sorted(profile):
        L, nax = key
        b = profile[key]
        n = sum(b.values())
        vals = ", ".join("%s:%d" % (k, v) for k, v in sorted(b.items()))
        ex = firing_examples.get(key)
        exs = "%s -> %s" % ex if ex else "-"
        log("    %3d  %4d   %6d   %-28s  %s" % (L, nax, n, vals[:28], exs))
    log("")

    # ---- V1 --------------------------------------------------------------
    log("== V1: is everything below length 3 silent? ==")
    l12 = [k for k in profile if k[0] <= 2]
    l12_fire = [k for k in l12 if any(v != 0 for v in profile[k])]
    l3 = [k for k in profile if k[0] == 3]
    l3_fire = [k for k in l3 if any(v != 0 for v in profile[k])]
    log("  length 1-2 buckets that fire : %s" % (l12_fire if l12_fire else "none"))
    log("  length 3 buckets that fire   : %s" % (l3_fire if l3_fire else "none"))
    V1 = (not l12_fire) and bool(l3_fire)
    log("  V1 : %s" % ("CONFIRMED" if V1 else "FALSIFIED -- this is the FAIL cell"))
    log("")

    # ---- V2 --------------------------------------------------------------
    log("== V2: does firing require all three axes? ==")
    bad = [k for k in profile if k[1] < 3 and any(v != 0 for v in profile[k])]
    log("  buckets with <3 distinct axes that fire : %s"
        % (bad if bad else "none"))
    if bad:
        for k in bad[:5]:
            log("     %s  example %s" % (k, firing_examples.get(k)))
    V2 = not bad
    log("  V2 : %s" % ("CONFIRMED" if V2 else "FALSIFIED -- this is the FAIL cell"))
    log("")

    # ---- V3 --------------------------------------------------------------
    log("== V3: is T_0 neutral for delta? ==")
    mismatch = []
    checked = 0
    for L in (2, 3, 4):
        for word in itertools.product(AXIAL, repeat=L):
            W = T[word[0]]
            for c in word[1:]:
                W = W @ T[c]
            d0 = delta_of(W)
            for pos in range(L + 1):
                w2 = list(word[:pos]) + ['0'] + list(word[pos:])
                W2 = T[w2[0]]
                for c in w2[1:]:
                    W2 = W2 @ T[c]
                d1 = delta_of(W2)
                checked += 1
                if (d0 != 0) != (d1 != 0):
                    if len(mismatch) < 6:
                        mismatch.append((''.join(word), pos, d0, d1))
    log("  insertions checked : %d" % checked)
    log("  cases where firing changed : %d" % len(mismatch))
    for m in mismatch:
        log("     word %s, insert at %d : delta %s -> %s" % m)
    V3 = not mismatch
    log("  V3 : %s" % ("CONFIRMED -- T_0 is delta-neutral"
                       if V3 else "FALSIFIED -- this is the FAIL cell"))
    log("")

    # ---- A2 --------------------------------------------------------------
    log("== A2: the value set of delta by length (carry / period reading) ==")
    log("    len   distinct delta values")
    for L in range(1, MAXLEN + 1):
        vals = set()
        for k in profile:
            if k[0] == L:
                vals |= set(profile[k])
        log("    %3d   %s" % (L, sorted(vals)))
    log("  No periodicity is asserted here; the table is the measurement.")
    log("  A 'carry' reading would need a place-value structure across")
    log("  lengths; whether these value sets show one is a judgement, not")
    log("  a reading, and is left to the caller.")
    log("")

    # ---- A3 --------------------------------------------------------------
    log("== A3: delta under reversal and under direction flip ==")
    rev_diff = flip_diff = 0
    n3 = 0
    for word in itertools.product(AXIAL, repeat=3):
        W = T[word[0]] @ T[word[1]] @ T[word[2]]
        d = delta_of(W)
        r = tuple(reversed(word))
        Wr = T[r[0]] @ T[r[1]] @ T[r[2]]
        f = tuple(OPPOSITE[c] for c in word)
        Wf = T[f[0]] @ T[f[1]] @ T[f[2]]
        n3 += 1
        if delta_of(Wr) != d:
            rev_diff += 1
        if delta_of(Wf) != d:
            flip_diff += 1
    log("  length-3 words : %d" % n3)
    log("  delta changes under reversal      : %d" % rev_diff)
    log("  delta changes under direction flip: %d" % flip_diff)
    log("  (reversal invariance would say delta cannot see time order,")
    log("   consistent with the order-blindness already measured)")
    log("")

    log("=" * 78)
    log("SUMMARY")
    log("=" * 78)
    log("  G2 scan returns nonzero            : %s" % ("PASS" if G2 else "FAIL"))
    log("  G3 six orderings all give delta 2  : %s" % ("PASS" if g3_ok else "FAIL"))
    log("  V1 silent below length 3           : %s"
        % ("CONFIRMED" if V1 else "FALSIFIED"))
    log("  V2 firing needs all three axes     : %s"
        % ("CONFIRMED" if V2 else "FALSIFIED"))
    log("  V3 T_0 is delta-neutral            : %s"
        % ("CONFIRMED" if V3 else "FALSIFIED"))
    log("  delta invariant under reversal     : %s" % (rev_diff == 0))
    log("  delta invariant under flip         : %s" % (flip_diff == 0))
    log("")
    log("  Scope: one body-centred cell, 20 faces, words of length <= %d"
        % MAXLEN)
    log("  over the six axial letters (plus T_0 for V3 only).  Nothing here")
    log("  identifies delta with any named cocycle; the framework's carry")
    log("  is recorded as a 2-cocycle and delta first fires at length 3 --")
    log("  those two degrees are different and this script does NOT weld")
    log("  them.")
    flush_log()


if __name__ == "__main__":
    main()
