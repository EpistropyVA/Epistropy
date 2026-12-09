#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
does_the_fold_height_count_like_the_sketch.py

Seventh in the series on the 20-face space of one body-centred cell.

V's sketch (hand drawing, this session): a zig-zag that folds back in the
x-y plane cannot land on the plane it came from, so the return is pushed
one unit along the remaining axis, and each further fold raises that
height by one.  "The height is the count."

Measured so far (previous scripts in this folder, exact arithmetic):
    delta(w) := tr(e1 w e1) - tr(e2 w e2) = (1/2) tr(z w)
    xXy    (one fold + one fresh axis)  -> delta = 6  = 2 * 3^1
    xXxXy  (two folds + one fresh axis) -> delta = 54 = 2 * 3^3
so the exponent rises by 2 per fold.  The sketch, read as a formula,
predicts the continuation.

PRE-REGISTERED (written before the run):
  Y1  delta( (xX)^n y ) = 2 * 3^(2n-1) for n = 1, 2, 3, 4
      (lengths 3, 5, 7, 9).
      FAIL CELL: any n breaks the formula.  n=1 and n=2 are already
      known, so the content of Y1 is entirely in n=3 and n=4 -- they are
      an extrapolation being tested, not a restatement.
  Y2  every word whose NET lattice displacement is zero has delta = 0.
      Reading being tested: a fold that genuinely closes registers
      nothing; the register only sees displacement that was not undone.
      FAIL CELL: some closed word fires.
  Y3  delta depends on the number of folds and on whether a fresh axis
      was appended, but NOT on which fresh axis: (xX)^n y, (xX)^n Y,
      (xX)^n z, (xX)^n Z all give the same value.
      FAIL CELL: the value depends on the choice.

GATES:
  G1  re-derive the two known values (n=1, n=2) inside this script by
      the same delta route, so that Y1's new cases sit on a reproduced
      baseline rather than on a quoted one.
  G2  the scan must be able to return values other than 2*3^k: the full
      map of delta against net displacement is computed for all words of
      length 3 and 5, so a constant would be visible.
  CONTROL  Y2 is only informative if closed words exist in the scanned
      set and if non-closed words DO fire.  Both counts are reported.

ALSO MEASURED (no prediction):
  A1  the full map: net lattice displacement -> set of delta values, for
      all words of length 3 and of length 5.
  A2  folds on two different axes: xXyY..., and whether two different
      folds compose the same way as two identical ones.
  A3  where the fold lands, in lattice terms: the net displacement of
      each firing family, to see whether firing coincides with a
      displacement that has a component on an axis not used by the fold
      (the sketch's "pushed to z=1").

Exact integer arithmetic.  Results ->
does_the_fold_height_count_like_the_sketch_results.txt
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
OUT_PATH = BASE_DIR + "/does_the_fold_height_count_like_the_sketch_results.txt"

N = 20
AXIAL = ['x', 'X', 'y', 'Y', 'z', 'Z']
DISP = {'x': (1, 0, 0), 'X': (-1, 0, 0), 'y': (0, 1, 0), 'Y': (0, -1, 0),
        'z': (0, 0, 1), 'Z': (0, 0, -1), '0': (0, 0, 0)}
AXIS_OF = {'x': 0, 'X': 0, 'y': 1, 'Y': 1, 'z': 2, 'Z': 2}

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


def net_disp(word):
    v = [0, 0, 0]
    for c in word:
        d = DISP[c]
        v = [v[0] + d[0], v[1] + d[1], v[2] + d[2]]
    return tuple(v)


def main():
    log("=" * 78)
    log("does the fold height count like the sketch?")
    log("  PRE-REGISTERED Y1: delta((xX)^n y) = 2*3^(2n-1), n = 1..4")
    log("                     (n=1,2 known; the content is n=3,4)")
    log("  PRE-REGISTERED Y2: net displacement 0  =>  delta = 0")
    log("  PRE-REGISTERED Y3: the fresh axis choice does not change delta")
    log("=" * 78)
    log("")

    _Td = ref.build_T_matrices()
    T = {a: to_int_np(_Td[DISP[a]]) for a in AXIAL + ['0']}
    I20 = eye(N)
    rows = []
    for a in AXIAL + ['0']:
        Ta = T[a]
        rows.append(Matrix(np.kron(Ta, np.eye(N, dtype=np.int64))
                           - np.kron(np.eye(N, dtype=np.int64), Ta.T)))
    ns = Matrix.vstack(*rows).nullspace()
    assert len(ns) == 2
    cent = [B for B in [Matrix(N, N, list(v)) for v in ns]
            if any(B[i, j] != 0 for i in range(N) for j in range(N) if i != j)
            or len({B[i, i] for i in range(N)}) > 1]
    zs = cent[0]
    assert zs * zs == 4 * I20
    z = np.array([[int(zs[i, j]) for j in range(N)] for i in range(N)],
                 dtype=np.int64)

    def word_matrix(word):
        M = np.eye(N, dtype=object)
        for c in word:
            M = M @ T[c].astype(object)
        return M

    def delta(word):
        return Fraction(int(np.trace(z.astype(object) @ word_matrix(word))), 2)

    # ---- G1 + Y1 ---------------------------------------------------------
    log("== G1 + Y1: the fold family (xX)^n y ==")
    log("    n   word            length   delta            2*3^(2n-1)   match")
    y1 = True
    for n in (1, 2, 3, 4):
        w = list('xX' * n) + ['y']
        d = delta(w)
        pred = Fraction(2 * 3 ** (2 * n - 1))
        ok = (d == pred)
        if not ok:
            y1 = False
        log("    %d   %-14s  %6d   %-14s   %-10s   %s"
            % (n, ''.join(w), len(w), d, pred, "yes" if ok else "NO"))
    log("  Y1 : %s" % ("CONFIRMED -- the sketch's continuation holds at "
                       "n=3 and n=4"
                       if y1 else "FALSIFIED -- this is the FAIL cell"))
    log("")

    # ---- Y3 --------------------------------------------------------------
    log("== Y3: does the choice of fresh axis matter? ==")
    log("    n   appended   delta")
    vals_by_n = {}
    for n in (1, 2, 3):
        vs = {}
        for tail in ('y', 'Y', 'z', 'Z'):
            w = list('xX' * n) + [tail]
            d = delta(w)
            vs[tail] = d
            log("    %d   %-8s   %s" % (n, tail, d))
        vals_by_n[n] = vs
    y3 = all(len(set(v.values())) == 1 for v in vals_by_n.values())
    log("  Y3 : %s" % ("CONFIRMED -- the fresh axis is interchangeable"
                       if y3 else "FALSIFIED -- this is the FAIL cell"))
    log("")
    log("  for contrast, appending a letter on the SAME axis as the fold:")
    for n in (1, 2):
        for tail in ('x', 'X'):
            w = list('xX' * n) + [tail]
            log("    n=%d  %-10s  delta = %s" % (n, ''.join(w), delta(w)))
    log("")

    # ---- Y2 + A1 ---------------------------------------------------------
    log("== Y2 / A1: delta against NET LATTICE DISPLACEMENT ==")
    for L in (3, 5):
        by_disp = {}
        for w in itertools.product(AXIAL, repeat=L):
            d = delta(w)
            v = net_disp(w)
            key = (abs(v[0]), abs(v[1]), abs(v[2]))
            key = tuple(sorted(key, reverse=True))
            b = by_disp.setdefault(key, {})
            b[d] = b.get(d, 0) + 1
        log("  length %d, grouped by |net displacement| (sorted):" % L)
        log("    |disp| sorted   #words   delta values")
        for key in sorted(by_disp):
            b = by_disp[key]
            log("    %-14s  %6d   %s"
                % (str(key), sum(b.values()),
                   ", ".join("%s:%d" % (k, v) for k, v in sorted(b.items()))))
        log("")

    closed_fire = []
    open_fire = 0
    n_closed = 0
    for L in (3, 5):
        for w in itertools.product(AXIAL, repeat=L):
            v = net_disp(w)
            d = delta(w)
            if v == (0, 0, 0):
                n_closed += 1
                if d != 0:
                    if len(closed_fire) < 5:
                        closed_fire.append((''.join(w), d))
            elif d != 0:
                open_fire += 1
    log("  closed words (net displacement 0) in the L=3,5 scan : %d" % n_closed)
    log("  of those, firing                                    : %d" %
        len(closed_fire))
    log("  non-closed words that fire                          : %d" % open_fire)
    Y2 = (n_closed > 0 and not closed_fire)
    ctrl_ok = (n_closed > 0 and open_fire > 0)
    log("  CONTROL (closed words exist AND open words fire)    : %s"
        % ("PASS" if ctrl_ok else "FAIL -- Y2 carries nothing"))
    if closed_fire:
        for wf in closed_fire:
            log("     firing closed word: %s -> %s" % wf)
    log("  Y2 : %s" % ("CONFIRMED -- a walk that truly closes registers "
                       "nothing"
                       if Y2 else "FALSIFIED -- this is the FAIL cell"))
    log("")

    # ---- A2 --------------------------------------------------------------
    log("== A2: folds on two DIFFERENT axes ==")
    for w in ('xXyY', 'xXyYz', 'xXyz', 'xyXY', 'xXyYzZ', 'xXzZy'):
        log("    %-8s  net disp %-12s  delta = %s"
            % (w, str(net_disp(list(w))), delta(list(w))))
    log("")

    # ---- A3 --------------------------------------------------------------
    log("== A3: does firing coincide with displacement off the fold axis? ==")
    log("    family                 net disp        delta")
    for w in ('xXx', 'xXy', 'xyz', 'xXxXy', 'xXxXx', 'xyzyx'):
        log("    %-20s   %-14s  %s"
            % (w, str(net_disp(list(w))), delta(list(w))))
    log("  reading offered, not asserted: in the sketch the fold is pushed")
    log("  off the plane it came from.  The rows above pair each family's")
    log("  net displacement with its delta; whether that is the same thing")
    log("  is a judgement on this table, not a further measurement.")
    log("")

    log("=" * 78)
    log("SUMMARY")
    log("=" * 78)
    log("  Y1 delta((xX)^n y) = 2*3^(2n-1), n=1..4 : %s"
        % ("CONFIRMED" if y1 else "FALSIFIED"))
    log("  Y2 closed walks register nothing        : %s"
        % ("CONFIRMED" if Y2 else "FALSIFIED"))
    log("  Y3 fresh-axis choice irrelevant         : %s"
        % ("CONFIRMED" if y3 else "FALSIFIED"))
    log("  control: closed exist and open fire     : %s"
        % ("PASS" if ctrl_ok else "FAIL"))
    log("")
    log("  Scope: one body-centred cell, 20 faces, words over the six")
    log("  axial letters.  The sketch is a picture of a walk on the")
    log("  lattice; delta is a trace in the face algebra.  This script")
    log("  measures the formula the sketch implies, NOT the picture.")
    flush_log()


if __name__ == "__main__":
    main()
