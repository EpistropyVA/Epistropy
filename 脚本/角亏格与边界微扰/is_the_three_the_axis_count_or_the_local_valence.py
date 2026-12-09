#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
is_the_three_the_axis_count_or_the_local_valence.py

Sixth in the series on the 20-face space of one body-centred cell.

when_does_the_block_register_fire.py measured the block readout
    delta(w) = tr(e1 w e1) - tr(e2 w e2) = (1/2) tr(z w)
over all 55986 words of length <= 6 in the six axial letters, and found:
    length 1,2,4,6 : delta == 0 everywhere
    length 3       : delta in {0, 2, 6}
    length 5       : delta in {0, 2, 6, 18, 54}
i.e. every value is 2 * 3^k.

Two candidate readings of that 3, which coincide numerically in this
object and must be separated:
  (a) 3 = the number of axes (x, y, z).  Under this reading the base
      would change with the dimension of the lattice.
  (b) 3 = something local to a single letter.  The record already has a
      candidate: the bounce identity T_a T_a^T T_a = 9 T_a with T_a of
      rank 2 and both singular values 3 (Fano-SC协边流形与边界层析,
      the v413 entry).  Under this reading the 3 is a valence, and the
      axis count is a coincidence.

Reading (a) is already in tension with the measured data: the word
xXxXy uses only TWO axes (x and y; z never appears) and still reaches
delta = 54 = 2*3^3, and xXy uses two axes and reaches 6 = 2*3.  This
script makes that observation exact and then tests (b) directly.

PRE-REGISTERED (written before the run):
  X1  every T_a has constant row sum 3 and constant column sum 3, so the
      3 is a local valence, not a global axis count.
      FAIL CELL: the row sums are not constant, or not 3.
  X2  inside the (length 3, 2 distinct axes) bucket, delta = 6 exactly
      for the words containing an opposite pair a-abar, and delta = 0
      for the rest.
      FAIL CELL: any other pattern separates the 72 firing words from
      the 72 silent ones.
  X3  B_a = T_a T_abar satisfies B_a/9 idempotent of rank 2, and
      B_a != 9*I, so a bounce does NOT return to where it started: it
      lands in a 2-dimensional subspace.
      FAIL CELL: B_a/9 is not idempotent, or B_a == 9*I.

ALSO MEASURED (no prediction attached):
  A1  the exact rule for delta on length-3 words: a table of the
      distinct (multiset shape -> delta) pairs, so the "one bounce is
      worth three, one fresh axis is worth one" reading is either
      exhibited or refuted in full.
  A2  the axis-count reading, stated as a falsifiable count: how many
      firing words use 1, 2, 3 distinct axes, and what is the maximum
      delta reachable without ever using the third axis.
  A3  where a bounce lands: the rank of B_a, its trace, whether
      im(B_a) depends on a, and whether the three im(B_a) together span
      more than any one of them (V's reading: the return borrows a
      landing point rather than cancelling).

CANNOT BE DONE HERE, stated rather than faked:
  the decisive test of reading (a) is to rebuild this whole object in a
  lattice of dimension d != 3 and see whether the base becomes d.  That
  needs a new construction, not a new measurement: in dimension d the
  cell has 2^d corners, splitting by parity into two sets of 2^(d-1),
  giving 2*C(2^(d-1)+1, 3) faces -- 2 faces for d=2 (degenerate) and
  168 for d=4.  The d=4 case would need the commutant of seven 168x168
  generators, i.e. a 28224-unknown linear system per generator, which
  is out of reach by the method used in this series.  Recorded as an
  open construction, not attempted.

Exact integer arithmetic.  Results ->
is_the_three_the_axis_count_or_the_local_valence_results.txt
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
OUT_PATH = (BASE_DIR +
            "/is_the_three_the_axis_count_or_the_local_valence_results.txt")

N = 20
AXIAL = ['x', 'X', 'y', 'Y', 'z', 'Z']
DISP = {'x': (1, 0, 0), 'X': (-1, 0, 0), 'y': (0, 1, 0), 'Y': (0, -1, 0),
        'z': (0, 0, 1), 'Z': (0, 0, -1), '0': (0, 0, 0)}
AXIS_OF = {'x': 0, 'X': 0, 'y': 1, 'Y': 1, 'z': 2, 'Z': 2}
OPP = {'x': 'X', 'X': 'x', 'y': 'Y', 'Y': 'y', 'z': 'Z', 'Z': 'z'}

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
    log("is the 3 in delta = 2*3^k the axis count, or a local valence?")
    log("  PRE-REGISTERED X1: every T_a has constant row and column sum 3")
    log("  PRE-REGISTERED X2: in (len 3, 2 axes), delta=6 iff the word")
    log("                     contains an opposite pair a-abar")
    log("  PRE-REGISTERED X3: B_a/9 is a rank-2 idempotent and B_a != 9I")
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
    cent = [Matrix(N, N, list(v)) for v in ns]
    zs = [B for B in cent
          if any(B[i, j] != 0 for i in range(N) for j in range(N) if i != j)
          or len({B[i, i] for i in range(N)}) > 1][0]
    assert zs * zs == 4 * I20
    z = np.array([[int(zs[i, j]) for j in range(N)] for i in range(N)],
                 dtype=np.int64)

    def delta(Mat):
        return Fraction(int(np.trace(z @ Mat)), 2)

    # ---- X1 --------------------------------------------------------------
    log("== X1: the local valence of a single letter ==")
    log("    letter   row sums            col sums            rank")
    x1 = True
    for a in AXIAL:
        rs = set(T[a].sum(axis=1).tolist())
        cs = set(T[a].sum(axis=0).tolist())
        rk = np.linalg.matrix_rank(T[a].astype(float))
        log("    %-6s   %-18s  %-18s  %d"
            % (a, sorted(rs), sorted(cs), rk))
        if rs != {3} or cs != {3}:
            x1 = False
    log("  X1 (row and column sums all 3) : %s"
        % ("CONFIRMED" if x1 else "FALSIFIED -- this is the FAIL cell"))
    if not x1:
        log("    => the 3 is not a constant valence; the reading that the")
        log("       base comes from a per-letter number needs another")
        log("       candidate.  Reported as measured.")
    log("  for reference, the record states T_a has rank 2 with both")
    log("  singular values 3 (bounce identity T_a T_a^T T_a = 9 T_a):")
    for a in ('x',):
        sv = np.linalg.svd(T[a].astype(float), compute_uv=False)
        nz = [round(float(s), 9) for s in sv if s > 1e-9]
        log("    T_%s nonzero singular values : %s" % (a, nz))
        lhs = T[a] @ T[a].T @ T[a]
        log("    T_%s T_%s^T T_%s == 9 T_%s (exact ints) : %s"
            % (a, a, a, a, np.array_equal(lhs, 9 * T[a])))
    log("")

    # ---- X3 --------------------------------------------------------------
    log("== X3: where does a bounce land? ==")
    x3 = True
    for a in ('x', 'y', 'z'):
        B = T[a] @ T[OPP[a]]
        isI = np.array_equal(B, 9 * np.eye(N, dtype=np.int64))
        P9 = Fraction(1, 9)
        Bf = Matrix(B.tolist()) / 9
        idem = (Bf * Bf == Bf)
        rk = Bf.rank()
        log("    B_%s = T_%s T_%s : rank %d , trace %s , B/9 idempotent %s , B == 9I %s"
            % (a, a, OPP[a], rk, int(np.trace(B)), idem, isI))
        if not idem or isI or rk != 2:
            x3 = False
    log("  X3 (B_a/9 rank-2 idempotent, B_a != 9I) : %s"
        % ("CONFIRMED" if x3 else "FALSIFIED -- this is the FAIL cell"))
    log("")
    log("  A3: do the three bounces land in the same place?")
    ims = {}
    for a in ('x', 'y', 'z'):
        Bf = Matrix((T[a] @ T[OPP[a]]).tolist())
        ims[a] = Matrix.hstack(*Bf.columnspace())
        log("    dim im(B_%s) = %d" % (a, ims[a].cols))
    joint = Matrix.hstack(ims['x'], ims['y'], ims['z'])
    log("    dim( im B_x + im B_y + im B_z ) = %d  (each is 2)" % joint.rank())
    for p, q in (('x', 'y'), ('x', 'z'), ('y', 'z')):
        d = ims[p].rank() + ims[q].rank() - Matrix.hstack(ims[p], ims[q]).rank()
        log("    dim( im B_%s & im B_%s ) = %d" % (p, q, d))
    log("  => a bounce is a rank-2 landing, and the three landings are")
    log("     compared above.  Whether that is 'borrowing a third axis'")
    log("     is a reading; the dimensions are the measurement.")
    log("")

    # ---- X2 + A1 --------------------------------------------------------
    log("== X2 / A1: the exact rule for delta on length-3 words ==")
    shapes = {}
    for w in itertools.product(AXIAL, repeat=3):
        W = T[w[0]] @ T[w[1]] @ T[w[2]]
        d = delta(W)
        naxes = len({AXIS_OF[c] for c in w})
        has_opp = any(OPP[w[i]] == w[j]
                      for i in range(3) for j in range(3) if i != j)
        rep = any(w[i] == w[j] for i in range(3) for j in range(3) if i != j)
        key = (naxes, has_opp, rep)
        shapes.setdefault(key, {}).setdefault(d, 0)
        shapes[key][d] += 1
    log("    axes  has a-abar  has repeat   #words   delta values")
    for key in sorted(shapes):
        naxes, ho, rp = key
        b = shapes[key]
        log("    %4d  %9s  %10s   %6d   %s"
            % (naxes, ho, rp, sum(b.values()),
               ", ".join("%s:%d" % (k, v) for k, v in sorted(b.items()))))
    two_axis = {k: v for k, v in shapes.items() if k[0] == 2}
    fire_opp = all(set(v) == {6} for k, v in two_axis.items() if k[1])
    silent_noopp = all(set(v) == {0} for k, v in two_axis.items() if not k[1])
    X2 = fire_opp and silent_noopp
    log("  X2 (2-axis words: delta=6 iff an opposite pair is present) : %s"
        % ("CONFIRMED" if X2 else "FALSIFIED -- see the table"))
    log("")

    # ---- A2 --------------------------------------------------------------
    log("== A2: the axis-count reading, as a falsifiable count ==")
    best = {1: Fraction(0), 2: Fraction(0), 3: Fraction(0)}
    counts = {1: 0, 2: 0, 3: 0}
    for L in (3, 5):
        for w in itertools.product(AXIAL, repeat=L):
            axes = {AXIS_OF[c] for c in w}
            if len(axes) > 2 and L == 5:
                continue  # keep the 3-axis case to L=3 for cost
            W = T[w[0]]
            for c in w[1:]:
                W = W @ T[c]
            d = delta(W)
            k = len(axes)
            if d != 0:
                counts[k] += 1
                if d > best[k]:
                    best[k] = d
    log("    distinct axes used   firing words   max delta reached")
    for k in (1, 2, 3):
        log("    %18d   %12d   %s" % (k, counts[k], best[k]))
    log("  the decisive number: the largest delta reachable WITHOUT ever")
    log("  using the third axis is %s." % best[2])
    if best[2] >= 6:
        log("  => a word that never touches the third axis still picks up")
        log("     a factor of 3.  The base cannot be the number of axes")
        log("     present in the word.  Reading (a) is FALSIFIED in that")
        log("     form.  ⚠ it is NOT falsified in the weaker form 'the")
        log("     base equals the lattice dimension' -- that needs the")
        log("     d != 3 construction, which is not attempted here.")
    else:
        log("  => no factor of 3 appears without the third axis; reading")
        log("     (a) survives in this object.")
    log("")

    log("=" * 78)
    log("SUMMARY")
    log("=" * 78)
    log("  X1 T_a has constant valence 3        : %s"
        % ("CONFIRMED" if x1 else "FALSIFIED"))
    log("  X2 2-axis firing iff opposite pair   : %s"
        % ("CONFIRMED" if X2 else "FALSIFIED"))
    log("  X3 bounce = rank-2 landing, not 9I   : %s"
        % ("CONFIRMED" if x3 else "FALSIFIED"))
    log("  max delta without the third axis     : %s" % best[2])
    log("")
    log("  Scope: one body-centred cell, 20 faces, words over the six")
    log("  axial letters.  The dimension dependence of the base (whether")
    log("  it is 3 because the lattice is 3-dimensional) is NOT tested")
    log("  here and cannot be, by this method -- see the module docstring.")
    flush_log()


if __name__ == "__main__":
    main()
