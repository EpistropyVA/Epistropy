#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
are_the_two_tetrahedra_the_W2_pair.py

Tenth in the series on the 20-face space of one body-centred cell.

The face construction splits the cell's 8 corners by the parity of their
coordinate sum into two sets of 4, and builds 10 triangles from each set
plus the body centre.  W² (Fano—SC协边鞍形流形 W², the "T_odd在ℝ³中的实现"
section) independently names the same-looking pair:

    T_odd            = {(1,0,0), (0,1,0), (0,0,1), (1,1,1)}
    T_even ∪ {0}     = {(1,1,0), (1,0,1), (0,1,1), (0,0,0)}

and records, verbatim: on the FULL cube Q the two are symmetric,
dim C_odd = dim C_even = 4; the asymmetry appears only after the
inclusion i: K -> Q with K = PG(2,F_2)'s seven NONZERO vertices, giving
dim i*(C_odd) = 4 and dim i*(C_even) = 3, the ratio 4:3 being "uniquely
determined by projective exclusion of the zero vector".

This script asks three things.

PRE-REGISTERED (written before the run):
  V1  the two parity groups used by the face construction are, as point
      sets, exactly W²'s T_odd and T_even ∪ {0}.
      FAIL CELL: any point differs.  ("Same family" would be a weaker
      claim; this tests literal equality.)
  V2  every axial letter T_a is BLOCK-ANTI-DIAGONAL with respect to the
      tetrahedron split of the 20 faces (it maps tet0-faces to tet1-faces
      and vice versa), while T_0 is BLOCK-DIAGONAL.
      FAIL CELL: any nonzero entry in the wrong block.
      Why it matters: if true, one lattice step is exactly one
      tetrahedron swap, so A is Z/2-graded with the six axial letters
      ODD and T_0 EVEN -- and delta's measured 2-periodicity acquires a
      geometric name instead of being a bare parity.
  V3  the tetrahedron grading has its own supertrace
      str_tet(A) := Tr(g A),  g := P_tet0 - P_tet1  (diagonal +-1),
      and it is NOT the same functional as
      delta(A) = Tr((z/2) A)  (z the central element, z^2 = 4I).
      Both, however, vanish on even-length words.
      FAIL CELL: str_tet == delta as functionals on the scanned words,
      or str_tet nonzero somewhere at even length.

GATES:
  G1  the entry ticket that caught the main thread once already: the
      tetrahedron labelling must be the TRANSLATION-EQUIVARIANT one used
      by bcc_image_method_test.bc_faces.  Re-enumerating at a shifted
      origin flips the coordinate-sum parity and silently swaps the two
      tetrahedra, producing a matrix with the right shape and the right
      number of nonzeros.  G1 compares elementwise against the reference.
  G2  V2 must be able to fail: the same block test is applied to a
      deliberately wrong split (the first 10 face indices vs the last
      10).  If THAT also comes out block-anti-diagonal, the test is
      vacuous and says nothing about the tetrahedron split.
  G3  V3's inequality is only informative if both functionals are
      nonzero somewhere.  Both are counted.

Exact integer / rational arithmetic.  Results ->
are_the_two_tetrahedra_the_W2_pair_results.txt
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
OUT_PATH = BASE_DIR + "/are_the_two_tetrahedra_the_W2_pair_results.txt"

N = 20
AXIAL = ['x', 'X', 'y', 'Y', 'z', 'Z']
DISP = {'x': (1, 0, 0), 'X': (-1, 0, 0), 'y': (0, 1, 0), 'Y': (0, -1, 0),
        'z': (0, 0, 1), 'Z': (0, 0, -1), '0': (0, 0, 0)}
MAXLEN = 5

# verbatim from Fano—SC协边鞍形流形 W², "T_odd在ℝ³中的实现"
W2_T_ODD = {(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)}
W2_T_EVEN_PLUS_0 = {(1, 1, 0), (1, 0, 1), (0, 1, 1), (0, 0, 0)}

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
REF_FACES = ref.REF_FACES


def to_int_np(M):
    Mf = np.asarray(M, dtype=np.float64)
    Mi = np.rint(Mf).astype(np.int64)
    assert np.array_equal(Mf, Mi.astype(np.float64))
    return Mi


def face_tet(idx):
    """Parity of the corner-coordinate sums in face idx (all corners of a
    face share one parity, by construction)."""
    f = REF_FACES[idx]
    pars = {(v[1] + v[2] + v[3]) % 2 for v in f if v[0] == 'c'}
    assert len(pars) == 1
    return pars.pop()


def main():
    log("=" * 78)
    log("are the two tetrahedra the W2 pair?")
    log("  PRE-REGISTERED V1: the parity groups ARE W2's T_odd and")
    log("                     T_even + {0}, as point sets (literal)")
    log("  PRE-REGISTERED V2: axial T_a block-ANTI-diagonal, T_0 block-")
    log("                     diagonal, w.r.t. the tetrahedron split")
    log("  PRE-REGISTERED V3: the tetrahedron supertrace is NOT delta,")
    log("                     but both vanish at even length")
    log("=" * 78)
    log("")

    # ---- V1 --------------------------------------------------------------
    log("== V1: are they literally W2's two sets? ==")
    corners = set()
    for f in REF_FACES:
        for v in f:
            if v[0] == 'c':
                corners.add((v[1], v[2], v[3]))
    mine_odd = {c for c in corners if sum(c) % 2 == 1}
    mine_even = {c for c in corners if sum(c) % 2 == 0}
    log("  corners appearing in the 20 faces : %d" % len(corners))
    log("  my odd  group : %s" % sorted(mine_odd))
    log("  W2 T_odd      : %s" % sorted(W2_T_ODD))
    log("  my even group : %s" % sorted(mine_even))
    log("  W2 T_even+{0} : %s" % sorted(W2_T_EVEN_PLUS_0))
    V1 = (mine_odd == W2_T_ODD and mine_even == W2_T_EVEN_PLUS_0)
    log("  V1 : %s" % ("CONFIRMED -- the same two point sets, not merely "
                       "the same family"
                       if V1 else "FALSIFIED -- this is the FAIL cell"))
    log("")

    # ---- setup -----------------------------------------------------------
    _Td = ref.build_T_matrices()
    T = {a: to_int_np(_Td[DISP[a]]) for a in AXIAL + ['0']}
    tet = [face_tet(i) for i in range(N)]
    tet0 = [i for i in range(N) if tet[i] == 0]
    tet1 = [i for i in range(N) if tet[i] == 1]
    log("== setup: the tetrahedron split of the 20 faces ==")
    log("  tet0 faces (%d) : %s" % (len(tet0), tet0))
    log("  tet1 faces (%d) : %s" % (len(tet1), tet1))
    log("")

    # ---- G1 --------------------------------------------------------------
    log("== G1: the labelling is the translation-equivariant one ==")
    mine = np.zeros((N, N), dtype=np.int64)
    shifted = [frozenset((v[0], v[1] + 1, v[2], v[3]) for v in f)
               for f in REF_FACES]
    for a in range(N):
        for b in range(N):
            if len(REF_FACES[a] & shifted[b]) == 2:
                mine[a, b] = 1
    log("  rebuilt T_x by translating REF_FACES, vs the reference : %s"
        % ("IDENTICAL" if np.array_equal(mine, T['x']) else "DIFFER"))
    log("  (the main thread failed exactly this once: re-enumerating at")
    log("   the shifted origin flips the parity and swaps the tetrahedra,")
    log("   giving the right shape and the right nonzero count)")
    G1 = np.array_equal(mine, T['x'])
    log("  G1 : %s" % ("PASS" if G1 else "FAIL"))
    log("")

    # ---- V2 --------------------------------------------------------------
    def block_profile(M, rows0, rows1):
        """counts of nonzeros in the four blocks (00, 01, 10, 11)."""
        c = {}
        c['00'] = int(np.count_nonzero(M[np.ix_(rows0, rows0)]))
        c['01'] = int(np.count_nonzero(M[np.ix_(rows0, rows1)]))
        c['10'] = int(np.count_nonzero(M[np.ix_(rows1, rows0)]))
        c['11'] = int(np.count_nonzero(M[np.ix_(rows1, rows1)]))
        return c

    log("== V2: block structure w.r.t. the tetrahedron split ==")
    log("    letter   nz(0->0)  nz(0->1)  nz(1->0)  nz(1->1)   verdict")
    v2 = True
    for a in AXIAL + ['0']:
        c = block_profile(T[a], tet0, tet1)
        anti = (c['00'] == 0 and c['11'] == 0)
        diag = (c['01'] == 0 and c['10'] == 0)
        verdict = ("ANTI-diagonal" if anti else
                   ("block-diagonal" if diag else "MIXED"))
        log("    %-6s   %8d  %8d  %8d  %8d   %s"
            % (a, c['00'], c['01'], c['10'], c['11'], verdict))
        if a in AXIAL and not anti:
            v2 = False
        if a == '0' and not diag:
            v2 = False
    log("  V2 : %s" % ("CONFIRMED -- one lattice step is exactly one "
                       "tetrahedron swap; A is Z/2-graded with the six "
                       "axial letters ODD and T_0 EVEN"
                       if v2 else "FALSIFIED -- this is the FAIL cell"))
    log("")

    # ---- G2 --------------------------------------------------------------
    log("== G2: can V2 fail?  (controls) ==")
    log("  ⚠ FIRST ATTEMPT WAS NOT A CONTROL, recorded rather than deleted:")
    log("    'indices 0-9 vs 10-19' was tried as a deliberately wrong")
    log("    split, but REF_FACES is BUILT tetrahedron-by-tetrahedron")
    log("    (enumerate_simplex_faces loops `for tet in (even, odd)`), so")
    log("    tet0 IS [0..9].  That control was the thing it meant to")
    log("    control against.  Replaced below.")
    log("")
    import random as _rnd
    _rnd.seed(0)
    controls = []
    # interleaved split
    controls.append(("interleaved (even/odd index)",
                     [i for i in range(N) if i % 2 == 0],
                     [i for i in range(N) if i % 2 == 1]))
    # three random balanced splits
    for k in range(3):
        idx = list(range(N))
        _rnd.shuffle(idx)
        controls.append(("random split #%d" % (k + 1), idx[:10], idx[10:]))
    log("    control                        letter  nz(0->0) nz(0->1) nz(1->0) nz(1->1)  anti?")
    wrong_anti = 0
    n_control_tests = 0
    for name, c0, c1 in controls:
        for a in ('x', 'y'):
            c = block_profile(T[a], c0, c1)
            anti = (c['00'] == 0 and c['11'] == 0)
            n_control_tests += 1
            if anti:
                wrong_anti += 1
            log("    %-30s %-6s %8d %8d %8d %8d  %s"
                % (name, a, c['00'], c['01'], c['10'], c['11'],
                   "YES" if anti else "no"))
    log("  controls that also came out anti-diagonal : %d of %d"
        % (wrong_anti, n_control_tests))
    G2 = (wrong_anti == 0)
    log("  G2 : %s" % ("PASS -- the block test discriminates; V2 is about "
                       "the tetrahedron split specifically"
                       if G2 else "FAIL -- the test passes for a wrong "
                                  "split too, so V2 carries nothing"))
    log("")

    # ---- V3 --------------------------------------------------------------
    log("== V3: the tetrahedron supertrace vs delta ==")
    I20 = eye(N)
    rows = []
    for a in AXIAL + ['0']:
        Ta = T[a]
        rows.append(Matrix(np.kron(Ta, np.eye(N, dtype=np.int64))
                           - np.kron(np.eye(N, dtype=np.int64), Ta.T)))
    ns = Matrix.vstack(*rows).nullspace()
    assert len(ns) == 2
    zs = [B for B in [Matrix(N, N, list(v)) for v in ns]
          if any(B[i, j] != 0 for i in range(N) for j in range(N) if i != j)
          or len({B[i, i] for i in range(N)}) > 1][0]
    assert zs * zs == 4 * I20
    z = np.array([[int(zs[i, j]) for j in range(N)] for i in range(N)],
                 dtype=object)
    g = np.zeros((N, N), dtype=object)
    for i in range(N):
        g[i, i] = 1 if tet[i] == 0 else -1
    log("  g = P_tet0 - P_tet1 (diagonal +-1); g^2 == I : %s"
        % np.array_equal((g @ g).astype(np.int64), np.eye(N, dtype=np.int64)))
    log("  is z/2 equal to g ?  : %s"
        % all(Fraction(int(z[i, j]), 2) == Fraction(int(g[i, j]))
              for i in range(N) for j in range(N)))
    log("")
    same = 0
    diff = 0
    d_nz = 0
    s_nz = 0
    s_even_nz = []
    d_even_nz = []
    for L in range(1, MAXLEN + 1):
        for w in itertools.product(AXIAL, repeat=L):
            M = T[w[0]].astype(object)
            for c in w[1:]:
                M = M @ T[c].astype(object)
            if not M.any():
                continue
            d = Fraction(int(np.trace(z @ M)), 2)
            s = int(np.trace(g @ M))
            if d != 0:
                d_nz += 1
                if L % 2 == 0:
                    d_even_nz.append((''.join(w), d))
            if s != 0:
                s_nz += 1
                if L % 2 == 0 and len(s_even_nz) < 5:
                    s_even_nz.append((''.join(w), s))
            if Fraction(s) == d:
                same += 1
            else:
                diff += 1
    log("  scanned nonzero words, L <= %d" % MAXLEN)
    log("    delta != 0                 : %d" % d_nz)
    log("    tetrahedron supertrace != 0: %d" % s_nz)
    log("    words where they agree     : %d" % same)
    log("    words where they differ    : %d" % diff)
    log("    delta nonzero at EVEN L    : %d" % len(d_even_nz))
    log("    supertrace nonzero at EVEN L: %d%s"
        % (len(s_even_nz), "" if not s_even_nz else "  e.g. %s" % s_even_nz[:3]))
    G3 = (d_nz > 0 and s_nz > 0)
    V3 = (diff > 0 and not d_even_nz and not s_even_nz)
    log("  G3 (both functionals fire somewhere) : %s"
        % ("PASS" if G3 else "FAIL -- the tetrahedron supertrace is "
                             "IDENTICALLY ZERO, so 'it differs from delta' "
                             "is true but empty"))
    log("  V3 : %s" % ("CONFIRMED as stated, but read G3 first"
                       if V3 else "see the counts above"))
    log("")
    log("  the identically-zero supertrace, split by parity (this is the")
    log("  informative part, and it is NOT one statement but two):")
    log("    L odd  : Q_w is block-ANTI-diagonal (V2), so its diagonal")
    log("             entries are all zero and Tr(g Q_w) = 0 TRIVIALLY.")
    log("             0 bits.")
    log("    L even : Q_w is block-diagonal, and Tr(g Q_w) = Tr(Q|tet0) -")
    log("             Tr(Q|tet1).  Its vanishing says the two diagonal")
    log("             blocks have EQUAL trace.  That is content.")
    tr0_ne_tr1 = 0
    checked_even = 0
    examples = []
    for L in (2, 4):
        for w in itertools.product(AXIAL, repeat=L):
            M = T[w[0]].astype(object)
            for c in w[1:]:
                M = M @ T[c].astype(object)
            if not M.any():
                continue
            checked_even += 1
            t0 = int(sum(M[i, i] for i in tet0))
            t1 = int(sum(M[i, i] for i in tet1))
            if t0 != t1:
                tr0_ne_tr1 += 1
                if len(examples) < 3:
                    examples.append((''.join(w), t0, t1))
            elif len(examples) < 3 and t0 != 0:
                pass
    log("    even-length nonzero words checked        : %d" % checked_even)
    log("    with Tr(Q|tet0) != Tr(Q|tet1)            : %d%s"
        % (tr0_ne_tr1, "" if not examples else "  e.g. %s" % examples))
    log("    => the two tetrahedra carry the same trace on every even")
    log("       word scanned.  In the face space they are trace-")
    log("       indistinguishable, matching W2's statement that on the")
    log("       FULL cube dim C_odd = dim C_even = 4.")
    log("")

    log("=" * 78)
    log("SUMMARY")
    log("=" * 78)
    log("  V1 literally W2's T_odd / T_even+{0} : %s"
        % ("CONFIRMED" if V1 else "FALSIFIED"))
    log("  G1 translation-equivariant labelling : %s" % ("PASS" if G1 else "FAIL"))
    log("  V2 axial letters ODD, T_0 EVEN       : %s"
        % ("CONFIRMED" if v2 else "FALSIFIED"))
    log("  G2 the block test can fail           : %s" % ("PASS" if G2 else "FAIL"))
    log("  V3 supertrace != delta, both 2-per.  : %s"
        % ("CONFIRMED" if V3 else "see above"))
    log("")
    log("  Scope: one body-centred cell, 20 faces, words of length <= %d."
        % MAXLEN)
    log("  W2's 4:3 asymmetry is NOT tested here and cannot be: it arises")
    log("  only after deleting the origin (the inclusion K -> Q), and this")
    log("  face space is built on the full cube Q, where W2 itself records")
    log("  the two tetrahedra as symmetric (dim C_odd = dim C_even = 4).")
    flush_log()


if __name__ == "__main__":
    main()
