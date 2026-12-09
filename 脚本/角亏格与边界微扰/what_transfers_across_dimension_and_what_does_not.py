#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
what_transfers_across_dimension_and_what_does_not.py

Ninth in the series.  Independent re-derivation of two numbers a subagent
reported this session, plus the mechanism behind them.

Context.  The framework's B4 有序传递律 (Fano-SC协边流形与边界层析, 附录B)
states: an ordered layered system must carry the previous layer's content
forward intact, while per-dimension single-index extremal solutions fail
inclusion; the realised structure is selected by TRANSFERABILITY, not by
optimality (classical anchor: optimal packings do not nest, A_2 not in
A_3).  That reframes "why does the bounce identity hold only at d=3" into
"then what DOES transfer".

Two candidate answers are on the table, both reported by a subagent and
NEITHER re-derived by the main thread until now:
  (i)  rank(T_a in dimension d) == F(d-1), the face count one dimension
       down, where F(d) = 2 * C(2^(d-1)+1, 3)  (2, 20, 168, 1360, ...).
  (ii) T T^T T = c T holds at d=3 (c=9) and fails at d=4, 5.

PRE-REGISTERED (written before the run):
  W1  rank(T_a^(d)) == F(d-1) for d = 3, 4, 5.
      FAIL CELL: any mismatch.  This is a re-derivation: the subagent
      reported 2, 20, 168 and the main thread checked only the ARITHMETIC
      of F(d-1), never the ranks themselves.
  W2  the bounce identity holds exactly when T_a T_a^T has a SINGLE
      distinct nonzero eigenvalue, i.e. when the minimal polynomial of
      T_a T_a^T is lambda(lambda - c).  Concretely:
        d=3 : minpoly degree 2, and (T T^T)^2 == 9 (T T^T)
        d>=4: minpoly degree > 2, and no c makes (T T^T)^2 == c (T T^T)
      FAIL CELL: d=3 needs degree > 2, or d>=4 comes out at degree 2.
  W3  the two are on opposite sides of B4: the rank relation transfers
      across d, the bounce identity does not.  W3 is a READING of W1 and
      W2, not a separate measurement, and is labelled as such.

GATES:
  G1  entry ticket: the generalised construction must reproduce d=3's
      T_a elementwise against the original bcc_image_method_test build.
      FAIL CELL: any element differs -- then nothing below is about the
      same object and the run stops.
  G2  the minimal-polynomial degree is computed over GF(p) for two
      primes.  Agreement is required; disagreement is reported, not
      averaged.  (Degree over GF(p) can only DROP relative to Q, so a
      degree > 2 mod p certifies degree > 2 over Q; a degree of 2 mod p
      does not by itself certify 2 over Q, and that asymmetry is stated
      wherever it matters.)
  G3  control for W2: the equivalence claimed is
      "single distinct nonzero eigenvalue <=> bounce identity".  Both
      sides are computed independently for every d -- the identity by
      exact integer matrix comparison, the eigenvalue count by the
      minimal polynomial -- so the two can disagree and be seen to.

Exact integer arithmetic for the identity; GF(p) for ranks and minimal
polynomials (two primes).  No floating point in any reported quantity.

Results -> what_transfers_across_dimension_and_what_does_not_results.txt
"""

import io
import importlib.util
import itertools
import sys
from math import comb

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
REF_PATH = BASE_DIR + "/bcc_image_method_test.py"
OUT_PATH = (BASE_DIR +
            "/what_transfers_across_dimension_and_what_does_not_results.txt")

PRIMES = [1000003, 998244353]
MAX_MINPOLY = 14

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


# ---------------------------------------------------------------------------
# the construction, generalised to dimension d by the SAME rule
# ---------------------------------------------------------------------------

def faces_of_cell(d, origin):
    """Same rule as bcc_image_method_test.enumerate_simplex_faces, in d
    dimensions: 2^d corners split by the parity of their coordinate sum
    into two sets; body centre added to each; all C(n,3) triangles taken."""
    bc = ('bc',) + tuple(origin)
    even, odd = [], []
    for delta in itertools.product((0, 1), repeat=d):
        c = tuple(origin[i] + delta[i] for i in range(d))
        (even if sum(c) % 2 == 0 else odd).append(('c',) + c)
    faces = []
    for group in (even, odd):
        pts = [bc] + group
        for combo in itertools.combinations(pts, 3):
            faces.append(frozenset(combo))
    return faces


def face_count(d):
    return 2 * comb(2 ** (d - 1) + 1, 3)


def translate_face(face, shift):
    out = []
    for v in face:
        out.append((v[0],) + tuple(v[1 + i] + shift[i] for i in range(len(shift))))
    return frozenset(out)


def transfer_block(d, shift):
    """T_shift: adjacency (share exactly 2 vertices) between cell 0's faces
    and cell `shift`'s faces.

    ⚠ The shifted cell's faces are the reference faces TRANSLATED, not
    re-enumerated at the shifted origin.  bcc_image_method_test.bc_faces
    is documented as a "translation-equivariant labeling" and does exactly
    this; re-enumerating instead flips the coordinate-sum parity and so
    SWAPS the two inscribed tetrahedra, giving a different (wrongly
    relabelled) matrix with the same number of nonzeros.  The entry
    ticket G1 caught that.
    """
    f0 = faces_of_cell(d, (0,) * d)
    f1 = [translate_face(f, shift) for f in f0]
    n, m = len(f0), len(f1)
    M = np.zeros((n, m), dtype=np.int64)
    # index vertices of f1 for a cheap intersection count
    for a in range(n):
        fa = f0[a]
        for b in range(m):
            if len(fa & f1[b]) == 2:
                M[a, b] = 1
    return M


# ---------------------------------------------------------------------------
# GF(p) helpers
# ---------------------------------------------------------------------------

def rank_mod(A, p):
    A = (A % p).astype(np.int64).copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.nonzero(A[r:, c])[0]
        if nz.size == 0:
            continue
        i = r + int(nz[0])
        if i != r:
            A[[r, i]] = A[[i, r]]
        inv = pow(int(A[r, c]), p - 2, p)
        A[r] = (A[r] * inv) % p
        col = A[r + 1:, c]
        nzr = np.nonzero(col)[0]
        if nzr.size:
            A[r + 1 + nzr] = (A[r + 1 + nzr] - np.outer(col[nzr], A[r])) % p
        r += 1
    return r


def minpoly_degree_mod(A, p, cap):
    """Smallest m such that I, A, ..., A^m are linearly dependent mod p."""
    n = A.shape[0]
    vecs = []
    basis = []   # list of (pivot, row)
    P = np.eye(n, dtype=np.int64)
    for m in range(cap + 1):
        v = (P.reshape(-1) % p).astype(np.int64)
        w = v.copy()
        for piv, row in basis:
            if w[piv]:
                w = (w - w[piv] * row) % p
        nz = np.nonzero(w)[0]
        if nz.size == 0:
            return m          # dependent at degree m
        piv = int(nz[0])
        inv = pow(int(w[piv]), p - 2, p)
        w = (w * inv) % p
        basis.append((piv, w))
        vecs.append(v)
        P = (P @ (A % p)) % p
    return None               # not found within cap


def main():
    log("=" * 78)
    log("what transfers across dimension, and what does not")
    log("  B4 有序传递律 reframes the question: not 'why only d=3' but")
    log("  'then what transfers'.")
    log("  PRE-REGISTERED W1: rank(T_a at d) == F(d-1), d = 3,4,5")
    log("  PRE-REGISTERED W2: bounce identity <=> T T^T has ONE distinct")
    log("                     nonzero eigenvalue (minpoly degree 2)")
    log("=" * 78)
    log("")

    # ---- G1 -------------------------------------------------------------
    log("== G1: entry ticket -- reproduce d=3 elementwise ==")
    orig = ref.build_T_matrices()
    mine = transfer_block(3, (1, 0, 0))
    theirs = np.rint(np.asarray(orig[(1, 0, 0)], dtype=np.float64)).astype(np.int64)
    same = np.array_equal(mine, theirs)
    log("  my T_(1,0,0) vs bcc_image_method_test's : %s" % ("IDENTICAL" if same else "DIFFER"))
    log("  shape %s , nonzeros %d" % (str(mine.shape), int(mine.sum())))
    if not same:
        log("  G1 FAIL -- the generalised construction is not the same object.")
        log("  Stopping: nothing below would be about the recorded T_a.")
        flush_log()
        return
    log("  G1 : PASS")
    log("")

    # ---- the scan -------------------------------------------------------
    log("== W1 / W2 : per dimension ==")
    log("    d   faces   F(d-1)   rank(T_a)   rank==F(d-1)   TTT=cT   c    minpoly deg")
    rows_out = []
    w1_ok = True
    w2_ok = True
    for d in (3, 4, 5):
        shift = tuple([1] + [0] * (d - 1))
        T = transfer_block(d, shift)
        nf = T.shape[0]
        assert nf == face_count(d), "face count mismatch at d=%d" % d
        ranks = {p: rank_mod(T, p) for p in PRIMES}
        rk = ranks[PRIMES[0]] if len(set(ranks.values())) == 1 else None
        fprev = face_count(d - 1)
        rank_ok = (rk is not None and rk == fprev)
        if not rank_ok:
            w1_ok = False

        # bounce identity, exact integers
        TTT = T @ T.T @ T
        nz = np.nonzero(T)
        c_val = None
        ident = False
        if nz[0].size:
            cand = TTT[nz][0] // T[nz][0] if T[nz][0] != 0 else None
            if cand is not None:
                ident = np.array_equal(TTT, int(cand) * T)
                if ident:
                    c_val = int(cand)

        # minimal polynomial degree of T T^T
        G = T @ T.T
        degs = {p: minpoly_degree_mod(G, p, MAX_MINPOLY) for p in PRIMES}
        deg = degs[PRIMES[0]] if len(set(degs.values())) == 1 else None

        # the claimed equivalence
        if ident and deg != 2:
            w2_ok = False
        if (not ident) and deg == 2:
            w2_ok = False

        log("    %d  %6d  %7d  %10s  %12s  %7s  %-4s %s"
            % (d, nf, fprev, rk if rk is not None else "PRIME-DISAGREE",
               rank_ok, ident, c_val if c_val is not None else "-",
               deg if deg is not None else "PRIME-DISAGREE"))
        rows_out.append((d, nf, fprev, rk, rank_ok, ident, c_val, deg, degs, ranks))
    log("")
    log("  W1 (rank == F(d-1) at d=3,4,5) : %s"
        % ("CONFIRMED -- independently re-derived, not taken from the "
           "subagent" if w1_ok else "FALSIFIED"))
    log("  W2 (bounce identity <=> minpoly degree 2) : %s"
        % ("CONFIRMED" if w2_ok else "FALSIFIED"))
    log("")

    # ---- G2 -------------------------------------------------------------
    log("== G2: two-prime agreement ==")
    for d, nf, fprev, rk, rank_ok, ident, c_val, deg, degs, ranks in rows_out:
        log("    d=%d  ranks %s   minpoly degrees %s"
            % (d, ranks, degs))
    log("  ⚠ degree over GF(p) can only DROP relative to Q.  A degree > 2")
    log("    mod p therefore CERTIFIES degree > 2 over Q (the d>=4 case).")
    log("    A degree of 2 mod p does not by itself certify 2 over Q -- but")
    log("    for d=3 the identity (T T^T)^2 == 9 (T T^T) is checked below")
    log("    in exact integers, which settles it without the modulus.")
    log("")

    # ---- G3 -------------------------------------------------------------
    log("== G3: the two sides of W2, computed independently ==")
    for d in (3, 4, 5):
        shift = tuple([1] + [0] * (d - 1))
        T = transfer_block(d, shift)
        G = T @ T.T
        nzG = np.nonzero(G)
        ok9 = False
        cg = None
        if nzG[0].size:
            cg = int(G[nzG][0])
            # is (T T^T)^2 == c (T T^T) for the candidate read off a
            # diagonal entry?  try the eigenvalue candidate instead:
            GG = G @ G
            # find c from any position where G != 0
            i, j = nzG[0][0], nzG[1][0]
            if G[i, j] != 0 and GG[i, j] % G[i, j] == 0:
                cc = GG[i, j] // G[i, j]
                ok9 = np.array_equal(GG, int(cc) * G)
                cg = int(cc)
            else:
                cg = None
        log("    d=%d : (T T^T)^2 == c (T T^T) exactly : %-5s  c = %s"
            % (d, ok9, cg if ok9 else "-"))
    log("  (this is the eigenvalue side; the TTT=cT column above is the")
    log("   identity side.  They are computed from different products.)")
    log("")

    log("=" * 78)
    log("SUMMARY")
    log("=" * 78)
    log("  G1 d=3 reproduced elementwise      : PASS")
    log("  W1 rank(T_a at d) == F(d-1)        : %s"
        % ("CONFIRMED" if w1_ok else "FALSIFIED"))
    log("  W2 bounce identity <=> minpoly 2   : %s"
        % ("CONFIRMED" if w2_ok else "FALSIFIED"))
    log("")
    log("  W3 (a READING of W1 and W2, not a measurement): the rank")
    log("  relation TRANSFERS across d; the bounce identity does not.")
    log("  B4 有序传递律 says the realised structure is selected by")
    log("  transferability rather than by optimality, and the bounce")
    log("  identity is precisely the degenerate/extremal case (all nonzero")
    log("  singular values equal).  Whether that makes this a B4 instance")
    log("  is a judgement for the main document, not a reading here.")
    log("")
    log("  Scope: the transfer block T_a for one axial shift, dimensions")
    log("  3, 4, 5.  d=6 would have F(6)=10912 faces; not attempted.")
    log("  Inter-axis symmetry for d>3 is NOT verified: only the shift")
    log("  (1,0,...,0) is built.")
    flush_log()


if __name__ == "__main__":
    main()
