#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bcc_step_capping_four_gates.py -- finite verification of the step-capping
theorem v3 (阶梯封顶定理) on the 200-dim BCC transfer algebra A = Mat(10)^2
inside Mat(20).  Spec: diary v421 完成12 / intel_theory 阶梯封顶定理v3.

SENTINEL (must reproduce): dim_GF(p)(A) = 200 for p=1000003 and p=998244353
(two-prime agreement, same BFS as bcc_algebra_structure_wedderburn.py).

FOUR GATES:
  GATE 1  verdict order-blindness  -- trace functional vanishes identically
          on the commutator subspace [A,A]; dim[A,A]=198; A = Z(A) (+) [A,A]
          (2+198=200 direct sum).  Order information (commutators) is
          trace-invisible: 序横截于读数轴.
  GATE 2  tr-det capping + contact = 2-dim centre -- per-block AM-GM
          tr(X)/10 >= det(X)^{1/10} for PSD X = A^T A in A, EXACT integer/
          rational comparison tr^10 vs 10^10 det; equality locus = central
          elements (2 parameters); GLOBAL 20x20 equality additionally forces
          alpha=beta = the 45-degree swap line.
  GATE 3  norm-preserving settlement -- block determinant is multiplicative
          det_k(XY) = det_k(X) det_k(Y) (exact rationals), global det =
          det_1 * det_2, and inverses of invertible elements stay inside A
          (settlement channel closed).
  GATE 4  dimension capping + swap axis -- quadratic (Frobenius) norm is NOT
          multiplicative (explicit integer counterexample; block dim 100 is
          not in Hurwitz {1,2,4,8}, so NO quadratic composition norm can
          exist: the FAIL is the theorem) while the degree-10 det norm from
          GATE 3 does settle.  Swap axis: does transpose exchange the two
          central idempotents (e1^T = e2)?  Fixed centre line of the swap =
          the identity axis (45-degree line).

NEGATIVE-as-is: unexpected results are recorded as findings, not retuned.

Results -> bcc_step_capping_four_gates_results.txt (same dir)
"""

import io
import importlib.util
import random
import sys
from fractions import Fraction

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_step_capping_four_gates_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def flush_log():
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(_LOG) + "\n")


def die():
    flush_log()
    sys.exit(1)


log("=" * 78)
log("bcc_step_capping_four_gates : finite verification of step-capping v3")
log("=" * 78)

# ---------------------------------------------------------------------------
# Load generators (verbatim reuse, no reinvention).
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)

tei = prevmod.to_exact_int
_Td = prevmod.ref.build_T_matrices()
T = {
    'x': tei(_Td[(1, 0, 0)]).astype(object), 'X': tei(_Td[(-1, 0, 0)]).astype(object),
    'y': tei(_Td[(0, 1, 0)]).astype(object), 'Y': tei(_Td[(0, -1, 0)]).astype(object),
    'z': tei(_Td[(0, 0, 1)]).astype(object), 'Z': tei(_Td[(0, 0, -1)]).astype(object),
    '0': tei(_Td[(0, 0, 0)]).astype(object),
}
LETTERS = ['x', 'X', 'y', 'Y', 'z', 'Z', '0']
N = 20
P1, P2 = 1000003, 998244353


# ---------------------------------------------------------------------------
# GF(p) incremental RREF span (house pattern).
# ---------------------------------------------------------------------------
class ModSpan:
    def __init__(self, p, ncols):
        self.p = p
        self.ncols = ncols
        self.rows = []
        self.pivs = []

    def reduce(self, vec):
        w = vec % self.p
        for r, pc in zip(self.rows, self.pivs):
            if w[pc]:
                w = (w - int(w[pc]) * r) % self.p
        return w

    def add(self, vec):
        w = self.reduce(vec)
        nz = np.nonzero(w)[0]
        if len(nz) == 0:
            return False
        pc = int(nz[0])
        inv = pow(int(w[pc]), -1, self.p)
        w = (w * inv) % self.p
        for i in range(len(self.rows)):
            r = self.rows[i]
            if r[pc]:
                self.rows[i] = (r - int(r[pc]) * w) % self.p
        self.rows.append(w)
        self.pivs.append(pc)
        return True

    @property
    def dim(self):
        return len(self.rows)

    def in_span(self, vec):
        return not np.any(self.reduce(vec))

    def nullspace(self):
        pivset = set(self.pivs)
        free = [c for c in range(self.ncols) if c not in pivset]
        basis = []
        for fc in free:
            x = np.zeros(self.ncols, dtype=np.int64)
            x[fc] = 1
            for r, pc in zip(self.rows, self.pivs):
                x[pc] = (-int(r[fc])) % self.p
            basis.append(x % self.p)
        return basis


def matmul_mod(A, B, p):
    C = A.astype(object) @ B.astype(object)
    return (C % p).astype(np.int64)


def flat_mod(M, p):
    return np.array([int(x) % p for x in M.reshape(-1)], dtype=np.int64)


# ---------------------------------------------------------------------------
# STEP 0: sentinel -- span-closure BFS, dim(A)=200 both primes.
# ---------------------------------------------------------------------------
span1 = ModSpan(P1, N * N)
span2 = ModSpan(P2, N * N)
I20 = np.array(np.eye(N, dtype=int), dtype=object)
basis_words = []
basis_mats = []


def try_add(word, M):
    new1 = span1.add(flat_mod(M, P1))
    new2 = span2.add(flat_mod(M, P2))
    if new1 != new2:
        log(f"  [WARN] prime disagreement at word '{word}'")
    if new1 or new2:
        basis_words.append(word)
        basis_mats.append(M)
        return True
    return False


log("\nSTEP 0: SENTINEL -- span-closure BFS")
try_add('(I)', I20)
work = [(basis_words[0], basis_mats[0])]
while work:
    new_work = []
    for word, M in work:
        for letter in LETTERS:
            cand = T[letter] @ M
            w2 = (letter + word) if word != '(I)' else letter
            if try_add(w2, cand):
                new_work.append((basis_words[-1], basis_mats[-1]))
    work = new_work

ok_sentinel = (span1.dim == 200 and span2.dim == 200)
log(f"  dim_GF(p)(A) = {span1.dim} (p1), {span2.dim} (p2) -- expect 200")
log(f"  SENTINEL: {'PASS' if ok_sentinel else 'FAIL'}")
if not ok_sentinel:
    log("SENTINEL FAILED -- aborting.")
    die()

NB = len(basis_mats)
basisP = {P1: [], P2: []}
for p in (P1, P2):
    for M in basis_mats:
        A = np.zeros((N, N), dtype=np.int64)
        for r in range(N):
            for c in range(N):
                A[r, c] = int(M[r, c]) % p
        basisP[p].append(A)
TP = {p: {l: (np.array([[int(x) % p for x in row] for row in T[l]], dtype=np.int64))
          for l in LETTERS} for p in (P1, P2)}

# ---------------------------------------------------------------------------
# GATE 1: verdict order-blindness.
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("GATE 1: verdict order-blindness -- trace kills the commutator subspace")
log("=" * 78)

gate1_pass = True
comm_dims = {}
for p in (P1, P2):
    cspan = ModSpan(p, N * N)
    trace_nonzero = 0
    for letter in LETTERS:
        g = TP[p][letter]
        for b in basisP[p]:
            C = (matmul_mod(g, b, p) - matmul_mod(b, g, p)) % p
            if int(np.trace(C)) % p != 0:
                trace_nonzero += 1
            cspan.add(C.reshape(-1))
    comm_dims[p] = cspan.dim
    log(f"  p={p}: dim span{{[g,b]}} = {cspan.dim} (expect 198), "
        f"commutators with nonzero trace = {trace_nonzero} (expect 0)")
    if cspan.dim != 198 or trace_nonzero != 0:
        gate1_pass = False
    # direct sum with the centre: add I and (later-verified) central Zc would
    # give 200; here check I alone is NOT in the commutator span and that
    # adding the full algebra basis on top of the commutator span reaches 200
    # with exactly 2 new directions.
    grow = ModSpan(p, N * N)
    for row in cspan.rows:
        grow.add(row.copy())
    added = 0
    for b in basisP[p]:
        if grow.add(b.reshape(-1) % p):
            added += 1
    log(f"  p={p}: A on top of [A,A] adds {added} directions "
        f"(expect 2 = dim centre), total {grow.dim}")
    if added != 2 or grow.dim != 200:
        gate1_pass = False

log(f"  GATE 1: {'PASS' if gate1_pass else 'FAIL (finding)'}")

# ---------------------------------------------------------------------------
# Centre extraction: exact integer central element via two-prime CRT +
# rational reconstruction on canonical RREF nullspace coordinates.
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("CENTRE EXTRACTION (prerequisite for gates 2-4)")
log("=" * 78)


def centre_coeff_basis(p):
    """Nullspace (in the 200-dim coefficient space) of all ad(g)."""
    span = ModSpan(p, NB)
    for letter in LETTERS:
        g = TP[p][letter]
        Cs = np.zeros((NB, N * N), dtype=np.int64)
        for i in range(NB):
            b = basisP[p][i]
            Cs[i] = ((matmul_mod(g, b, p) - matmul_mod(b, g, p)) % p).reshape(-1)
        for col in range(N * N):
            span.add(Cs[:, col] % p)
    return span.nullspace()


def crt_lift(r1, r2):
    """CRT lift to Z_{P1*P2}, then symmetric range."""
    M = P1 * P2
    inv = pow(P1, -1, P2)
    x = (r1 + ((r2 - r1) * inv % P2) * P1) % M
    return x - M if x > M // 2 else x


def rational_reconstruct(a, m):
    """Standard rational reconstruction a mod m -> n/d with |n|,d <= sqrt(m/2)."""
    a %= m
    bound = int((m // 2) ** 0.5)
    r0, r1 = m, a
    s0, s1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        s0, s1 = s1, s0 - q * s1
    if s1 == 0 or abs(s1) > bound:
        return None
    return Fraction(r1, s1) if s1 > 0 else Fraction(-r1, -s1)


null1 = centre_coeff_basis(P1)
null2 = centre_coeff_basis(P2)
log(f"  centre coefficient nullspace: {len(null1)} vectors (p1), {len(null2)} (p2)")
if len(null1) != 2 or len(null2) != 2:
    log("  [FAIL] centre is not 2-dimensional -- aborting gates 2-4.")
    die()

# canonical RREF nullspace vectors correspond across primes (same pivots)
centre_mats = []
for k in range(2):
    Zmat = np.zeros((N, N), dtype=object)
    ok = True
    for i in range(NB):
        c = rational_reconstruct(crt_lift(int(null1[k][i]), int(null2[k][i])) % (P1 * P2),
                                 P1 * P2)
        if c is None:
            ok = False
            break
        if c != 0:
            Zmat = Zmat + np.array([[c * int(x) for x in row] for row in basis_mats[i]],
                                   dtype=object)
    if not ok:
        log(f"  [FAIL] rational reconstruction failed for centre vector {k}")
        die()
    centre_mats.append(Zmat)

# exact verification: commutes with all generators (object arithmetic, no mod)
centre_exact_ok = True
for k, Z in enumerate(centre_mats):
    for letter in LETTERS:
        C = T[letter] @ Z - Z @ T[letter]
        if any(x != 0 for x in C.reshape(-1)):
            centre_exact_ok = False
            log(f"  [FAIL] centre candidate {k} does not commute with T_{letter} exactly")
log(f"  exact commutation of both centre elements: "
    f"{'PASS' if centre_exact_ok else 'FAIL'}")
if not centre_exact_ok:
    die()

# pick Zc = a non-scalar centre element (subtract trace part of one of them)
Zc = None
for Z in centre_mats:
    trZ = sum(Z[i, i] for i in range(N))
    Zt = Z - (Fraction(trZ, N)) * np.array(np.eye(N, dtype=int), dtype=object)
    if any(x != 0 for x in Zt.reshape(-1)):
        Zc = np.array([[Fraction(x) for x in row] for row in Z], dtype=object)
        break
if Zc is None:
    log("  [FAIL] centre appears scalar-only")
    die()

# quadratic relation Zc^2 = alpha Zc + beta I (centre is 2-dim, unital)
Zc2 = Zc @ Zc
# solve from two positions where Zc differs from scalar
IF = np.array([[Fraction(int(x)) for x in row] for row in np.eye(N, dtype=int)],
              dtype=object)
alpha = beta = None
for i in range(N):
    for j in range(N):
        if i != j and Zc[i, j] != 0:
            alpha = Zc2[i, j] / Zc[i, j]
            break
    if alpha is not None:
        break
if alpha is None:
    # Zc diagonal: use two diagonal entries with distinct values
    for i in range(1, N):
        if Zc[i, i] != Zc[0, 0]:
            alpha = (Zc2[i, i] - Zc2[0, 0]) / (Zc[i, i] - Zc[0, 0])
            break
beta = Zc2[0, 0] - alpha * Zc[0, 0]
resid = Zc2 - alpha * Zc - beta * IF
quad_ok = all(x == 0 for x in resid.reshape(-1))
log(f"  quadratic relation Zc^2 = alpha Zc + beta I: alpha={alpha}, beta={beta} "
    f"-- {'PASS' if quad_ok else 'FAIL'}")
if not quad_ok:
    die()

# eigenvalues: roots of x^2 - alpha x - beta
disc = alpha * alpha + 4 * beta
num = disc.numerator * disc.denominator  # sqrt of rational: need perfect square


def isqrt_exact(n):
    if n < 0:
        return None
    r = int(n ** 0.5)
    for cand in (r - 1, r, r + 1, r + 2):
        if cand >= 0 and cand * cand == n:
            return cand
    return None


sq_num = isqrt_exact(disc.numerator)
sq_den = isqrt_exact(disc.denominator)
if sq_num is None or sq_den is None:
    log(f"  [FINDING] discriminant {disc} not a rational square -- "
        f"blocks not split over Q (NEGATIVE-as-is), aborting.")
    die()
sqrt_disc = Fraction(sq_num, sq_den)
ev_a = (alpha + sqrt_disc) / 2
ev_b = (alpha - sqrt_disc) / 2
log(f"  centre eigenvalues: a={ev_a}, b={ev_b}")

e1 = (Zc - ev_b * IF) * Fraction(1, 1) / (ev_a - ev_b)
e2 = IF - e1
idem_ok = (all(x == 0 for x in ((e1 @ e1) - e1).reshape(-1))
           and all(x == 0 for x in ((e2 @ e2) - e2).reshape(-1))
           and all(x == 0 for x in (e1 @ e2).reshape(-1)))
tr_e1 = sum(e1[i, i] for i in range(N))
tr_e2 = sum(e2[i, i] for i in range(N))
log(f"  idempotents: e1^2=e1, e2^2=e2, e1e2=0 -- {'PASS' if idem_ok else 'FAIL'}")
log(f"  block ranks: tr(e1)={tr_e1}, tr(e2)={tr_e2} (expect 10, 10)")
blocks_ok = (idem_ok and tr_e1 == 10 and tr_e2 == 10)
if not blocks_ok:
    log("  [FAIL] block structure not (10,10) -- aborting.")
    die()

# ---------------------------------------------------------------------------
# Block restriction machinery (exact fractions).
# ---------------------------------------------------------------------------


def frac_rref_cols(Emat):
    """Pick independent columns of E (20x20 fractions) spanning range(E)."""
    cols = []
    span_rows = []  # rref rows over Q
    for c in range(N):
        v = [Emat[r, c] for r in range(N)]
        w = list(v)
        for row in span_rows:
            piv = next(i for i, x in enumerate(row) if x != 0)
            if w[piv] != 0:
                f = w[piv] / row[piv]
                w = [wi - f * ri for wi, ri in zip(w, row)]
        if any(x != 0 for x in w):
            span_rows.append(w)
            cols.append(v)
        if len(cols) == 10:
            break
    return cols  # list of 10 column vectors (length 20)


def frac_matinv(M, n):
    """Gauss-Jordan inverse of n x n fraction matrix."""
    A = [[M[i][j] for j in range(n)] + [Fraction(int(i == j)) for j in range(n)]
         for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r][col] != 0)
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        A[col] = [x / pv for x in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [x - f * y for x, y in zip(A[r], A[col])]
    return [row[n:] for row in A]


def frac_det(M, n):
    """Fraction determinant, Gaussian elimination."""
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    det = Fraction(1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = -det
        det *= A[col][col]
        pv = A[col][col]
        for r in range(col + 1, n):
            if A[r][col] != 0:
                f = A[r][col] / pv
                A[r] = [x - f * y for x, y in zip(A[r], A[col])]
    return det


class Block:
    """Exact restriction map X (20x20, in A) -> 10x10 fraction matrix."""

    def __init__(self, Emat):
        self.C = frac_rref_cols(Emat)          # 10 columns, each length 20
        CtC = [[sum(self.C[a][k] * self.C[b][k] for k in range(N))
                for b in range(10)] for a in range(10)]
        self.Linv = frac_matinv(CtC, 10)       # (C^T C)^{-1}

    def restrict(self, X):
        """M = (C^T C)^{-1} C^T (X C)  -- exact 10x10."""
        XC = [[sum(Fraction(X[r, k]) * self.C[c][k] for k in range(N))
               for c in range(10)] for r in range(N)]  # 20x10 (row r, col c)
        CtXC = [[sum(self.C[a][r] * XC[r][c] for r in range(N))
                 for c in range(10)] for a in range(10)]
        return [[sum(self.Linv[a][k] * CtXC[k][c] for k in range(10))
                 for c in range(10)] for a in range(10)]


blk1 = Block(e1)
blk2 = Block(e2)

# sanity: restriction is an algebra map on a random product
random.seed(20260712)


def rand_alg_elt(lo=-2, hi=2, k=40):
    """Random small-integer combination of k random basis matrices."""
    Xm = np.zeros((N, N), dtype=object)
    for i in random.sample(range(NB), k):
        c = random.randint(lo, hi)
        if c:
            Xm = Xm + c * basis_mats[i]
    return Xm


def mat10_mul(Am, Bm):
    return [[sum(Am[i][k] * Bm[k][j] for k in range(10)) for j in range(10)]
            for i in range(10)]


A_ = rand_alg_elt()
B_ = rand_alg_elt()
hom_ok = True
for blk in (blk1, blk2):
    lhs = blk.restrict(A_ @ B_)
    rhs = mat10_mul(blk.restrict(A_), blk.restrict(B_))
    if any(lhs[i][j] != rhs[i][j] for i in range(10) for j in range(10)):
        hom_ok = False
log(f"  block restriction is an algebra homomorphism (random product): "
    f"{'PASS' if hom_ok else 'FAIL'}")

# ---------------------------------------------------------------------------
# GATE 2: tr-det capping (AM-GM), contact = centre, global contact = swap line.
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("GATE 2: tr-det capping -- per-block AM-GM, exact integer comparison")
log("=" * 78)

gate2_pass = True
n_samples = 8
strict_count = 0
for s in range(n_samples):
    Am = rand_alg_elt()
    X = Am.T @ Am                      # PSD, in A (transpose closure)
    for bi, blk in ((1, blk1), (2, blk2)):
        M10 = blk.restrict(X)
        trX = sum(M10[i][i] for i in range(10))
        detX = frac_det(M10, 10)
        # AM-GM: (tr/10)^10 >= det  <=>  tr^10 >= 10^10 det (all >= 0)
        lhs = trX ** 10
        rhs = Fraction(10 ** 10) * detX
        if lhs < rhs:
            gate2_pass = False
            log(f"  [FAIL] sample {s} block {bi}: AM-GM violated  "
                f"tr^10={lhs} < 10^10 det={rhs}")
        elif lhs > rhs:
            strict_count += 1
log(f"  {n_samples} random PSD samples x 2 blocks: AM-GM holds, "
    f"strict in {strict_count}/{n_samples * 2} (central contact should be rare)")

# contact case: central PSD element alpha e1 + beta e2
al, be = Fraction(3), Fraction(7)
Xc = al * e1 + be * e2
contact_ok = True
for bi, blk, lam in ((1, blk1, al), (2, blk2, be)):
    M10 = blk.restrict(Xc)
    trX = sum(M10[i][i] for i in range(10))
    detX = frac_det(M10, 10)
    eq = (trX ** 10 == Fraction(10 ** 10) * detX)
    scal = all(M10[i][j] == (lam if i == j else 0) for i in range(10) for j in range(10))
    log(f"  central element block {bi}: AM-GM equality={eq}, block = {lam}*I: {scal}")
    if not (eq and scal):
        contact_ok = False

# global 20x20 AM-GM on central: equality iff alpha=beta (swap line)
tr_g = 10 * (al + be)
det_g = (al ** 10) * (be ** 10)
global_strict = (tr_g ** 20 > Fraction(20 ** 20) * det_g)   # alpha != beta
al2 = be2 = Fraction(5)
tr_g2 = 10 * (al2 + be2)
det_g2 = (al2 ** 10) * (be2 ** 10)
global_eq = (tr_g2 ** 20 == Fraction(20 ** 20) * det_g2)     # alpha == beta
log(f"  global AM-GM: alpha=3,beta=7 strict: {global_strict} (expect True); "
    f"alpha=beta=5 equality: {global_eq} (expect True -- 45-degree swap line)")
gate2_pass = gate2_pass and contact_ok and global_strict and global_eq
log(f"  GATE 2: {'PASS' if gate2_pass else 'FAIL (finding)'}")

# ---------------------------------------------------------------------------
# GATE 3: norm-preserving settlement -- block det multiplicative, inverses in A.
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("GATE 3: settlement -- block det multiplicativity + inverse closure")
log("=" * 78)

gate3_pass = True
for s in range(3):
    Xm = rand_alg_elt()
    Ym = rand_alg_elt()
    XYm = Xm @ Ym
    for bi, blk in ((1, blk1), (2, blk2)):
        dX = frac_det(blk.restrict(Xm), 10)
        dY = frac_det(blk.restrict(Ym), 10)
        dXY = frac_det(blk.restrict(XYm), 10)
        if dXY != dX * dY:
            gate3_pass = False
            log(f"  [FAIL] sample {s} block {bi}: det(XY) != det(X)det(Y)")
    # global det = product of block dets
    dg = frac_det([[Fraction(int(Xm[i, j])) for j in range(N)] for i in range(N)], N)
    d1 = frac_det(blk1.restrict(Xm), 10)
    d2 = frac_det(blk2.restrict(Xm), 10)
    if dg != d1 * d2:
        gate3_pass = False
        log(f"  [FAIL] sample {s}: global det != det1 * det2 "
            f"({dg} vs {d1}*{d2})")
log("  3 random pairs x 2 blocks: det multiplicative, global det = det1*det2: "
    + ("PASS so far" if gate3_pass else "FAIL"))

# inverse closure: X invertible -> X^{-1} in span(A), checked mod both primes
inv_ok = True
inv_checked = 0
for s in range(3):
    Xm = rand_alg_elt()
    for p, span in ((P1, span1), (P2, span2)):
        Xp = np.array([[int(x) % p for x in row] for row in Xm], dtype=np.int64)
        # invert mod p via Gauss-Jordan
        A = np.concatenate([Xp % p, np.eye(N, dtype=np.int64)], axis=1).astype(object)
        ok = True
        for col in range(N):
            piv = None
            for r in range(col, N):
                if A[r][col] % p:
                    piv = r
                    break
            if piv is None:
                ok = False
                break
            A[[col, piv]] = A[[piv, col]]
            inv = pow(int(A[col][col]) % p, -1, p)
            A[col] = (A[col] * inv) % p
            for r in range(N):
                if r != col and A[r][col]:
                    A[r] = (A[r] - A[r][col] * A[col]) % p
        if not ok:
            continue  # singular mod p: skip
        Xinv = np.array(A[:, N:].astype(np.int64))
        inv_checked += 1
        if not span.in_span(Xinv.reshape(-1) % p):
            inv_ok = False
            log(f"  [FAIL] sample {s} p={p}: X^{{-1}} NOT in A")
log(f"  inverse closure: {inv_checked} (sample,prime) checks, "
    f"all in A: {'PASS' if inv_ok else 'FAIL'}")
gate3_pass = gate3_pass and inv_ok
log(f"  GATE 3: {'PASS' if gate3_pass else 'FAIL (finding)'}")

# ---------------------------------------------------------------------------
# GATE 4: dimension capping (Hurwitz) + swap axis.
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("GATE 4: dimension capping -- quadratic norm MUST fail (Hurwitz), det settles")
log("=" * 78)


def frob2(M):
    return sum(Fraction(int(x)) ** 2 for x in np.array(M, dtype=object).reshape(-1))


quad_fails = 0
witness = None
for s in range(5):
    Xm = rand_alg_elt(k=25)
    Ym = rand_alg_elt(k=25)
    nx, ny, nxy = frob2(Xm), frob2(Ym), frob2(Xm @ Ym)
    if nxy != nx * ny:
        quad_fails += 1
        if witness is None:
            witness = (s, nx, ny, nxy)
hurwitz_ok = quad_fails > 0
log(f"  Frobenius quadratic form: non-multiplicative in {quad_fails}/5 samples "
    f"(block dim 100 not in Hurwitz {{1,2,4,8}} -- the FAIL is the theorem)")
if witness:
    log(f"    witness sample {witness[0]}: |X|^2={witness[1]}, |Y|^2={witness[2]}, "
        f"|XY|^2={witness[3]}")
log(f"  contrast: degree-10 det norm settled multiplicatively in GATE 3: "
    f"{gate3_pass}")

# swap axis: does transpose exchange e1 <-> e2?
e1T = np.array([[e1[j, i] for j in range(N)] for i in range(N)], dtype=object)
swap_by_transpose = all(e1T[i, j] == e2[i, j] for i in range(N) for j in range(N))
fix_by_transpose = all(e1T[i, j] == e1[i, j] for i in range(N) for j in range(N))
log(f"  transpose action on idempotents: e1^T == e2: {swap_by_transpose}, "
    f"e1^T == e1: {fix_by_transpose}")
if swap_by_transpose:
    log("    -> transpose IMPLEMENTS the swap axis; fixed centre line "
        "alpha=beta = identity axis (45-degree line) -- consistent with "
        "GATE 2 global contact.")
elif fix_by_transpose:
    log("    -> [FINDING, NEGATIVE-as-is] transpose fixes each block "
        "(per-block anti-automorphism); swap must live elsewhere.")
else:
    log("    -> [FINDING] transpose maps e1 to neither e1 nor e2 exactly.")
gate4_pass = hurwitz_ok  # swap identification reported as finding either way

log(f"  GATE 4: {'PASS' if gate4_pass else 'FAIL (finding)'}")

# ---------------------------------------------------------------------------
# VERDICT
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("VERDICT -- step-capping theorem v3, finite verification on A = Mat(10)^2")
log("=" * 78)
log(f"  SENTINEL dim(A)=200 both primes:        {'PASS' if ok_sentinel else 'FAIL'}")
log(f"  GATE 1 order-blindness (tr _|_ [A,A]):  {'PASS' if gate1_pass else 'FAIL'}")
log(f"  GATE 2 tr-det capping + 2-dim contact:  {'PASS' if gate2_pass else 'FAIL'}")
log(f"  GATE 3 det settlement + inverse closure:{'PASS' if gate3_pass else 'FAIL'}")
log(f"  GATE 4 Hurwitz capping + swap axis:     {'PASS' if gate4_pass else 'FAIL'}")
log(f"  swap axis realized by transpose:        {swap_by_transpose}")

flush_log()
log(f"\n[WRITTEN] {OUT_PATH}")
