"""The cyclic axis reads content in degrees where the Hochschild complex reads zero.

Scope.  Finite-dimensional unital associative algebras over Q.  Cyclic homology
computed from Connes' lambda-complex, which computes HC over a field of
characteristic zero.  Ranks are exact (Fractions), no floating point.

Context.  A web scout was asked to find, for each candidate 'second index on a
chain complex', a concrete separating instance: two objects whose chain-complex
reading agrees while the candidate's reading differs.  It confirmed the four
structural claims (the boundary is an alternating sum of face maps; Dold-Kan is
a categorical equivalence; that equivalence is not monoidal, the Eilenberg-Zilber
map being a right but not a left inverse to Alexander-Whitney; cyclic objects add
a Z/(n+1) action per degree and Connes' SBI sequence exists), and returned the
'concrete separating instance' column EMPTY for all six candidates, marking the
gap rather than filling it.

This run fills that column for the cyclic axis, using the simplest object there
is: the ground field.

Definitions used.  For an algebra A with basis, the cyclic bar module in degree n
is V_n = A^{tensor (n+1)}; the Hochschild boundary is

    b(a_0 .. a_n) = sum_{i=0}^{n-1} (-1)^i a_0 .. a_i a_{i+1} .. a_n
                    + (-1)^n a_n a_0 .. a_{n-1}

and the cyclic operator is t(a_0 .. a_n) = (-1)^n a_n a_0 .. a_{n-1}.  Connes'
complex is C^lambda_n = V_n / im(1 - t_n) with the induced b.

Rank bookkeeping for the quotient complex.  Since b(im(1-t_n)) is contained in
im(1-t_{n-1}), the induced map b-bar has

    rank(b-bar_n) = rank([ b_n | (1-t_{n-1}) ]) - rank(1 - t_{n-1})

so no explicit quotient basis is needed.

GATE G1 (control, must reproduce the textbook Hochschild reading).  For A = Q,
HH_0 must be Q and HH_n must vanish for n > 0.

GATE G2 (search).  For A = Q, HC_n for n = 0..8.  The arm can report the even/odd
pattern, some other pattern, or agreement with HH.

GATE G3 (control, must break).  If the routine reports HC = HH for A = Q, then it
is not seeing the cyclic operator at all and the run is void.

GATE G4 (search).  A second algebra, A = Q[x]/(x^2), run through the same reader,
to check that the routine responds to the input rather than printing a fixed
pattern.

GATE G5 (control, must break).  Connes' periodicity S must show up as
HC_n isomorphic to HC_{n-2} for A = Q once n >= 2; if the reported groups do not
have that shape the derivation from the SBI sequence is not what is being
measured.
"""

import itertools
from fractions import Fraction


def rank_q(cols, nrows):
    """Exact rank over Q.  cols: list of dicts {row: coeff}."""
    mat = [[Fraction(0)] * len(cols) for _ in range(nrows)]
    for j, c in enumerate(cols):
        for i, v in c.items():
            mat[i][j] += Fraction(v)
    r = 0
    ncols = len(cols)
    for c in range(ncols):
        piv = None
        for i in range(r, nrows):
            if mat[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][c]
        mat[r] = [x / pv for x in mat[r]]
        for i in range(nrows):
            if i != r and mat[i][c] != 0:
                f = mat[i][c]
                mat[i] = [a - f * b for a, b in zip(mat[i], mat[r])]
        r += 1
        if r == nrows:
            break
    return r


class Algebra(object):
    """Unital associative algebra over Q given by a structure table on a basis."""

    def __init__(self, name, dim, mult):
        self.name = name
        self.dim = dim
        self.mult = mult  # mult[(i,j)] = dict {k: coeff}

    def prod(self, i, j):
        return self.mult.get((i, j), {})


def basis(A, n):
    return list(itertools.product(range(A.dim), repeat=n + 1))


def b_map(A, n):
    """Columns of b : V_n -> V_{n-1}, as dicts into the index of basis(A, n-1)."""
    src = basis(A, n)
    tgt = {t: i for i, t in enumerate(basis(A, n - 1))}
    cols = []
    for a in src:
        col = {}
        for i in range(n):
            for k, c in A.prod(a[i], a[i + 1]).items():
                t = a[:i] + (k,) + a[i + 2:]
                col[tgt[t]] = col.get(tgt[t], 0) + ((-1) ** i) * c
        for k, c in A.prod(a[n], a[0]).items():
            t = (k,) + a[1:n]
            col[tgt[t]] = col.get(tgt[t], 0) + ((-1) ** n) * c
        cols.append({k: v for k, v in col.items() if v != 0})
    return cols, len(src), len(tgt)


def one_minus_t(A, n):
    """Columns of (1 - t) : V_n -> V_n."""
    bas = basis(A, n)
    ix = {t: i for i, t in enumerate(bas)}
    cols = []
    for a in bas:
        col = {ix[a]: 1}
        ta = (a[n],) + a[:n]
        s = (-1) ** n
        col[ix[ta]] = col.get(ix[ta], 0) - s
        cols.append({k: v for k, v in col.items() if v != 0})
    return cols, len(bas)


def hochschild(A, top):
    dims = {n: A.dim ** (n + 1) for n in range(top + 2)}
    rk = {}
    for n in range(1, top + 2):
        cols, ds, dt = b_map(A, n)
        rk[n] = rank_q(cols, dt)
    rk[0] = 0
    return [dims[n] - rk[n] - rk[n + 1] for n in range(top + 1)]


def cyclic(A, top):
    q = {}
    rW = {}
    for n in range(top + 2):
        cols, d = one_minus_t(A, n)
        rW[n] = rank_q(cols, d)
        q[n] = d - rW[n]
    rb = {0: 0}
    for n in range(1, top + 2):
        bc, ds, dt = b_map(A, n)
        wc, _ = one_minus_t(A, n - 1)
        rb[n] = rank_q(bc + wc, dt) - rW[n - 1]
    return [q[n] - rb[n] - rb[n + 1] for n in range(top + 1)], q, rb


def banner(t):
    print()
    print("-" * 74)
    print(t)
    print("-" * 74)


GROUND = Algebra("Q", 1, {(0, 0): {0: 1}})
# Q[x]/(x^2): basis 1, x
DUAL = Algebra("Q[x]/(x^2)", 2, {(0, 0): {0: 1}, (0, 1): {1: 1},
                                 (1, 0): {1: 1}, (1, 1): {}})

print("=" * 74)
print("THE CYCLIC AXIS READS WHERE THE CHAIN COMPLEX READS ZERO")
print("=" * 74)

TOP = 8

# ------------------------------------------------------------------ GATE G1
banner("GATE G1 (control): Hochschild homology of the ground field A = Q")

hh = hochschild(GROUND, TOP)
print("  HH_n(Q), n = 0..%d :" % TOP, hh)
G1 = hh[0] == 1 and all(v == 0 for v in hh[1:])
print("  textbook: HH_0 = Q, HH_n = 0 for n > 0  ->", G1)
print("G1:", "PASS" if G1 else "FAIL")

# ------------------------------------------------------------------ GATE G2
banner("GATE G2 (search): cyclic homology of the same object")

hc, qd, rbd = cyclic(GROUND, TOP)
print("  dim C^lambda_n     :", [qd[n] for n in range(TOP + 1)])
print("  rank b-bar_n       :", [rbd[n] for n in range(TOP + 1)])
print("  HC_n(Q), n = 0..%d :" % TOP, hc)
print()
print("  %-6s %-10s %-10s" % ("n", "HH_n(Q)", "HC_n(Q)"))
for n in range(TOP + 1):
    mark = "   <- cyclic reads, chain complex reads zero" if (hh[n] == 0 and hc[n] != 0) else ""
    print("  %-6d %-10d %-10d%s" % (n, hh[n], hc[n], mark))

# ------------------------------------------------------------------ GATE G3
banner("GATE G3 (control, must break): does the reader ever collapse HC onto HH?")

differ = [n for n in range(TOP + 1) if hh[n] != hc[n]]
print("  degrees where HH and HC differ:", differ)
G3 = len(differ) > 0
print("  reader is seeing the cyclic operator:", G3)
print("G3:", "PASS" if G3 else "FAIL")

# ------------------------------------------------------------------ GATE G4
banner("GATE G4 (search): a second algebra, to check the reader responds to input")

TOP2 = 5
hh2 = hochschild(DUAL, TOP2)
hc2, q2, rb2 = cyclic(DUAL, TOP2)
print("  A = %s" % DUAL.name)
print("  HH_n, n = 0..%d :" % TOP2, hh2)
print("  HC_n, n = 0..%d :" % TOP2, hc2)
G4 = (hh2 != hh[:TOP2 + 1]) or (hc2 != hc[:TOP2 + 1])
print("  readings differ from the ground field's:", G4)
print("G4:", "PASS" if G4 else "FAIL")

# ------------------------------------------------------------------ GATE G5
banner("GATE G5 (control): Connes periodicity S on the ground field")

per = all(hc[n] == hc[n - 2] for n in range(2, TOP + 1))
print("  HC_n = HC_{n-2} for every n >= 2 :", per)
print("  derivation this is meant to match: HH_n = 0 for n >= 1 makes")
print("  S : HC_n -> HC_{n-2} an isomorphism in Connes' SBI sequence,")
print("  with HC_0 = HH_0 = Q and HC_1 = 0.")
G5 = per and hc[0] == 1 and hc[1] == 0
print("G5:", "PASS" if G5 else "FAIL")

banner("SUMMARY")
for nm, v in (("G1", G1), ("G3", G3), ("G4", G4), ("G5", G5)):
    print("  %s: %s" % (nm, "PASS" if v else "FAIL"))
print()
print("  FILLED: the separating instance for the cyclic axis is the ground field.")
print("  HH_*(Q) = (1, 0, 0, 0, ...)   HC_*(Q) = %s" % str(hc))
