"""What a thick interface buys, read on a gauge that survives d^2 != 0.

Scope.  F2 coefficients.  Finite-dimensional nilpotent operators.

Context.  '互洽（二） §1b.27' prices the two interface constructions:
    THICK = F2[x]/(x^N),            d = multiplication by x
    WIDE  = F2[x_1..x_j]/(x_i^2),   d = multiplication by sigma = sum_i x_i
and records that for N >= 3 the containment im d subset ker d fails, so ker/im
is not a quotient and 'the chain complex, cobordism and the boundary cascade
all stop'.  The same section carries an open line, verbatim:

    'BUY column not recorded: what a thick interface buys in exchange for
     homology has not been measured here.'

'互洽（终） §1b.26 / :1800' defines, for a nilpotent operator N with nilpotency
index k, the flag remainder

    remainder_j := dim ker N^{k-j} - dim im N^j

and records reading two: on the solid cube the boundary operator has nilpotency
index 2 (forced by dd = 0), Jordan type (2 x 13, 1), remainder (0, 1, 0), and
the size-1 block is the homology class.  The boxed line there reads

    'the sourceless remainder of lock 2 = the remainder of the flag of d
     = homology.  Not isomorphic -- the same quantity.'

CLAIM under test (raised in conversation, not in the tree).  The remainder is
defined for ANY nilpotent operator; it does not require N^2 = 0.  Homology does.
So the remainder is a gauge that keeps reading after homology stops, and it is a
candidate entry for the empty BUY column.

GATE G1 (control, must reproduce :1800 reading two).  The solid cube total
complex under d must give nilpotency index 2, Jordan type (2 x 13, 1),
remainder (0, 1, 0), and total F2 Betti 1.

GATE G2 (search).  THICK for N = 1..8: nilpotency index, Jordan type,
remainder, whether d^2 = 0.  The arm can report a nonzero remainder past N = 2,
an identically zero remainder, or an undefined one.

GATE G3 (search).  The mixed family A(j, N) = F2[x_1..x_j]/(x_i^N) with
d = multiplication by sigma, for j = 1..4 and N = 2..4.  This is the only place
where d^2 != 0 and the Jordan type can be mixed at the same time.  Reported:
d^2 = 0 or not, nilpotency index, Jordan type, remainder, and -- where homology
is defined -- whether remainder equals homology.

GATE G4 (control, must break).  A nilpotent operator with deliberately unequal
Jordan blocks and d^2 = 0 must give a nonzero remainder, and a single Jordan
block must give an identically zero remainder.  If either comes out otherwise
the remainder routine is wrong.
"""

import itertools


def rank_f2(rows, ncols):
    rows = [r for r in rows if r]
    rank = 0
    for col in range(ncols):
        bit = 1 << col
        pivot = None
        for i, r in enumerate(rows):
            if r & bit:
                pivot = i
                break
        if pivot is None:
            continue
        p = rows.pop(pivot)
        rows = [r ^ p if (r & bit) else r for r in rows]
        rank += 1
    return rank


def compose(cols_f, cols_g, n):
    """Columns of f . g, where cols are bitmask column lists on the same space."""
    out = []
    for c in cols_g:
        acc = 0
        for i in range(n):
            if c >> i & 1:
                acc ^= cols_f[i]
        out.append(acc)
    return out


def powers(cols, n, upto):
    """cols = columns of an endomorphism of an n-dim space.  Return [I, M, M^2, ...]."""
    ident = [1 << i for i in range(n)]
    seq = [ident, list(cols)]
    while len(seq) <= upto:
        seq.append(compose(cols, seq[-1], n))
    return seq


def nilpotency_index(cols, n):
    seq = powers(cols, n, n + 1)
    for m in range(1, n + 2):
        if all(c == 0 for c in seq[m]):
            return m
    return None


def jordan_type(cols, n):
    """Block sizes of a nilpotent endomorphism, from ranks of powers."""
    k = nilpotency_index(cols, n)
    seq = powers(cols, n, k)
    r = [rank_f2(list(seq[m]), n) for m in range(k + 1)]
    blocks = []
    # number of blocks of size >= m is r[m-1] - r[m]
    counts = {}
    for m in range(1, k + 1):
        counts[m] = r[m - 1] - r[m]
    for m in range(1, k + 1):
        exact = counts[m] - counts.get(m + 1, 0)
        blocks += [m] * exact
    return sorted(blocks, reverse=True), k, r


def remainder(cols, n):
    """remainder_j = dim ker N^{k-j} - dim im N^j, for j = 0..k."""
    k = nilpotency_index(cols, n)
    seq = powers(cols, n, k)
    rk = [rank_f2(list(seq[m]), n) for m in range(k + 1)]
    ker = [n - rk[m] for m in range(k + 1)]
    im = rk
    return [ker[k - j] - im[j] for j in range(k + 1)], k


def banner(t):
    print()
    print("-" * 74)
    print(t)
    print("-" * 74)


print("=" * 74)
print("THICK INTERFACE: WHAT THE FLAG REMAINDER READS AFTER HOMOLOGY STOPS")
print("=" * 74)

# ------------------------------------------------------------------ GATE G1
banner("GATE G1 (control, must reproduce S⁰串联 :1800 reading two -- solid cube)")

verts = list(itertools.product((0, 1), repeat=3))
vix = {v: i for i, v in enumerate(verts)}
edges = []
for v in verts:
    for a in range(3):
        if v[a] == 0:
            w = list(v)
            w[a] = 1
            edges.append((v, tuple(w)))
eix = {e: i for i, e in enumerate(edges)}
faces = []
for a in range(3):
    for val in (0, 1):
        cell = [v for v in verts if v[a] == val]
        faces.append(tuple(sorted(cell)))
fix = {f: i for i, f in enumerate(faces)}
solid = tuple(sorted(verts))

n0, n1, n2, n3 = len(verts), len(edges), len(faces), 1
N = n0 + n1 + n2 + n3
off0, off1, off2, off3 = 0, n0, n0 + n1, n0 + n1 + n2
print("  dims: verts %d, edges %d, faces %d, solid %d -> total %d" % (n0, n1, n2, n3, N))

cols = [0] * N
for e, i in eix.items():
    a, b = e
    cols[off1 + i] = (1 << (off0 + vix[a])) | (1 << (off0 + vix[b]))
for f, i in fix.items():
    acc = 0
    for e, j in eix.items():
        if e[0] in f and e[1] in f:
            acc ^= 1 << (off1 + j)
    cols[off2 + i] = acc
cols[off3] = 0
for f, i in fix.items():
    cols[off3] ^= 1 << (off2 + i)

sq = compose(cols, cols, N)
print("  d^2 = 0 :", all(c == 0 for c in sq))
blocks, k, rks = jordan_type(cols, N)
from collections import Counter
print("  nilpotency index k = %d" % k)
print("  Jordan type =", dict(Counter(blocks)), " (recorded: 13 blocks of size 2, 1 of size 1)")
rem, _ = remainder(cols, N)
print("  dim im d^j  =", rks)
print("  remainder   =", rem, " (recorded (0, 1, 0))")
r1 = rank_f2(list(cols), N)
print("  total F2 Betti = dim ker d - dim im d = %d - %d = %d" % (N - r1, r1, N - 2 * r1))
G1 = (Counter(blocks) == Counter([2] * 13 + [1]) and rem == [0, 1, 0]
      and N - 2 * r1 == 1)
print("G1:", "PASS" if G1 else "FAIL")

# ------------------------------------------------------------------ GATE G2
banner("GATE G2 (search): THICK = F2[x]/(x^N), d = mult by x")

print("  %-4s %-8s %-6s %-18s %-22s %s" % ("N", "d^2=0", "k", "Jordan type", "remainder", "homology"))
for Nn in range(1, 9):
    n = Nn
    c = [0] * n
    for i in range(n - 1):
        c[i] = 1 << (i + 1)
    sq = compose(c, c, n)
    zero = all(x == 0 for x in sq)
    blocks, k, rks = jordan_type(c, n)
    rem, _ = remainder(c, n)
    r = rank_f2(list(c), n)
    homo = "%d" % (n - 2 * r) if zero else "undefined"
    print("  %-4d %-8s %-6d %-18s %-22s %s"
          % (Nn, zero, k, str(dict(Counter(blocks))), str(rem), homo))
print()
print("  reading: THICK is one Jordan block for every N, so the remainder is")
print("  identically zero.  Deepening a SINGLE axis buys nothing on this gauge.")

# ------------------------------------------------------------------ GATE G3
banner("GATE G3 (search): mixed family A(j,N) = F2[x_1..x_j]/(x_i^N), d = mult by sigma")


def mixed(j, Nn):
    basis = list(itertools.product(range(Nn), repeat=j))
    ix = {b: i for i, b in enumerate(basis)}
    n = len(basis)
    c = [0] * n
    for b in basis:
        acc = 0
        for a in range(j):
            t = list(b)
            t[a] += 1
            if t[a] < Nn:
                acc ^= 1 << ix[tuple(t)]
        c[ix[b]] = acc
    return c, n


print("  %-4s %-4s %-6s %-8s %-5s %-24s %-26s %s"
      % ("j", "N", "dim", "d^2=0", "k", "Jordan type", "remainder", "homology"))
G3rows = []
for j in range(1, 5):
    for Nn in range(2, 5):
        c, n = mixed(j, Nn)
        if n > 300:
            continue
        sq = compose(c, c, n)
        zero = all(x == 0 for x in sq)
        blocks, k, rks = jordan_type(c, n)
        rem, _ = remainder(c, n)
        r = rank_f2(list(c), n)
        homo = "%d" % (n - 2 * r) if zero else "UNDEFINED"
        nz = any(v != 0 for v in rem)
        G3rows.append((j, Nn, zero, nz))
        print("  %-4d %-4d %-6d %-8s %-5d %-24s %-26s %s"
              % (j, Nn, n, zero, k, str(dict(Counter(blocks))),
                 str(rem) + ("  <-NONZERO" if nz else ""), homo))

print()
past = [(j, Nn, nz) for (j, Nn, zero, nz) in G3rows if not zero]
print("  rows where homology is UNDEFINED (d^2 != 0): %d" % len(past))
print("  of those, rows where the remainder is NONZERO: %d"
      % sum(1 for _, _, nz in past if nz))
print("  -> the remainder %s a reading where homology has none."
      % ("DOES give" if any(nz for _, _, nz in past) else "gives NO"))

# ------------------------------------------------------------------ GATE G4
banner("GATE G4 (control, must break): hand-built Jordan forms")


def jordan_blocks(sizes):
    n = sum(sizes)
    c = [0] * n
    off = 0
    for s in sizes:
        for i in range(s - 1):
            c[off + i] = 1 << (off + i + 1)
        c[off + s - 1] = 0
        off += s
    return c, n


for sizes in ([4], [2, 2], [4, 1, 1], [3, 1], [2, 2, 2]):
    c, n = jordan_blocks(sizes)
    rem, k = remainder(c, n)
    sq = compose(c, c, n)
    print("  blocks %-12s k=%d  d^2=0 %-6s remainder %s"
          % (str(sizes), k, all(x == 0 for x in sq), rem))
single_zero = remainder(*jordan_blocks([4]))[0] == [0] * 5
unequal_nonzero = any(v != 0 for v in remainder(*jordan_blocks([4, 1, 1]))[0])
print()
print("  single block -> remainder identically zero:", single_zero)
print("  unequal blocks -> remainder nonzero:", unequal_nonzero)
G4 = single_zero and unequal_nonzero
print("G4:", "PASS" if G4 else "FAIL")

banner("SUMMARY")
print("  G1:", "PASS" if G1 else "FAIL")
print("  G4:", "PASS" if G4 else "FAIL")
print("  G2 / G3 are search arms -- read the tables above.")
