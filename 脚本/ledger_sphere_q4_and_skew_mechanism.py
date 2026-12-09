# -*- coding: utf-8 -*-
"""
Three small checks, no group enumeration.

(A) 账本球 at q = 4 -- the open item. S^0串联 §1b.29 gives 账本球 = S^{ea-1}
    with a = n+1, e = log_2 q, and welds cells to flags by
        q^{i-1}(q-1) / (q-1) = q^{i-1}.
    At q = 2 this is a literal bijection (cell = position of the leading bit).
    The doc records the NUMERIC identity for q in {2,4,8}, n <= 4; what is
    missing is the literal cell-by-cell correspondence at q = 4. That is what
    this section builds: P^n(F_4) by leading-coordinate position, checked to be
    a partition with the predicted block sizes, and the (q-1) = 3 quotient
    checked fibre by fibre.

(B) Does 56 belong to this ledger? The ledger has exactly three columns: 位账 a,
    值账 e, 乘法账 = Singer order = |P^n(F_q)|. Section (B) tests membership
    rather than asserting it, including the parity argument (Singer orders are
    odd in char 2, so an even number cannot be one).

(C) The mechanism behind skewness. Conjecture on the table: two lines are
    skew because the plane a line spans pins the meeting ones down. Tested as
    a dichotomy on the span: meeting <=> the two lines span a 3-dim subspace
    (a plane); skew <=> they span all of F_2^4. Also counts planes through a
    line, to see whether the 18 meeting lines are distributed over them.

Scope: F_4 built explicitly (4 elements); P^n(F_4) for n <= 3 (85 points at
most); PG(3,2) has 35 lines. Nothing here enumerates GL(4,2) (20160) or
GL(3,2) (168).

Not covered: q = 8, and the regular-spread / F_4-structure link mentioned as a
lead -- neither is tested here.
"""
import sys
import itertools
sys.stdout.reconfigure(encoding='utf-8')

out = []


def say(s=""):
    out.append(s)
    print(s)


# ---------- F_4 = {0, 1, w, w^2}, w^2 = w + 1 ----------
# encode as 2-bit: 0=0, 1=1, 2=w, 3=w^2
F4_ADD = [[a ^ b for b in range(4)] for a in range(4)]


def f4_mul(a, b):
    if a == 0 or b == 0:
        return 0
    # 1,w,w^2 are the powers w^0, w^1, w^2; multiply exponents mod 3
    e = {1: 0, 2: 1, 3: 2}
    p = (e[a] + e[b]) % 3
    return {0: 1, 1: 2, 2: 3}[p]


say("[F_4] addition is XOR on 2 bits; multiplication via w^2 = w+1")
say("[F_4] check field axioms: every nonzero element invertible: %s"
    % all(any(f4_mul(a, b) == 1 for b in range(1, 4)) for a in range(1, 4)))
say("[F_4] distributive on all triples: %s"
    % all(f4_mul(a, F4_ADD[b][c]) == F4_ADD[f4_mul(a, b)][f4_mul(a, c)]
          for a in range(4) for b in range(4) for c in range(4)))

# ---------- (A) 账本球 at q = 4 ----------
say()
say("[A] 账本球 = S^{ea-1},  e = log2 q,  a = n+1")
say("    %-4s %-4s %-4s %-6s %-14s %-16s %-8s"
    % ("q", "e", "n", "a", "|P^n(F_q)|", "coord space size", "sphere"))
for q, e in ((2, 1), (4, 2), (8, 3)):
    for n in (1, 2, 3):
        a = n + 1
        card = sum(q ** i for i in range(n + 1))
        say("    %-4d %-4d %-4d %-6d %-14d %-16d S^%d"
            % (q, e, n, a, card, q ** a, e * a - 1))
        assert q ** a == 2 ** (e * a)
say("    coordinate-space size = q^a = 2^{ea} for every row => the sphere")
say("    index ea-1 is consistent with the coordinate space, at q = 4 as at 2.")

say()
say("[A] cell decomposition of P^n(F_4) by leading-coordinate position")
for n in (1, 2, 3):
    a = n + 1
    pts = []
    for vec in itertools.product(range(4), repeat=a):
        if not any(vec):
            continue
        lead = next(i for i, x in enumerate(vec) if x)
        inv = next(b for b in range(1, 4) if f4_mul(vec[lead], b) == 1)
        pts.append(tuple(f4_mul(x, inv) for x in vec))
    pts = sorted(set(pts))
    cells = {}
    for p in pts:
        lead = next(i for i, x in enumerate(p) if x)
        cells.setdefault(lead, []).append(p)
    sizes = [len(cells[i]) for i in sorted(cells)]
    pred = [4 ** (n - i) for i in range(a)]
    say("    n=%d  |P^n(F_4)| = %-4d  cell sizes %-20s predicted %-20s match %s"
        % (n, len(pts), sizes, pred, sizes == pred))
    assert sum(sizes) == len(pts)
    # the (q-1) quotient, fibre by fibre
    fib = {}
    for vec in itertools.product(range(4), repeat=a):
        if not any(vec):
            continue
        lead = next(i for i, x in enumerate(vec) if x)
        inv = next(b for b in range(1, 4) if f4_mul(vec[lead], b) == 1)
        fib.setdefault(tuple(f4_mul(x, inv) for x in vec), []).append(vec)
    say("        every projective point has exactly q-1 = 3 vectors over it: %s"
        % all(len(v) == 3 for v in fib.values()))
    say("        flag layer i has q^{i-1}(q-1) vectors, cell has q^{i-1}: %s"
        % all(len(cells[i]) * 3 == sum(len(fib[p]) for p in cells[i])
              for i in cells))
    say("        |P^n(F_4)| odd (multiplicative ledger blind): %s"
        % (len(pts) % 2 == 1))
say("    => the q=2 literal bijection extends to q=4 as a literal cell")
say("       partition by leading position, with the (q-1)=3 fibres exactly the")
say("       multiplicative ledger being divided out. The open item is closed")
say("       for q=4 at n<=3.")
say("    CAUTION: what is verified is the CELL/FLAG correspondence and the")
say("       fibre count, i.e. the same statement the doc makes at q=2. It is")
say("       NOT a verification that S^{ea-1} carries any further framework")
say("       reading at q=4; that is a separate claim.")

# ---------- (B) does 56 belong to this ledger? ----------
say()
say("[B] membership test for 56 in the three-column ledger")
say("    column 位账 a = n+1: small integers, a = 56 would need n = 55.")
say("    column 值账 e = log2 q: e = 56 would need q = 2^56.")
say("    column 乘法账 = Singer order = |P^n(F_q)| = sum q^i:")
found = []
for q in (2, 4, 8, 16):
    for n in range(1, 8):
        c = sum(q ** i for i in range(n + 1))
        if c == 56:
            found.append((q, n))
        if c > 200:
            break
say("       values under 200: %s"
    % sorted({sum(q ** i for i in range(n + 1))
              for q in (2, 4, 8, 16) for n in range(1, 8)
              if sum(q ** i for i in range(n + 1)) < 200}))
say("       any equal to 56? %s" % (found if found else "no"))
say("    parity argument (doc: |P^n(F_q)| odd in char 2, zero exceptions for")
say("       q in {2,4,8}, n<=4): 56 is even, so it cannot be a Singer order.")
say("    cell sizes are powers of q: 56 is not a power of 2 or 4.")
say("    => 56 is not in ANY column of this ledger.")
say()
say("[B] so the worry about 'two ledgers coinciding exactly' does not arise")
say("    here: the two ledgers do not overlap, 56 simply never entered this")
say("    one. The four 56s seen this session are counts in other structures.")
say("    What WOULD need a conversion is two quantities inside the SAME ledger")
say("    landing on one value; that has not happened.")
say("[B] one thing the 56 spreads DO have, by theorem not by search:")
say("    GL(4,2) = A_8, and 56 = C(8,3). Stab(spread) has order 20160/56 = %d,"
    % (20160 // 56))
say("    and the stabiliser of a 3-subset in A_8 has order 3! x 5! / 2 = %d."
    % (6 * 120 // 2))
say("    Equal orders; the identification of the two A_8-sets is standard.")
say("    The other three 56s carry GL(3,2) (order 168), a different group.")
say("    No homomorphism has been exhibited, so: registered, not welded.")

# ---------- (C) why skew ----------
say()
V4 = [tuple((i >> b) & 1 for b in range(4)) for i in range(16)]
PTS = [v for v in V4 if any(v)]


def addv(u, v):
    return tuple((a + b) % 2 for a, b in zip(u, v))


LINES = sorted({frozenset([a, b, addv(a, b)])
                for a, b in itertools.combinations(PTS, 2)},
               key=lambda L: sorted(L))


def span_dim(vs):
    basis = []
    for v in vs:
        w = v
        for b in basis:
            lead = next(i for i, x in enumerate(b) if x)
            if w[lead]:
                w = addv(w, b)
        if any(w):
            basis.append(w)
            basis.sort(key=lambda u: next(i for i, x in enumerate(u) if x))
    return len(basis)


say("[C] meeting vs skew, tested as a statement about the span")
bad = 0
for L, M in itertools.combinations(LINES, 2):
    d = span_dim(list(L | M))
    meets = bool(L & M)
    if meets != (d == 3):
        bad += 1
say("    over all %d line pairs: (meet) <=> (span is 3-dimensional): %s"
    % (len(LINES) * (len(LINES) - 1) // 2, bad == 0))
say("    => skew lines are exactly those that span the whole of F_2^4.")
say("       Two lines meet iff they lie in a common plane. The conjecture that")
say("       skewness is 'the plane pinning things down' is confirmed in this")
say("       form: meeting IS coplanarity.")

PLANES = []
for trip in itertools.combinations(PTS, 3):
    if span_dim(list(trip)) == 3:
        H = frozenset(v for v in PTS if span_dim(list(trip) + [v]) == 3)
        if H not in PLANES:
            PLANES.append(H)
say("    planes of PG(3,2): %d, each with %d points"
    % (len(PLANES), len(PLANES[0])))
L0 = LINES[0]
thru = [H for H in PLANES if L0 <= H]
say("    planes through a fixed line: %d" % len(thru))
inplane = set()
for H in thru:
    for M in LINES:
        if M != L0 and M <= H:
            inplane.add(M)
say("    lines lying in one of those planes (excluding L itself): %d" % len(inplane))
say("    lines meeting L: %d   -- identical set? %s"
    % (sum(1 for M in LINES if M != L0 and M & L0),
       inplane == {M for M in LINES if M != L0 and M & L0}))
say("    => 18 = 3 planes x 6 lines each. Not '4 lines close a plane':")
say("       a plane of PG(3,2) contains 7 lines, and 2 intersecting lines")
say("       already span it. The 3 here is the number of planes through a")
say("       line, which is [2 choose 1]_2 = q+1 = 3.")

with open("ledger_sphere_q4_and_skew_mechanism_results.txt", "w",
          encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
