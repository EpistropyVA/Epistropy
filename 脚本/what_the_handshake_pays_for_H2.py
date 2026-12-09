"""What does the handshake pay for H_2?

Setting.  Two objects on the same 7 vertices (the nonzero elements of F_2^3):
  A  single Fano   full 1-skeleton K_7 plus the 7 Fano lines as faces
  B  handshake     A plus 7 dual faces, closing every edge to multiplicity 2

A is invariant under all of GL(3,2).  B is invariant only under the subgroup
that also preserves the dual-face set.

The nilpotent-flag machine (S0-string 1b.26) needs a group element g with
N := g - id nilpotent over F_2, which happens exactly when ord(g) is a power
of 2.  So the question "does the handshake still admit a flag filtration"
reduces to "does the surviving symmetry group contain an element of 2-power
order above 1".

Question measured: what is bought and what is sold when the 7 dual faces are
added.  Bought column: homology.  Sold column: symmetry, and with it the
filtration machine.

GATE G1 is a search: the dual-face sets are not written into the source; they
are found by enumerating 7-subsets of the 28 non-Fano triples that close every
edge to face-multiplicity exactly 2.

GATE G2 is a search: for each object the program walks all 168 elements of
GL(3,2), keeps those that map the object to itself, and then searches that
subgroup for elements of 2-power order.  The order distribution is computed,
not asserted.

GATE G3 is a search: for every element found to have 2-power order, the
program builds N = g - id on each chain group and searches for the nilpotency
index, i.e. the smallest k with N^k = 0.  If no such k exists the element is
reported as having no flag.

Scope: F2 coefficients.  Chain groups only (no cup products here).  GL(3,2)
acts by permuting the 7 vertices; simplices are carried along.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

LINES = []


def say(s=""):
    LINES.append(str(s))
    print(s)


def rref(rows):
    basis, pivots = [], []
    for r in rows:
        cur = r
        for b, p in zip(basis, pivots):
            if (cur >> p) & 1:
                cur ^= b
        if cur:
            basis.append(cur)
            pivots.append(cur.bit_length() - 1)
            order = sorted(range(len(basis)), key=lambda i: -pivots[i])
            basis = [basis[i] for i in order]
            pivots = [pivots[i] for i in order]
    return basis, pivots


def rank(rows):
    return len(rref(rows)[0])


# ---------- complex ----------

class Complex:
    def __init__(self, name, top_simplices):
        self.name = name
        cells = set()
        for s in top_simplices:
            s = tuple(sorted(s))
            for k in range(1, len(s) + 1):
                for f in combinations(s, k):
                    cells.add(f)
        self.by_dim = {}
        for c in cells:
            self.by_dim.setdefault(len(c) - 1, []).append(c)
        for d in self.by_dim:
            self.by_dim[d].sort()
        self.index = {d: {s: i for i, s in enumerate(v)}
                      for d, v in self.by_dim.items()}
        self.top = max(self.by_dim)

    def n(self, d):
        return len(self.by_dim.get(d, []))

    def delta(self, k):
        rows, idx = [], self.index.get(k, {})
        for s in self.by_dim.get(k + 1, []):
            r = 0
            for i in range(len(s)):
                r ^= 1 << idx[s[:i] + s[i + 1:]]
            rows.append(r)
        return rows

    def betti(self):
        b = {}
        for d in range(self.top + 1):
            rk = rank(self.delta(d)) if self.n(d + 1) else 0
            rprev = rank(self.delta(d - 1)) if d > 0 else 0
            b[d] = self.n(d) - rk - rprev
        return b

    def cellset(self):
        return set().union(*[set(v) for v in self.by_dim.values()])

    def apply_perm_matrix(self, p, d):
        """Permutation action on C_d as a list of columns (image of each basis
        cell), each an int bitmask over C_d."""
        idx = self.index[d]
        cols = []
        for c in self.by_dim[d]:
            img = tuple(sorted(p[v] for v in c))
            cols.append(1 << idx[img])
        return cols


# ---------- GL(3,2) ----------

def gl32_perms():
    perms = []
    for a in range(1, 8):
        for b in range(1, 8):
            for c in range(1, 8):
                if a == b or b == c or a == c or (a ^ b) == c:
                    continue
                p = {}
                for v in range(1, 8):
                    r = 0
                    if v & 1:
                        r ^= a
                    if v & 2:
                        r ^= b
                    if v & 4:
                        r ^= c
                    p[v] = r
                if len(set(p.values())) == 7:
                    perms.append(p)
    return perms


def perm_order(p):
    k, q = 1, dict(p)
    while any(q[v] != v for v in q):
        q = {v: p[q[v]] for v in q}
        k += 1
    return k


# ---------- build ----------

V7 = list(range(1, 8))
FANO = [t for t in combinations(V7, 3) if t[0] ^ t[1] ^ t[2] == 0]
NONFANO = [t for t in combinations(V7, 3) if t[0] ^ t[1] ^ t[2] != 0]
EDGES = list(combinations(V7, 2))

say("=" * 74)
say("WHAT THE HANDSHAKE PAYS FOR H_2")
say("=" * 74)

base = {e: 1 for e in EDGES}
solutions = []
for combo in combinations(NONFANO, 7):
    cov = dict(base)
    ok = True
    for t in combo:
        for e in combinations(t, 2):
            cov[e] += 1
            if cov[e] > 2:
                ok = False
                break
        if not ok:
            break
    if ok and all(v == 2 for v in cov.values()):
        solutions.append(combo)
say(f"[G1 search] dual-face sets closing every edge to 2: {len(solutions)}")
DUAL = list(solutions[0])
say(f"[G1] set used: {DUAL}")
say()

A = Complex("A single Fano", [tuple(t) for t in FANO] + list(EDGES))
B = Complex("B handshake", [tuple(t) for t in FANO] + [tuple(t) for t in DUAL]
            + list(EDGES))

G = gl32_perms()
say(f"[setup] |GL(3,2)| = {len(G)}")
say()

say("-" * 74)
say("GATE G2 (search): which elements of GL(3,2) preserve each object?")
say("-" * 74)

results = {}
for X in (A, B):
    cells = X.cellset()
    keep = []
    for p in G:
        img = set(tuple(sorted(p[v] for v in c)) for c in cells)
        if img == cells:
            keep.append(p)
    orders = {}
    for p in keep:
        o = perm_order(p)
        orders[o] = orders.get(o, 0) + 1
    two_power = [p for p in keep
                 if perm_order(p) > 1 and (perm_order(p) & (perm_order(p) - 1)) == 0]
    b = X.betti()
    results[X.name] = (len(keep), orders, two_power, b)
    say(f"{X.name}")
    say(f"    cells by dim: {[X.n(d) for d in range(X.top + 1)]}   "
        f"F2 Betti: {[b.get(d, 0) for d in range(X.top + 1)]}")
    say(f"    stabiliser order: {len(keep)}")
    say(f"    element order distribution: {dict(sorted(orders.items()))}")
    say(f"    elements of 2-power order > 1: {len(two_power)}")
    say()

say("-" * 74)
say("GATE G3 (search): nilpotency index of N = g - id, per chain group")
say("-" * 74)


def nilpotency_index(cols, dim):
    """Smallest k with N^k = 0, or None if N is not nilpotent.
    cols[i] = image of basis vector i, as bitmask."""
    # current power as columns
    cur = list(cols)
    for k in range(1, dim + 2):
        if all(c == 0 for c in cur):
            return k
        nxt = []
        for c in cur:
            acc = 0
            for i in range(dim):
                if (c >> i) & 1:
                    acc ^= cols[i]
            nxt.append(acc)
        cur = nxt
    return None


for X in (A, B):
    _, _, two_power, _ = results[X.name]
    say(X.name)
    if not two_power:
        say("    no element of 2-power order > 1 in the stabiliser")
        say("    => N = g - id is never nilpotent => NO FLAG, no filtration,")
        say("       the nilpotent-flag spectral sequence does not run here")
        say()
        continue
    g = two_power[0]
    say(f"    representative g of order {perm_order(g)}")
    for d in range(X.top + 1):
        dim = X.n(d)
        perm_cols = X.apply_perm_matrix(g, d)
        n_cols = [perm_cols[i] ^ (1 << i) for i in range(dim)]   # g - id
        k = nilpotency_index(n_cols, dim)
        say(f"    degree {d}: dim {dim:>3}   nilpotency index of N = {k}")
    say(f"    => flag exists, filtration length = "
        f"{max(nilpotency_index([X.apply_perm_matrix(g, d)[i] ^ (1 << i) for i in range(X.n(d))], X.n(d)) or 0 for d in range(X.top + 1))}")
    say()

say("-" * 74)
say("LEDGER")
say("-" * 74)
say(f"{'object':<24}{'stabiliser':>12}{'2-power elts':>14}"
    f"{'b_2':>6}   flag machine")
for X in (A, B):
    s, _, tp, b = results[X.name]
    say(f"{X.name:<24}{s:>12}{len(tp):>14}{b.get(2, 0):>6}   "
        f"{'runs' if tp else 'does not run'}")

with open("what_the_handshake_pays_for_H2_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(LINES) + "\n")
