"""Self-reference depth of the representative configuration at each dimension.

Route taken here is the TILING route (W2 4.5): neighbouring Fano copies glue
by "this copy's e7 is the neighbour's reference origin", the tiling result is
unique, Z^3 with Z = 6, and F_2^3 = Z^3 / 2Z^3.  That quotient is the object
measured below.  It is NOT the handshake route (W2 4.5c(3)), which produces
T^2 on the same 7 vertices; the two share the phrase "two Fano" and are
different operations.

Ladder measured, one representative configuration per dimension:
  n = 1   Z^1 / 2Z^1   two sites, two links   (two points determine a line,
                                               closed)
  n = 2   Z^2 / 2Z^2
  n = 3   Z^3 / 2Z^3   vertex set = F_2^3, the SC lattice mod 2
Contrast object: the solid 3-cube [0,1]^3, filled, no identifications.

Reading: self-reference depth := top degree d with H_d != 0.  Basis (S0-string
1b.23): a d-class carries exactly d+1 operations Sq^0..Sq^d, the top one being
Sq^d x = x cup x.  No class in degree d => the depth-d self-referential
operation has no operand.

GATE G1 is a search.  For the top dimension of each object the program hunts
for an explicit nonzero cycle in ker(boundary) and checks it is not a boundary.
The existence of such a cycle is not asserted anywhere in the source; the
search either finds one or reports none.

GATE G2 is a search over degrees: the top nonvanishing degree is located by
scanning, not read from a table.

Scope: F2 coefficients.  Cubical chain complex with periodic identification,
2 sites per axis.  Cell of dimension k on axis set S: a choice, per axis, of
either a site (0-dim, 2 options) or a link (1-dim, 2 options).
"""

import sys
from itertools import combinations, product

sys.stdout.reconfigure(encoding="utf-8")

LINES = []


def say(s=""):
    LINES.append(str(s))
    print(s)


# ---------- F2 linear algebra ----------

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


def reduce_by(vec, basis, pivots):
    cur = vec
    for b, p in zip(basis, pivots):
        if (cur >> p) & 1:
            cur ^= b
    return cur


def nullspace(rows, ncols):
    basis, pivots = rref(rows)
    pivot_set = set(pivots)
    free = [c for c in range(ncols) if c not in pivot_set]
    ordered = sorted(zip(basis, pivots), key=lambda t: t[1])
    ker = []
    for f in free:
        vec = 1 << f
        for b, p in ordered:
            if bin(b & vec).count("1") & 1:
                vec ^= (1 << p)
        ker.append(vec)
    return ker


# ---------- cubical complex, periodic or not ----------
# A cell is a tuple of n entries.  Entry is ('v', i) for a site at position i,
# or ('e', i) for the link from site i to site i+1 (mod L when periodic).

class Cubical:
    def __init__(self, name, n, L, periodic):
        self.name, self.n, self.L, self.periodic = name, n, L, periodic
        axis_cells = []
        for i in range(L):
            axis_cells.append(("v", i))
        for i in range(L if periodic else L - 1):
            axis_cells.append(("e", i))
        self.by_dim = {}
        for c in product(axis_cells, repeat=n):
            d = sum(1 for a in c if a[0] == "e")
            self.by_dim.setdefault(d, []).append(c)
        for d in self.by_dim:
            self.by_dim[d].sort()
        self.index = {d: {c: i for i, c in enumerate(v)}
                      for d, v in self.by_dim.items()}
        self.top = max(self.by_dim)

    def count(self, d):
        return len(self.by_dim.get(d, []))

    def boundary(self, d):
        """Rows indexed by (d-1)-cells, bitmask over d-cells.  F2, no signs."""
        if d <= 0 or d > self.top:
            return []
        lower = self.index.get(d - 1, {})
        rows = [0] * len(lower)
        for j, c in enumerate(self.by_dim[d]):
            for ax, entry in enumerate(c):
                if entry[0] != "e":
                    continue
                i = entry[1]
                for end in (i, (i + 1) % self.L if self.periodic else i + 1):
                    face = c[:ax] + (("v", end),) + c[ax + 1:]
                    rows[lower[face]] ^= 1 << j
        return rows

    def betti(self):
        b = {}
        for d in range(self.top + 1):
            rk = rank(self.boundary(d + 1)) if d + 1 <= self.top else 0
            rprev = rank(self.boundary(d)) if d > 0 else 0
            b[d] = self.count(d) - rprev - rk
        return b

    def euler(self):
        return sum((-1) ** d * self.count(d) for d in range(self.top + 1))

    def cycles(self, d):
        rows = self.boundary(d)
        if not rows:
            return [1 << i for i in range(self.count(d))]
        return nullspace(rows, self.count(d))


# ---------- run ----------

say("=" * 74)
say("SELF-REFERENCE DEPTH OF THE REPRESENTATIVE CONFIGURATION PER DIMENSION")
say("=" * 74)
say("route: TILING (W2 4.5), F_2^3 = Z^3 / 2Z^3 -- not the handshake route")
say()

objects = [
    Cubical("Z^1 / 2Z^1  (line, closed)", 1, 2, True),
    Cubical("Z^2 / 2Z^2", 2, 2, True),
    Cubical("Z^3 / 2Z^3  (SC mod 2, vertices = F_2^3)", 3, 2, True),
    Cubical("solid 3-cube [0,1]^3 (contrast, no identification)", 3, 2, False),
]

say("-" * 74)
say("CELL CENSUS AND HOMOLOGY")
say("-" * 74)
say(f"{'object':<48}{'cells by dim':<26}{'chi':>5}   betti")
for X in objects:
    cells = [X.count(d) for d in range(X.top + 1)]
    b = X.betti()
    say(f"{X.name:<48}{str(cells):<26}{X.euler():>5}   "
        f"{[b.get(d, 0) for d in range(X.top + 1)]}")
say()
say("[check] vertex count of Z^3/2Z^3 = "
    f"{objects[2].count(0)}  (F_2^3 has 8 elements)")
say()

say("-" * 74)
say("GATE G2 (search): locate the top degree with H != 0, by scanning")
say("-" * 74)
NAME = {0: "point", 1: "line", 2: "face", 3: "volume"}
for X in objects:
    b = X.betti()
    depth = None
    for d in range(X.top, -1, -1):
        if b.get(d, 0) != 0:
            depth = d
            break
    say(f"{X.name:<48} depth = {depth}  -> {NAME.get(depth, '?')}-level "
        f"self-reference has an operand")
say()

say("-" * 74)
say("GATE G1 (search): explicit top-degree cycle, and is it a boundary?")
say("-" * 74)
for X in objects:
    d = X.top
    cyc = X.cycles(d)
    bd_rows = []          # image of boundary from d+1 -- empty, d is top
    basis, piv = rref(bd_rows)
    found = None
    for z in cyc:
        if reduce_by(z, basis, piv) != 0:
            found = z
            break
    if found is None:
        say(f"{X.name}")
        say(f"    degree {d}: no nonzero cycle found among "
            f"{len(cyc)} kernel generators")
        say(f"    reading: NO OPERAND at depth {d}")
    else:
        supp = [X.by_dim[d][i] for i in range(X.count(d)) if (found >> i) & 1]
        say(f"{X.name}")
        say(f"    degree {d}: nonzero cycle found, support size "
            f"{len(supp)} of {X.count(d)} cells")
        say(f"    is it a boundary? no (degree {d} is top, nothing above)")
        say(f"    reading: OPERAND EXISTS at depth {d}")
    say()

with open("representative_configuration_per_dimension_depth_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(LINES) + "\n")
