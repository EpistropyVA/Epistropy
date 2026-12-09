"""Is the vanishing cup square a size effect or an orientability effect?

Competing readings of the zero measured on the minimal representative
configurations:
  H1  size    -- the objects are minimal, there is no room, the square has no
                 freedom to be nonzero.  Prediction: grow the object and the
                 square eventually fires.
  H2  class   -- the square is classified by orientability (S0-string 1b.23:
                 Sq^1 on a surface is w_1 cup -, zero iff orientable).
                 Prediction: size is irrelevant; the smallest non-orientable
                 object fires and arbitrarily large orientable ones do not.

The two readings disagree on a table, so the table is the experiment.

Arm A (orientable, size increasing):   T^2 as an m x m triangulated torus,
                                       m = 3,4,5,6,7 ; T^3 as m^3, m = 3
Arm B (non-orientable, minimal):       RP^2, the 6-vertex minimal
                                       triangulation -- the smallest
                                       triangulable non-orientable surface

GATE G1 is a search: the RP^2 model is validated by counting, for every edge,
how many faces contain it.  A closed surface needs exactly 2 everywhere.  The
count is performed, not asserted.

GATE G2 is a search: on each object every one of the 2^b1 - 1 nonzero classes
of H^1 is squared and the program looks for a nonzero result.  It does not
assume the answer.

GATE G3 is the discriminator: the arm-A column is a size sweep.  If H1 is
right, some row of arm A fires.  If no row fires while arm B fires at its
minimum, H1 is out.

Scope: F2 coefficients.  Cup product by Alexander-Whitney on the stated
vertex order; only nonvanishing of the class is read.  Non-orientable
objects above dimension 2 are not covered here -- no RP^3 triangulation is
on hand, and none is invented.
"""

import sys
from itertools import combinations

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


# ---------- simplicial complex ----------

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

    def apply_delta(self, k, f):
        out = 0
        for j, r in enumerate(self.delta(k)):
            if bin(r & f).count("1") & 1:
                out ^= 1 << j
        return out

    def coboundaries(self, k):
        if k == 0:
            return []
        return [self.apply_delta(k - 1, 1 << i) for i in range(self.n(k - 1))]

    def cocycles(self, k):
        rows = self.delta(k)
        if not rows:
            return [1 << i for i in range(self.n(k))]
        return nullspace(rows, self.n(k))

    def betti(self):
        b = {}
        for d in range(self.top + 1):
            rk = rank(self.delta(d)) if self.n(d + 1) else 0
            rprev = rank(self.delta(d - 1)) if d > 0 else 0
            b[d] = self.n(d) - rk - rprev
        return b

    def euler(self):
        return sum((-1) ** d * self.n(d) for d in range(self.top + 1))

    def cup11(self, f, g):
        e, out = self.index.get(1, {}), 0
        for j, t in enumerate(self.by_dim.get(2, [])):
            if ((f >> e[(t[0], t[1])]) & 1) and ((g >> e[(t[1], t[2])]) & 1):
                out ^= 1 << j
        return out

    def h1_reps(self):
        basis, piv = rref(self.coboundaries(1))
        reps, acc_b, acc_p = [], list(basis), list(piv)
        for z in self.cocycles(1):
            if reduce_by(z, acc_b, acc_p):
                reps.append(z)
                acc_b, acc_p = rref(acc_b + [z])
        return reps

    def edge_face_counts(self):
        cnt = {e: 0 for e in self.by_dim.get(1, [])}
        for t in self.by_dim.get(2, []):
            for e in combinations(t, 2):
                cnt[e] += 1
        return cnt


# ---------- builders ----------

def torus2(m):
    """m x m triangulated 2-torus, vertices (i,j) -> i*m + j."""
    def v(i, j):
        return (i % m) * m + (j % m)
    tris = []
    for i in range(m):
        for j in range(m):
            tris.append((v(i, j), v(i + 1, j), v(i + 1, j + 1)))
            tris.append((v(i, j), v(i, j + 1), v(i + 1, j + 1)))
    return Complex(f"T^2  {m}x{m} torus (orientable)", tris)


def torus3(m):
    """m^3 triangulated 3-torus via the standard Freudenthal cut of each cube."""
    def v(i, j, k):
        return ((i % m) * m + (j % m)) * m + (k % m)
    tets = []
    for i in range(m):
        for j in range(m):
            for k in range(m):
                corners = {}
                for a in (0, 1):
                    for b in (0, 1):
                        for c in (0, 1):
                            corners[(a, b, c)] = v(i + a, j + b, k + c)
                # Freudenthal: one simplex per permutation of the 3 axes
                for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2),
                             (1, 2, 0), (2, 0, 1), (2, 1, 0)):
                    pt = [0, 0, 0]
                    chain = [corners[tuple(pt)]]
                    for ax in perm:
                        pt[ax] = 1
                        chain.append(corners[tuple(pt)])
                    tets.append(tuple(chain))
    return Complex(f"T^3  {m}^3 torus (orientable)", tets)


RP2_FACES = [(1, 2, 4), (1, 2, 6), (1, 3, 5), (1, 3, 6), (1, 4, 5),
             (2, 3, 4), (2, 3, 5), (2, 5, 6), (3, 4, 6), (4, 5, 6)]


# ---------- run ----------

say("=" * 74)
say("IS THE VANISHING CUP SQUARE A SIZE EFFECT OR AN ORIENTABILITY EFFECT?")
say("=" * 74)
say("H1 size:  grow the object and the square fires")
say("H2 class: orientability decides, size is irrelevant")
say()

rp2 = Complex("RP^2  6-vertex minimal (NON-orientable)", RP2_FACES)

say("-" * 74)
say("GATE G1 (search): validate the RP^2 model by counting faces per edge")
say("-" * 74)
cnt = rp2.edge_face_counts()
dist = {}
for e, c in cnt.items():
    dist[c] = dist.get(c, 0) + 1
say(f"[G1] faces-per-edge distribution: {dist}")
say(f"[G1] closed surface (every edge in exactly 2): "
    f"{set(cnt.values()) == {2}}")
say(f"[G1] V={rp2.n(0)}  E={rp2.n(1)}  F={rp2.n(2)}  chi={rp2.euler()}")
say(f"[G1] F2 Betti: {[rp2.betti().get(d, 0) for d in range(3)]}")
say()

objects = [torus2(m) for m in (3, 4, 5, 6, 7)] + [torus3(3), rp2]

say("-" * 74)
say("GATE G2 + G3 (search + discriminator)")
say("-" * 74)
say(f"{'object':<40}{'cells':>18}{'chi':>5}{'b1':>4}{'b_top':>7}"
    f"{'searched':>10}  square")
rows_out = []
for X in objects:
    b = X.betti()
    reps = X.h1_reps()
    b1 = len(reps)
    basis2, piv2 = rref(X.coboundaries(2))
    found, checked = None, 0
    for mask in range(1, 1 << b1):
        x = 0
        for i in range(b1):
            if (mask >> i) & 1:
                x ^= reps[i]
        checked += 1
        if reduce_by(X.cup11(x, x), basis2, piv2) != 0:
            found = mask
            break
    cells = sum(X.n(d) for d in range(X.top + 1))
    verdict = "NONZERO" if found is not None else "zero"
    say(f"{X.name:<40}{cells:>18}{X.euler():>5}{b1:>4}"
        f"{b.get(X.top, 0):>7}{checked:>10}  {verdict}")
    rows_out.append((X.name, cells, b1, verdict))
say()

say("-" * 74)
say("VERDICT")
say("-" * 74)
arm_a = [r for r in rows_out if "RP" not in r[0]]
arm_b = [r for r in rows_out if "RP" in r[0]]
a_fired = [r for r in arm_a if r[3] == "NONZERO"]
b_fired = [r for r in arm_b if r[3] == "NONZERO"]
say(f"arm A (orientable) rows: {len(arm_a)}   "
    f"cell counts {min(r[1] for r in arm_a)}..{max(r[1] for r in arm_a)}   "
    f"fired: {len(a_fired)}")
say(f"arm B (non-orientable) rows: {len(arm_b)}   "
    f"cell counts {min(r[1] for r in arm_b)}..{max(r[1] for r in arm_b)}   "
    f"fired: {len(b_fired)}")
if not a_fired and b_fired:
    say("H1 (size) is OUT: the largest orientable object stays zero while the")
    say("smallest non-orientable one fires.  Reading: orientability, not room.")
elif a_fired:
    say("H1 (size) SURVIVES: an orientable object fired once enlarged.")
else:
    say("Neither arm fired -- the probe is silent, this is a scope reading,")
    say("not a result.  Do not report it as evidence either way.")

with open("is_the_cup_square_zero_because_the_space_is_small_results.txt",
          "w", encoding="utf-8") as fh:
    fh.write("\n".join(LINES) + "\n")
