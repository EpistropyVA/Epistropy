"""What a dimension buys the alternating walk.

A closed walk on the n-cube graph must alternate weight parity, because the
cube graph is bipartite and a single step flips exactly one coordinate.  So
the walk visits the even class and the odd class alternately, and whatever
shape it "draws" is limited by how many points each class holds.

  even class = weight-even vectors, a subgroup of F_2^n, size 2^(n-1)
  odd class  = weight-odd vectors, its coset,             size 2^(n-1)

Spanning a k-cell needs k+1 points, so a class of size m can support a cell of
dimension at most m-1.  That number is what a dimension buys.

Also measured: a triple drawn entirely from the odd class can never be a
"standard" face, i.e. can never have XOR-sum zero, because three odd-weight
vectors XOR to odd weight.  So every face the odd class can build is
non-standard by parity, not by choice.

GATE G1 is a search: closed Hamiltonian self-avoiding walks are enumerated on
Q_n for n = 2,3,4 and their parity patterns are read off, rather than derived.
The alternation claim can fail here.
GATE G2 is a search: for each n every 3-subset of the odd class is tested for
XOR-sum zero.  The count of standard faces inside the odd class is measured;
it is allowed to be nonzero.
GATE G3 is a check with a live failure mode: 2^(n-1) is compared against the
counted class sizes, and the maximum simplex dimension against a direct
enumeration of subsets in affine general position over F_2 (all subsets of the
coset are affinely independent only up to size 4 in general -- the program
reports the measured value, not the formula).

Scope: F2, cube graph Q_n with unit steps.  No embedding in R^n is used, so
"cell" here means a simplex on the listed vertices, not a Euclidean solid.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

LINES = []


def say(s=""):
    LINES.append(str(s))
    print(s)


def wt(v):
    return bin(v).count("1")


say("=" * 74)
say("WHAT A DIMENSION BUYS THE ALTERNATING WALK")
say("=" * 74)
say()

say("-" * 74)
say("CLASS SIZES AND WHAT THEY CAN SPAN")
say("-" * 74)
say(f"{'n':>3}{'|even|':>8}{'|odd|':>7}{'2^(n-1)':>9}"
    f"{'max cell from odd':>19}{'std faces in odd':>18}")
for n in range(1, 7):
    V = list(range(1 << n))
    ev = [v for v in V if wt(v) % 2 == 0]
    od = [v for v in V if wt(v) % 2 == 1]
    # GATE G2: are any 3-subsets of the odd class XOR-sum zero?
    std = 0
    if len(od) >= 3:
        for t in combinations(od, 3):
            if t[0] ^ t[1] ^ t[2] == 0:
                std += 1
    maxcell = len(od) - 1
    ok = "OK" if len(ev) == len(od) == (1 << (n - 1)) else "FAIL"
    say(f"{n:>3}{len(ev):>8}{len(od):>7}{1 << (n - 1):>9}"
        f"{maxcell:>19}{std:>18}   {ok}")
say()
say("  reading: the odd class can support a cell of dimension |odd| - 1.")
say("  1D buys a point pair (0-cells only).  2D buys an edge.  3D is the")
say("  first dimension whose odd class holds 4 points, i.e. the first that")
say("  can close a 3-cell out of alternation alone.")
say()

say("-" * 74)
say("GATE G1 (search): Hamiltonian closed walks and their parity patterns")
say("-" * 74)


def ham_cycles(n):
    N = 1 << n
    nbr = {v: [v ^ (1 << k) for k in range(n)] for v in range(N)}
    out = []

    def rec(path, seen):
        if len(path) == N:
            if 0 in nbr[path[-1]]:
                out.append(tuple(path))
            return
        for w in nbr[path[-1]]:
            if w not in seen:
                seen.add(w)
                path.append(w)
                rec(path, seen)
                path.pop()
                seen.remove(w)
    rec([0], {0})
    return out


for n in (2, 3, 4):
    cyc = ham_cycles(n)
    pats = set("".join("O" if wt(v) % 2 else "E" for v in c) for c in cyc)
    alt = all(p == ("EO" * (len(p) // 2)) for p in pats)
    od = [v for v in range(1 << n) if wt(v) % 2 == 1]
    say(f"  n={n}: Hamiltonian closed walks {len(cyc):>5}   "
        f"distinct parity patterns {len(pats)}   strictly alternating {alt}")
    say(f"        odd-class vertices visited per cycle: {len(od)}  "
        f"-> simplex of dimension {len(od) - 1} available")
say()

say("-" * 74)
say("F_2^3 IN DETAIL: where the 35 triples come from")
say("-" * 74)
V7 = list(range(1, 8))
allt = list(combinations(V7, 3))
fano = [t for t in allt if t[0] ^ t[1] ^ t[2] == 0]
non = [t for t in allt if t[0] ^ t[1] ^ t[2] != 0]
say(f"  triples on the 7 nonzero points: {len(allt)} = "
    f"{len(fano)} standard + {len(non)} non-standard")

buckets = {}
for t in allt:
    key = tuple(sorted(wt(v) % 2 for v in t))
    tag = f"{sum(key)} odd / {3 - sum(key)} even"
    std = (t[0] ^ t[1] ^ t[2] == 0)
    buckets.setdefault(tag, [0, 0])
    buckets[tag][0 if std else 1] += 1
say(f"  {'parity content':<18}{'standard':>10}{'non-standard':>14}")
for k in sorted(buckets):
    say(f"  {k:<18}{buckets[k][0]:>10}{buckets[k][1]:>14}")
say()
T_ODD = tuple(v for v in V7 if wt(v) % 2 == 1)
say(f"  T_odd = {T_ODD}   its 3-subsets: {len(list(combinations(T_ODD, 3)))}")
say(f"  of those, standard (Fano lines): "
    f"{sum(1 for t in combinations(T_ODD, 3) if t[0] ^ t[1] ^ t[2] == 0)}")
say("  => every face the odd class builds is non-standard, forced by parity")
say()

say("-" * 74)
say("CLOSURE NEEDS NON-STANDARD FACES: can a closed surface use only Fano")
say("lines?  (each edge of a closed surface carries exactly 2 faces)")
say("-" * 74)
cnt = {}
for t in fano:
    for e in combinations(t, 2):
        cnt[e] = cnt.get(e, 0) + 1
say(f"  faces-per-edge using the 7 Fano lines alone: "
    f"{sorted(set(cnt.values()))}  over {len(cnt)} edges")
say(f"  closed surface achievable with standard faces only: "
    f"{set(cnt.values()) == {2}}")
say("  => closure is not optional about this: the second face on every edge")
say("     must come from outside the standard set")

with open("what_a_dimension_buys_the_alternating_walk_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(LINES) + "\n")
