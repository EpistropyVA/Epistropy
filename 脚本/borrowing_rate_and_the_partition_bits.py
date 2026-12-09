"""Borrowing rate for capacity, and the partition-bit account of buying connectivity.

Scope.  Graphs on labelled vertex sets, F2 coefficients, capacity read as
dim ker d_1 from the boundary matrix (not from the Euler formula).

Context.  '谱序列 §8.1' records the growth law
    #S0 = (#points - 1) + dim ker d_1
measured on K7 as 21 = 6 + 15, with every step of a random edge order falling
into exactly one of two types: (delta connectivity, delta capacity) in
{(1,0), (0,1)}.  '§8.5' records two ways of covering the 4.907-bit wholeness
declaration without raising the dimension: take in the eighth point (edges
21 -> 28, capacity 15 -> 21, gain 6 bits) or re-register an existing edge
(capacity 15 -> 16, gain 1 bit); a control arm records that adding an isolated
point leaves capacity unchanged.

Two claims are on trial.

CLAIM A (derivation, not a new reading).  The recorded '+6 bits' for taking in
the eighth point is a corollary of the growth law: the eighth point brings 7
new edges, of which 1 buys connectivity and 6 each add one slot.

CLAIM B (new quantity, never measured in the tree).  Reading the connectivity
purchase as 'produces 0 bits' is wrong.  Zero is log2(1): the endpoint has one
block.  What each connectivity step actually does is destroy distinction --
the question 'which block is this element in' loses possibilities.  Over the
whole run the destroyed amount should be log2(#initial blocks).

GATE G1 (control, must reproduce §8.1).  K7 must give 21 = 6 + 15.

GATE G2 (search).  K7 -> K8 by adding the eighth point's seven edges in random
orders; the step-type multiset is recorded.  The arm can report 1+6, some other
split, or order dependence.

GATE G3 (search, new quantity).  Along a random edge order the number of
connected components c is recorded at every step, together with log2(c).  The
total drop in log2(c) is compared with log2(#points).  The arm reports the
measured total; it is not forced to match.

GATE G4 (search).  Three borrowing moves are priced side by side: adding an
isolated point, re-registering an existing edge, and taking in the eighth point
with all seven of its edges.

GATE G5 (control, MUST BREAK a claim made in conversation).  The claim under
test is 'the gain depends only on how many edges are brought in, not on which
level they are borrowed from'.  Two moves that bring in the same number of
edges are compared: three new edges among existing points, versus three new
points each carrying one edge.  If the claim held, both would give the same
capacity gain.  This arm is expected to FAIL the claim.

GATE G6 (control, must break).  The capacity routine is fed a graph with a
repeated edge; capacity must rise with no new vertex connected.
"""

import itertools
import math
import random

# ---------------------------------------------------------------- primitives


def rank_f2(rows, ncols):
    """Rank over F2 of a list of int bitmasks, each of width ncols."""
    rows = [r for r in rows if r]
    rank = 0
    pivots = []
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
        pivots.append(p)
        rows = [r ^ p if (r & bit) else r for r in rows]
        rank += 1
    return rank


def capacity(nverts, edges):
    """dim ker d_1 over F2, computed from the boundary matrix d_1: C_1 -> C_0.

    Columns are edges, rows are vertices.  Each edge column is the bitmask of
    its two endpoints.  Parallel edges are kept as distinct columns.
    """
    cols = [(1 << a) | (1 << b) for (a, b) in edges]
    r = rank_f2(list(cols), nverts)
    return len(edges) - r


def components(nverts, edges):
    parent = list(range(nverts))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return len({find(v) for v in range(nverts)})


def connectivity_bought(nverts, edges):
    return nverts - components(nverts, edges)


def complete_edges(n):
    return [(a, b) for a, b in itertools.combinations(range(n), 2)]


def step_profile(nverts, edge_order, start_edges=()):
    """Walk an edge order, recording (delta connectivity, delta capacity)."""
    edges = list(start_edges)
    conn = connectivity_bought(nverts, edges)
    cap = capacity(nverts, edges)
    profile = {}
    trace = []
    for e in edge_order:
        edges.append(e)
        c2 = connectivity_bought(nverts, edges)
        k2 = capacity(nverts, edges)
        key = (c2 - conn, k2 - cap)
        profile[key] = profile.get(key, 0) + 1
        trace.append((e, key, components(nverts, edges)))
        conn, cap = c2, k2
    return profile, trace, conn, cap


def banner(title):
    print()
    print("-" * 74)
    print(title)
    print("-" * 74)


print("=" * 74)
print("BORROWING RATE FOR CAPACITY, AND THE PARTITION-BIT ACCOUNT")
print("=" * 74)

# ------------------------------------------------------------------ GATE G1
banner("GATE G1 (control, must reproduce 谱序列 §8.1 on K7)")

E7 = complete_edges(7)
c7 = connectivity_bought(7, E7)
k7 = capacity(7, E7)
print("  K7:  #S0 = %d   connectivity bought = %d   capacity = %d" % (len(E7), c7, k7))
print("  recorded 21 = 6 + 15 ->", (len(E7), c7, k7) == (21, 6, 15))
G1 = (len(E7), c7, k7) == (21, 6, 15)
print("G1:", "PASS" if G1 else "FAIL")

# ------------------------------------------------------------------ GATE G2
banner("GATE G2 (search): K7 -> K8, adding the eighth point's seven edges")

new_edges = [(v, 7) for v in range(7)]
profiles = []
for seed in range(5):
    rng = random.Random(seed)
    order = new_edges[:]
    rng.shuffle(order)
    prof, _, conn, cap = step_profile(8, order, start_edges=E7)
    profiles.append(prof)
    print("  seed %d : step types -> %s   (then conn=%d, cap=%d)"
          % (seed, dict(sorted(prof.items())), conn, cap))

expected = {(1, 0): 1, (0, 1): 6}
G2 = all(p == expected for p in profiles)
print("  predicted {(1,0):1, (0,1):6} on every order ->", G2)
E8 = E7 + new_edges
print("  K8:  #S0 = %d   connectivity = %d   capacity = %d"
      % (len(E8), connectivity_bought(8, E8), capacity(8, E8)))
print("  capacity gain from taking in the eighth point = %d"
      % (capacity(8, E8) - k7))
print("G2:", "PASS" if G2 else "FAIL")

# ------------------------------------------------------------------ GATE G3
banner("GATE G3 (search, NEW QUANTITY): bits destroyed by buying connectivity")

for nv, edges, label in ((7, E7, "K7"), (8, E8, "K8")):
    for seed in range(3):
        rng = random.Random(100 + seed)
        order = edges[:]
        rng.shuffle(order)
        cur = []
        bits = math.log2(components(nv, cur))
        destroyed = 0.0
        produced = 0
        for e in order:
            before_c = components(nv, cur)
            before_k = capacity(nv, cur)
            cur.append(e)
            after_c = components(nv, cur)
            after_k = capacity(nv, cur)
            if after_c < before_c:
                destroyed += math.log2(before_c) - math.log2(after_c)
            produced += after_k - before_k
        print("  %s seed %d : bits destroyed = %.6f   slots produced = %d   log2(%d) = %.6f"
              % (label, seed, destroyed, produced, nv, math.log2(nv)))
    print()
print("  reading: the destroyed total is the starting 'which block' uncertainty;")
print("  the produced total is capacity.  They are different signs of one ledger.")

# ------------------------------------------------------------------ GATE G4
banner("GATE G4 (search): three borrowing moves, priced side by side")

rows = []
# move 1: isolated point
rows.append(("add an isolated point (7 -> 8 verts, no edge)",
             capacity(8, E7) - k7,
             connectivity_bought(8, E7) - c7))
# move 2: re-register an existing edge
rows.append(("re-register one existing edge",
             capacity(7, E7 + [E7[0]]) - k7,
             connectivity_bought(7, E7 + [E7[0]]) - c7))
# move 3: eighth point with all seven edges
rows.append(("take in the eighth point with its 7 edges",
             capacity(8, E8) - k7,
             connectivity_bought(8, E8) - c7))

print("  %-46s %10s %10s" % ("move", "d capacity", "d conn"))
for name, dk, dc in rows:
    print("  %-46s %10d %10d" % (name, dk, dc))
print()
print("  CLAIM A check: 7 new S0 = 1 connectivity + 6 capacity ->",
      rows[2][1] == 6 and rows[2][2] == 1)
G4 = rows[0][1] == 0 and rows[1][1] == 1 and rows[2][1] == 6
print("G4:", "PASS" if G4 else "FAIL")

# ------------------------------------------------------------------ GATE G5
banner("GATE G5 (control, MUST BREAK the conversational claim)")

print("  claim under test: 'the gain depends only on how many edges are")
print("  brought in, not on which level they are borrowed from'")
print()

# arm a: three new edges among existing points -- start from a spanning tree
tree = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
extra = [(0, 2), (0, 3), (0, 4)]
cap_a0 = capacity(7, tree)
cap_a1 = capacity(7, tree + extra)
print("  arm A: 3 new edges among existing points   capacity %d -> %d  (gain %d)"
      % (cap_a0, cap_a1, cap_a1 - cap_a0))

# arm b: three new points, each carrying one edge
tree_b = tree[:]
new_pts = [(0, 7), (0, 8), (0, 9)]
cap_b0 = capacity(10, tree_b)
cap_b1 = capacity(10, tree_b + new_pts)
print("  arm B: 3 new points, one edge each         capacity %d -> %d  (gain %d)"
      % (cap_b0, cap_b1, cap_b1 - cap_b0))

same = (cap_a1 - cap_a0) == (cap_b1 - cap_b0)
print()
print("  same edge count, same gain? ->", same)
print("  VERDICT on the claim:", "SURVIVES" if same else "FALSIFIED")
print("  (expected: FALSIFIED -- edges that connect new points buy connectivity,")
print("   which produces no capacity.  The correct statement is: the gain equals")
print("   the number of brought-in edges MINUS the number of new components merged.)")
G5 = not same
print("G5 (arm did its job):", "PASS" if G5 else "FAIL")

# ------------------------------------------------------------------ GATE G6
banner("GATE G6 (control, must break): repeated edge")

doubled = E7 + [E7[0]]
print("  K7 + one repeated edge:  capacity %d -> %d   connectivity %d -> %d"
      % (k7, capacity(7, doubled), c7, connectivity_bought(7, doubled)))
G6 = capacity(7, doubled) == k7 + 1 and connectivity_bought(7, doubled) == c7
print("G6:", "PASS" if G6 else "FAIL")

banner("SUMMARY")
for name, ok in (("G1", G1), ("G2", G2), ("G4", G4), ("G5", G5), ("G6", G6)):
    print("  %s: %s" % (name, "PASS" if ok else "FAIL"))
