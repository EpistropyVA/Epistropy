"""Two decompositions of 21, and what each one is a function of.

Scope.  Graphs on labelled vertex sets; F2 coefficients; the group structure,
where used, is (F2^k, XOR).

Context.  '同名登记 §9' registers four different 21 and closes with a retrieval
gate: before writing 21, say in the same sentence whether it counts group
elements or set elements.  The four are |E(K7)|, the number of Fano flags
(= point pairs = line pairs = pointed lines, four equivariant bijections),
the 21 transvections of GL(3,F2), and |P^2(F4)|.

'谱序列 §8.2' records the label decomposition: the 21 S0 of the Fano
one-skeleton each carry their XOR as a canonical label; the label set is exactly
{1..7} with exactly 3 representatives each, no repeats and no leftovers, and a
control arm records that switching to the a+b label gives 11 labels of sizes
1/2/3, so the uniformity is not a property of just any label.

'谱序列 §8.1' records the supply decomposition: 21 = 6 + 15, the first |V| - 1
S0 buying connectivity at zero bits and every further one adding one slot.

CLAIM under test (raised in conversation).  7 x 3 and 6 + 15 are two
decompositions of the same 21 that answer different questions and cannot be
converted into one another.  Made countable: the supply decomposition is a
function of the GRAPH alone, while the label decomposition is a function of the
GROUP structure on the vertex set; so there must be carriers where one is
defined and uniform and the other is not.

GATE G1 (control, must reproduce §9).  On PG(2,2): the number of flags, the
number of point pairs, and the number of transvections in GL(3,F2) must all
come out 21, and |GL(3,F2)| must come out 168.

GATE G2 (control, must reproduce §8.1 and §8.2 on K7).  21 = 6 + 15 and
21 = 7 x 3 must both hold, and the a+b control must give 11 labels of sizes
1/2/3.

GATE G3 (search).  The same two readings on the F2^k family for k = 3, 4, 5,
i.e. the complete graph on all of F2^k.  Reported: both decompositions side by
side.  If they track each other on this family, the family is too special to
separate them.

GATE G4 (search, the separator).  Random connected subgraphs of K8 are sampled.
For each, the supply decomposition is checked (does |E| = connectivity + capacity
still hold) and the label distribution is checked (is it still uniform).  The arm
reports the two hit rates.

GATE G5 (control, must break).  A vertex set with a Z/7 structure instead of an
F2^3 one, labelled by a + b mod 7, must break the uniformity while leaving the
supply decomposition untouched.
"""

import itertools
import random
from collections import Counter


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


def supply(vertices, edges):
    """Return (#S0, connectivity bought, capacity) -- a pure graph reading."""
    vs = sorted(vertices)
    vi = {v: i for i, v in enumerate(vs)}
    parent = list(range(len(vs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(vi[a]), find(vi[b])
        if ra != rb:
            parent[ra] = rb
    comps = len({find(i) for i in range(len(vs))})
    conn = len(vs) - comps
    cols = [(1 << vi[a]) | (1 << vi[b]) for a, b in edges]
    cap = len(edges) - rank_f2(list(cols), len(vs))
    return len(edges), conn, cap


def xor_labels(edges):
    return Counter(a ^ b for a, b in edges)


def banner(t):
    print()
    print("-" * 74)
    print(t)
    print("-" * 74)


print("=" * 74)
print("TWO DECOMPOSITIONS OF 21: WHAT EACH ONE IS A FUNCTION OF")
print("=" * 74)

# ------------------------------------------------------------------ GATE G1
banner("GATE G1 (control, must reproduce 同名登记 §9)")

pts = list(range(1, 8))
lines = [tuple(sorted(t)) for t in itertools.combinations(pts, 3)
         if t[0] ^ t[1] ^ t[2] == 0]
flags = [(p, L) for L in lines for p in L]
pairs = list(itertools.combinations(pts, 2))

mats = []
for bits in range(512):
    m = [[(bits >> (3 * r + c)) & 1 for c in range(3)] for r in range(3)]
    rows = [sum(m[r][c] << c for c in range(3)) for r in range(3)]
    if rank_f2(list(rows), 3) == 3:
        mats.append(tuple(rows))


def apply_mat(m, v):
    out = 0
    for c in range(3):
        if v >> c & 1:
            for r in range(3):
                if m[r] >> c & 1:
                    out ^= 1 << r
    return out


def is_transvection(m):
    """m != I, (m - I) has rank 1, and (m - I)^2 = 0 over F2."""
    ident = (1, 2, 4)
    if m == ident:
        return False
    diff = [m[r] ^ ident[r] for r in range(3)]
    if rank_f2(list(diff), 3) != 1:
        return False
    for v in range(8):
        w = 0
        for c in range(3):
            if v >> c & 1:
                for r in range(3):
                    if diff[r] >> c & 1:
                        w ^= 1 << r
        u = 0
        for c in range(3):
            if w >> c & 1:
                for r in range(3):
                    if diff[r] >> c & 1:
                        u ^= 1 << r
        if u:
            return False
    return True


trans = [m for m in mats if is_transvection(m)]
print("  |GL(3,F2)|            = %d   (recorded 168)" % len(mats))
print("  Fano lines            = %d   (recorded 7)" % len(lines))
print("  Fano flags            = %d   (recorded 21)" % len(flags))
print("  point pairs           = %d   (recorded 21)" % len(pairs))
print("  transvections         = %d   (recorded 21)" % len(trans))
G1 = (len(mats) == 168 and len(lines) == 7 and len(flags) == 21
      and len(pairs) == 21 and len(trans) == 21)
print("G1:", "PASS" if G1 else "FAIL")

# ------------------------------------------------------------------ GATE G2
banner("GATE G2 (control, must reproduce §8.1 and §8.2 on K7)")

n, conn, cap = supply(pts, pairs)
lab = xor_labels(pairs)
print("  supply : %d = %d + %d   (recorded 21 = 6 + 15)" % (n, conn, cap))
print("  labels : %d labels, sizes %s   (recorded 7 labels of size 3)"
      % (len(lab), sorted(set(lab.values()))))
addlab = Counter((a + b) % 100 for a, b in pairs)
print("  control, a+b label : %d labels, sizes %s   (recorded 11 labels, sizes 1/2/3)"
      % (len(addlab), sorted(set(addlab.values()))))
G2 = ((n, conn, cap) == (21, 6, 15) and len(lab) == 7
      and set(lab.values()) == {3} and len(addlab) == 11
      and set(addlab.values()) == {1, 2, 3})
print("G2:", "PASS" if G2 else "FAIL")

# ------------------------------------------------------------------ GATE G3
banner("GATE G3 (search): the F2^k family, both readings side by side")

print("  %-4s %-8s %-24s %-24s" % ("k", "|V|", "supply  |E| = conn + cap", "labels  count x size"))
for k in (3, 4, 5):
    V = list(range(1 << k))
    E = list(itertools.combinations(V, 2))
    n, c, q = supply(V, E)
    L = xor_labels(E)
    print("  %-4d %-8d %-24s %-24s"
          % (k, len(V), "%d = %d + %d" % (n, c, q),
             "%d x %d" % (len(L), list(set(L.values()))[0])))
print()
print("  on this family both readings are functions of k alone, so the family")
print("  cannot separate them.  G4 does the separating.")

# ------------------------------------------------------------------ GATE G4
banner("GATE G4 (search, THE SEPARATOR): random connected subgraphs of K8")

V8 = list(range(8))
E8 = list(itertools.combinations(V8, 2))
supply_hits = 0
label_hits = 0
trials = 400
sizes_seen = Counter()
for seed in range(trials):
    rng = random.Random(seed)
    m = rng.randint(7, 27)
    while True:
        sub = rng.sample(E8, m)
        _, c, _ = supply(V8, sub)
        if c == 7:  # connected
            break
        m = min(27, m + 1)
    n, c, q = supply(V8, sub)
    if n == c + q:
        supply_hits += 1
    L = xor_labels(sub)
    if len(set(L.values())) == 1 and len(L) == 7:
        label_hits += 1
    sizes_seen[len(set(L.values()))] += 1

print("  %d random connected subgraphs of K8" % trials)
print("  supply decomposition |E| = conn + cap holds : %d / %d" % (supply_hits, trials))
print("  XOR label distribution still uniform        : %d / %d" % (label_hits, trials))
print("  distinct label-size counts seen             :", dict(sorted(sizes_seen.items())))
G4 = supply_hits == trials and label_hits < trials
print()
print("  reading: the supply decomposition survives every graph -- it is a")
print("  function of (|V|, |E|, rank d_1).  The label decomposition survives")
print("  almost none -- it needs the vertex set to BE the group.")
print("G4:", "PASS" if G4 else "FAIL")

# ------------------------------------------------------------------ GATE G5
banner("GATE G5 (control, must break): Z/7 structure with the a+b mod 7 label")

z7 = list(range(7))
z7pairs = list(itertools.combinations(z7, 2))
n5, c5, q5 = supply(z7, z7pairs)
l5 = Counter((a + b) % 7 for a, b in z7pairs)
print("  supply : %d = %d + %d   (unchanged, as predicted)" % (n5, c5, q5))
print("  a+b mod 7 labels : %d labels, sizes %s" % (len(l5), sorted(l5.values())))
G5 = (n5, c5, q5) == (21, 6, 15) and set(l5.values()) != {3}
print("  supply untouched AND uniformity broken:", G5)
print("G5:", "PASS" if G5 else "FAIL")

banner("SUMMARY")
for nm, v in (("G1", G1), ("G2", G2), ("G4", G4), ("G5", G5)):
    print("  %s: %s" % (nm, "PASS" if v else "FAIL"))
print("  G3 is a search arm -- read the table above.")
