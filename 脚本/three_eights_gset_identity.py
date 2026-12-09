#!/usr/bin/env python3
"""
three_eights_gset_identity.py

QUESTION
  The corpus records three decompositions of the cardinal 8:
    (i)   8 = 7 + 1   Fano points plus the additive identity   [S0-chain 1b.10, "element ledger"]
    (ii)  8 = 2^3     SC vertex sign choices (+-,+-,+-)        [S0-chain 1b.10, "bit ledger"]
    (iii) 8 = 4 x 2   virtual-4D directions, 4 axes x 2 senses [boundary-tomography L113]
  S0-chain 1b.10 already forbids merging (i) with (ii). This script tests whether ANY two
  of the three are the same object.

OPERATIONALISATION (input, not result)
  "Same object" := isomorphic as G-sets, i.e. the two symmetry groups are CONJUGATE
  subgroups of S_8. Bare cardinality is never used as evidence.
  Group assigned to each decomposition:
    (i)   GL(3,F2) acting linearly on F2^3            -- fixes 000, order 168
    (ii)  Oh = (Z2)^3 : S3 acting on {+-1}^3          -- order 48
    (iii) B4 = (Z2)^4 : S4 acting on {+-e1..+-e4}     -- order 384
  A different group assignment yields a different verdict. Recorded as scope.

THREE ARMS, mutually independent
  ARM 1  order, orbit decomposition, point-stabiliser order, permutation rank
  ARM 2  invariant block systems (2 blocks of 4; 4 blocks of 2)
  ARM 3  exhaustive conjugacy search over all 40320 elements of S_8
  ARM 1 and ARM 2 each refute identity without ARM 3; ARM 3 exhibits a conjugator
  if one exists. FALSIFICATION ARM: at least one pairwise verdict is expected to be
  NOT-CONJUGATE. An all-conjugate run must be read as a defect, not a finding.
"""

from itertools import permutations, product, combinations

N = 8
IDENT = tuple(range(N))

def compose(g, h):
    return tuple(g[h[i]] for i in range(N))

def closure(gens):
    G = {IDENT}
    frontier = [IDENT]
    while frontier:
        g = frontier.pop()
        for h in gens:
            k = compose(h, g)
            if k not in G:
                G.add(k)
                frontier.append(k)
    return G

# ---------- (i) GL(3,F2) on F2^3, points 0..7 as bit patterns ----------
def bits(v):
    return [(v >> k) & 1 for k in range(3)]

def apply_matrix(M, v):
    b = bits(v)
    out = 0
    for r in range(3):
        s = 0
        for c in range(3):
            s ^= M[r][c] & b[c]
        out |= s << r
    return out

def gl3f2():
    perms = set()
    for entries in product([0, 1], repeat=9):
        M = [list(entries[0:3]), list(entries[3:6]), list(entries[6:9])]
        img = [apply_matrix(M, v) for v in range(8)]
        if len(set(img)) == 8:
            perms.add(tuple(img))
    return perms

# ---------- (ii) Oh = translations Z2^3 semidirect S3 on F2^3 ----------
def perm_bits(v, pi):
    b = bits(v)
    out = 0
    for k in range(3):
        out |= b[pi[k]] << k
    return out

def oh_group():
    perms = set()
    for pi in permutations(range(3)):
        for s in range(8):
            perms.add(tuple(perm_bits(v, pi) ^ s for v in range(8)))
    return perms

# ---------- (iii) B4 on {+-e1..+-e4}; point (i,sign) -> index 2*i+sign ----------
def b4_group():
    perms = set()
    for pi in permutations(range(4)):
        for t in product([0, 1], repeat=4):
            img = []
            for idx in range(8):
                ax, sg = divmod(idx, 2)
                nax = pi[ax]
                img.append(2 * nax + (sg ^ t[nax]))
            perms.add(tuple(img))
    return perms

# ---------- ARM 1 ----------
def orbits(G):
    seen, out = set(), []
    for p in range(N):
        if p in seen:
            continue
        orb = sorted({g[p] for g in G})
        out.append(orb)
        seen.update(orb)
    return out

def stabiliser_order(G, p=0):
    return sum(1 for g in G if g[p] == p)

def rank(G):
    """number of G-orbits on ordered pairs (permutation rank)"""
    pairs = {(a, b) for a in range(N) for b in range(N)}
    seen, cnt = set(), 0
    for pr in sorted(pairs):
        if pr in seen:
            continue
        cnt += 1
        seen.update({(g[pr[0]], g[pr[1]]) for g in G})
    return cnt

# ---------- ARM 2 ----------
def invariant_splits_4_4(G):
    found = []
    for c in combinations(range(1, N), 3):
        A = frozenset((0,) + c)
        B = frozenset(set(range(N)) - A)
        ok = all(frozenset(g[x] for x in A) in (A, B) for g in G)
        if ok:
            found.append((sorted(A), sorted(B)))
    return found

def invariant_matchings(G):
    """partitions into 4 blocks of size 2, invariant under G"""
    def matchings(pts):
        if not pts:
            yield []
            return
        a = pts[0]
        for i in range(1, len(pts)):
            b = pts[i]
            rest = pts[1:i] + pts[i + 1:]
            for m in matchings(rest):
                yield [(a, b)] + m
    found = []
    for m in matchings(list(range(N))):
        blocks = {frozenset(p) for p in m}
        ok = all({frozenset(g[x] for x in blk) for blk in blocks} == blocks for g in G)
        if ok:
            found.append(sorted(tuple(sorted(b)) for b in blocks))
    return found

# ---------- ARM 3 ----------
def conjugate_search(G, H):
    if len(G) != len(H):
        return ("NOT-CONJUGATE", "order differs: %d vs %d" % (len(G), len(H)))
    for s in permutations(range(N)):
        sinv = [0] * N
        for i, v in enumerate(s):
            sinv[v] = i
        sinv = tuple(sinv)
        if all(compose(compose(s, g), sinv) in H for g in G):
            return ("CONJUGATE", "witness sigma = %s" % (s,))
    return ("NOT-CONJUGATE", "exhausted all 40320 elements of S_8")

# ---------- run ----------
CASES = [
    ("(i)  8=7+1   Fano+identity   GL(3,F2)", gl3f2()),
    ("(ii) 8=2^3   SC sign vectors Oh", oh_group()),
    ("(iii)8=4x2   virtual-4D dirs B4", b4_group()),
]

print("=" * 78)
print("ARM 1 -- order / orbits / stabiliser / rank")
print("=" * 78)
for name, G in CASES:
    print("%-40s |G|=%-4d orbits=%-22s stab(0)=%-3d rank=%d"
          % (name, len(G), str([len(o) for o in orbits(G)]), stabiliser_order(G), rank(G)))

print()
print("=" * 78)
print("ARM 2 -- invariant block systems")
print("=" * 78)
for name, G in CASES:
    s44 = invariant_splits_4_4(G)
    m22 = invariant_matchings(G)
    print("%-40s 4+4 splits=%-2d   2x4 matchings=%d" % (name, len(s44), len(m22)))
    for a, b in s44:
        print("      split: %s | %s" % (a, b))
    for m in m22:
        print("      matching: %s" % (m,))

print()
print("=" * 78)
print("ARM 3 -- exhaustive conjugacy in S_8")
print("=" * 78)
for (n1, G1), (n2, G2) in combinations(CASES, 2):
    verdict, why = conjugate_search(G1, G2)
    print("%-14s vs %-14s : %-15s (%s)"
          % (n1.split()[0], n2.split()[0], verdict, why))

print()
print("=" * 78)
print("READOUT")
print("=" * 78)
print("Scope: verdicts are about the three GROUP ASSIGNMENTS listed in the header,")
print("not about the numeral 8 and not about any other framework use of 'eight'.")
