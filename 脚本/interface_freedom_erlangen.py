#!/usr/bin/env python3
"""
interface_freedom_erlangen.py

QUESTION
  A claim made in session but never tested: "the angular freedom of an interface in
  dimension n equals n-1; 0D has no slot for an interface at all; 2D is where a choice
  first appears, hence where a criterion (max angular equipartition) is first needed."
  The corpus supplies no such table. This script tests it.

OPERATIONALISATION (input, not result)
  "Angular freedom" is meaningless until a group is named -- under the full orthogonal
  group every hyperplane through the origin is equivalent, so the count is always 1 and
  "max equipartition" cannot single anything out. The claim is therefore restated:

      interface        := hyperplane through the origin, given by its normal up to sign
      candidate set    := the reflection hyperplanes of the coordinate frame,
                          i.e. the root hyperplanes of B_n: normals e_i and e_i +- e_j
      "how many kinds" := number of orbits of the acting group on that set

  Three group assignments are compared. Which one the claim intends is NOT decided here.

ARMS (mutually independent)
  ARM 1  B_n = signed permutations (full symmetry of the coordinate frame), orbit count
  ARM 2  S_n = permutations only (no sign flips), orbit count -- sensitivity to the group
  ARM 3  orbit representative fingerprints (normal-vector support size and entry multiset)
         computed WITHOUT any group action, purely as an invariant of each hyperplane;
         two hyperplanes with different fingerprints cannot be in one orbit. ARM 3 can
         lower-bound the orbit count independently of ARMs 1-2.

FALSIFICATION ARM
  Prediction on record before running: ARM 1 returns exactly 1 orbit at n=1 and exactly
  2 orbits for every n >= 2. A run returning 2 orbits at n=1, or a count that keeps
  growing with n, kills the claim. Report either outcome as-is.

SCOPE
  Coordinate frame fixed and part of the structure. Under a group transitive on
  hyperplanes (e.g. O(n)) the answer is 1 for all n and the notion of a distinguished
  "bisector" does not exist -- that is a theorem about O(n), stated not computed, and is
  recorded here as the boundary of the claim, not as an arm.
"""

from itertools import permutations, product, combinations


def normals(n):
    """B_n root hyperplane normals, one representative per hyperplane (sign-normalised)"""
    out = set()
    for i in range(n):
        v = [0] * n
        v[i] = 1
        out.add(tuple(v))
    for i, j in combinations(range(n), 2):
        for s in (1, -1):
            v = [0] * n
            v[i] = 1
            v[j] = s
            out.add(canon(tuple(v)))
    return sorted(out)


def canon(v):
    """representative of +-v : first nonzero entry made positive"""
    for x in v:
        if x != 0:
            return tuple(y if x > 0 else -y for y in v)
    return v


def group_Bn(n):
    """signed permutations as maps on coordinate vectors"""
    return [(pi, t) for pi in permutations(range(n)) for t in product([1, -1], repeat=n)]


def group_Sn(n):
    return [(pi, tuple([1] * n)) for pi in permutations(range(n))]


def act(g, v):
    pi, t = g
    n = len(v)
    out = [0] * n
    for i in range(n):
        out[pi[i]] = v[i] * t[pi[i]]
    return canon(tuple(out))


def orbits(G, X):
    X = set(X)
    seen, out = set(), []
    for v in sorted(X):
        if v in seen:
            continue
        orb = {act(g, v) for g in G}
        orb &= X
        out.append(sorted(orb))
        seen |= orb
    return out


def fingerprint(v):
    """group-free invariant of a hyperplane: support size + sorted |entries|"""
    supp = sum(1 for x in v if x != 0)
    return (supp, tuple(sorted(abs(x) for x in v if x != 0)))


print("=" * 80)
print("ARM 1 / ARM 2 / ARM 3 -- kinds of coordinate-frame interface in dimension n")
print("=" * 80)
print("%-4s %-10s %-12s %-12s %-14s" % ("n", "#hyperpl", "ARM1 B_n", "ARM2 S_n", "ARM3 fprints"))
arm1 = {}
for n in range(1, 6):
    X = normals(n)
    o1 = orbits(group_Bn(n), X)
    o2 = orbits(group_Sn(n), X) if n <= 5 else None
    fp = len({fingerprint(v) for v in X})
    arm1[n] = len(o1)
    print("%-4d %-10d %-12d %-12d %-14d" % (n, len(X), len(o1), len(o2), fp))

print()
print("=" * 80)
print("ARM 1 orbit representatives (what the kinds actually are)")
print("=" * 80)
for n in range(1, 5):
    X = normals(n)
    for orb in orbits(group_Bn(n), X):
        print("n=%d  size=%-4d rep=%-18s  %s"
              % (n, len(orb), str(orb[0]),
                 "axis cut (x_i = 0)" if fingerprint(orb[0])[0] == 1 else "bisector (x_i = +-x_j)"))
    print()

print("=" * 80)
print("FALSIFICATION ARM")
print("=" * 80)
pred = {1: 1, 2: 2, 3: 2, 4: 2, 5: 2}
fails = [n for n in pred if arm1[n] != pred[n]]
print("prediction on record : n=1 -> 1 orbit ; n>=2 -> exactly 2 orbits")
print("measured             : %s" % {n: arm1[n] for n in sorted(arm1)})
print("VERDICT              : %s" % ("PASS -- prediction held on 5/5"
                                     if not fails else "FAIL at n=%s" % fails))

print()
print("=" * 80)
print("READOUT")
print("=" * 80)
print("1. The count is group-dependent: B_n gives 2 kinds for n>=2, S_n gives 3 (sign")
print("   flips are exactly what fuses x_i - x_j with x_i + x_j). Under a group")
print("   transitive on hyperplanes the count is 1 and no bisector is distinguished.")
print("2. At n=1 there is one hyperplane and one kind: no choice exists to be made.")
print("3. n=2 is the first dimension where two kinds coexist -- the first place a")
print("   criterion is needed to pick between 'cut along an axis' and 'cut on the")
print("   bisector'. This is the tested content of the claim.")
print("4. At n=0 the candidate set is empty: there is no hyperplane, hence no interface")
print("   slot. Not a degenerate value -- an empty set.")
print()
print("SCOPE: the coordinate frame is part of the structure and is an input. Nothing here")
print("licenses a statement about interfaces under a frame-free group.")
