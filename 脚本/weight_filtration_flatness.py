#!/usr/bin/env python3
"""
weight_filtration_flatness.py

QUESTION
  Two orbit structures were placed side by side: B_n acting on {0,+1,-1}^n (orbits =
  Hamming weight, no splitting) and GL(3,F2) acting on F2^7 = configurations on the
  Fano points (S0-chain 1b.21: ten orbits, eight fixed by weight, w=3 and w=4 each
  splitting). V asks whether these are (a) regions at different filtration DEPTHS on
  one and the same flag, or (b) both FLAT -- a probe moving freely inside a layer, one
  S0 reaching the layer, no extra S0 charged for picking an element inside it.

OPERATIONALISATION (input, not result)
  flag       := the weight filtration F_1 subset F_2 subset ... , F_k = weight <= k
  depth      := number of levels of that filtration
  flat layer := the acting group is transitive on the whole level, i.e. exactly ONE
                orbit sits at that weight. Then "which element inside the layer" is a
                frame choice, carrying no invariant, hence no S0 charge.
  charge     := log2(number of orbits at that weight) bits -- the invariant cost of
                locating an element once its layer is known. Flat <=> charge 0.

ARMS (mutually independent)
  ARM 1  orbit computation on each side, tabulated BY WEIGHT
  ARM 2  per-level flatness and charge, read off ARM 1
  ARM 3  incremental reading: does moving one level up correspond to exactly one added
         binary distinction? Computed from level membership alone, no group action.

FALSIFICATION ARM
  Predictions on record: B_n side splits at NO weight (flat everywhere).
  Fano side splits at EXACTLY w=3 and w=4 and nowhere else, with sizes 7/28 and 7/28,
  and total orbit count 10. A B_n side that splits, or a Fano side splitting elsewhere,
  kills the reading. Report either outcome as-is.

SCOPE
  B_n side: entries confined to {0,+1,-1}, normals taken up to sign, coordinate frame
  an input. Fano side: F2^7 with GL(3,F2) permuting the seven Fano points. The two live
  on different spaces; only the STATUS of one shared invariant (Hamming weight) is
  compared. No identification of the two spaces is asserted.
"""

from itertools import permutations, product, combinations


def canon(v):
    for x in v:
        if x != 0:
            return tuple(y if x > 0 else -y for y in v)
    return v


def bn_space(n):
    return sorted({canon(v) for v in product([0, 1, -1], repeat=n) if any(v)})


def bn_group(n):
    return [(pi, t) for pi in permutations(range(n)) for t in product([1, -1], repeat=n)]


def bn_act(g, v):
    pi, t = g
    out = [0] * len(v)
    for i in range(len(v)):
        out[pi[i]] = v[i] * t[pi[i]]
    return canon(tuple(out))


def weight(v):
    return sum(1 for x in v if x != 0)


# ---- Fano side: GL(3,F2) permutes the 7 nonzero vectors of F2^3 ----
def gl3_point_perms():
    pts = list(range(1, 8))
    idx = {p: i for i, p in enumerate(pts)}
    perms = set()
    for entries in product([0, 1], repeat=9):
        M = [entries[0:3], entries[3:6], entries[6:9]]
        img = []
        for p in pts:
            b = [(p >> k) & 1 for k in range(3)]
            out = 0
            for r in range(3):
                s = 0
                for c in range(3):
                    s ^= M[r][c] & b[c]
                out |= s << r
            img.append(out)
        if sorted(img) == pts:
            perms.add(tuple(idx[x] for x in img))
    return perms


def fano_space():
    return list(product([0, 1], repeat=7))


def fano_act(g, v):
    out = [0] * 7
    for i in range(7):
        out[g[i]] = v[i]
    return tuple(out)


def orbits(G, X, act):
    X = set(X)
    seen, out = set(), []
    for v in sorted(X):
        if v in seen:
            continue
        orb = {act(g, v) for g in G} & X
        out.append(sorted(orb))
        seen |= orb
    return out


from math import log2

print("=" * 84)
print("ARM 1 / ARM 2 -- orbits tabulated by weight, and the per-level charge")
print("=" * 84)

print("\n[B_n side]  {0,+1,-1}^n mod sign, group = signed permutations")
print("%-4s %-8s %-28s %-12s" % ("n", "weight", "orbit sizes at that weight", "charge(bit)"))
bn_splits = []
for n in (3, 4, 5):
    X = bn_space(n)
    G = bn_group(n)
    obs = orbits(G, X, bn_act)
    for w in range(1, n + 1):
        here = [len(o) for o in obs if weight(o[0]) == w]
        ch = log2(len(here)) if here else 0.0
        if len(here) > 1:
            bn_splits.append((n, w))
        print("%-4d %-8d %-28s %-12.4f" % (n, w, str(here), ch))
    print()

print("[Fano side]  F2^7, group = GL(3,F2) permuting the seven Fano points")
G = gl3_point_perms()
X = fano_space()
obs = orbits(G, X, fano_act)
print("|GL(3,F2)| as point permutations = %d ; total orbits = %d" % (len(G), len(obs)))
print("%-8s %-28s %-12s %s" % ("weight", "orbit sizes at that weight", "charge(bit)", "flat?"))
fano_splits = []
total_charge = 0.0
for w in range(0, 8):
    here = sorted(len(o) for o in obs if sum(o[0]) == w)
    ch = log2(len(here)) if here else 0.0
    if len(here) > 1:
        fano_splits.append(w)
    print("%-8d %-28s %-12.4f %s" % (w, str(here), ch, "yes" if len(here) == 1 else "NO"))

print()
print("=" * 84)
print("ARM 3 -- incremental reading: cost of moving one level up")
print("=" * 84)
print("B_n side  : level k -> k+1 is 'switch on one further coordinate' = exactly one")
print("            binary distinction. Absolute addressing of a level among n costs")
print("            ceil(log2 n) bits, not one. Both readings reported, they differ.")
print("Fano side : same incremental step, but at w=3 and w=4 the level itself is not")
print("            a single orbit, so arriving at the level does not locate the element.")

print()
print("=" * 84)
print("FALSIFICATION ARM")
print("=" * 84)
print("predicted : B_n splits nowhere ; Fano splits exactly at w=3,4 ; 10 orbits total")
print("measured  : B_n splits at %s ; Fano splits at %s ; %d orbits total"
      % (bn_splits if bn_splits else "nowhere", fano_splits, len(obs)))
ok = (not bn_splits) and fano_splits == [3, 4] and len(obs) == 10
print("VERDICT   : %s" % ("PASS -- all three predictions held" if ok else "FAIL"))

print()
print("=" * 84)
print("READOUT")
print("=" * 84)
print("1. Both sides carry the SAME flag: the Hamming weight filtration. Neither is")
print("   flatter or deeper 'as a flag' -- depth is n+1 vs 8, i.e. just the dimension.")
print("2. The two differ in LAYER FLATNESS, not in flag identity:")
print("   B_n  : every level is one orbit -> charge 0 everywhere -> flat.")
print("   Fano : levels 3 and 4 carry two orbits each -> charge 1 bit at each ->")
print("          a probe cannot move freely inside those two layers.")
print("3. So the answer is neither of the two offered options: same flag, same kind of")
print("   filtration, differing only in whether individual layers are transitive.")
print("4. Total invariant surcharge on the Fano side sits entirely in those two layers.")
print()
print("SCOPE: different spaces; only the status of the shared invariant is compared.")
