\
# -*- coding: utf-8 -*-
"""
Fano plane structures on 7 labeled points {0..6}: S(2,3,7) Steiner systems.
Gates:
 G1: enumerate S7-orbit of standard F0, verify orbit size = 30, verify each is
     valid S(2,3,7), verify orbit-stabilizer (5040/30 = 168), and independently
     verify random valid S(2,3,7) systems found by direct search lie in the orbit.
 G2: compute stabilizer of F0 in S7 by brute force over all 5040 permutations;
     gate: order == 168.
 G3: compute A7-orbits (even permutations, 2520 of them) on the 30 structures;
     gate: exactly 2 orbits of size 15 each.
 G4: verify every ODD permutation swaps the two 15-orbits (setwise); verify
     stabilizer-in-A7 of F0 has order 168, i.e. all 168 stabilizer elements
     are even permutations (PSL(2,7) subset A7) -- report as-is if not.
"""

import itertools
import sys
from itertools import permutations, combinations

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


OUT_PATH = _here("s5_fano30_chirality_orbits_results.txt")

lines = []
def log(s=""):
    lines.append(str(s))

POINTS = tuple(range(7))

# Standard Fano plane F0: lines of PG(2,2) with labeling 1..7 as nonzero vectors
# of GF(2)^3, points labeled 0..6 correspond to binary codes 1..7.
# vector for point p (0-indexed) = binary(p+1) in 3 bits.
def vec(p):
    n = p + 1
    return (n >> 2 & 1, n >> 1 & 1, n & 1)

vecs = {p: vec(p) for p in POINTS}
inv_vecs = {v: p for p, v in vecs.items()}

def xor(a, b):
    return tuple((x ^ y) for x, y in zip(a, b))

lines_set = set()
for a, b in combinations(POINTS, 2):
    va, vb = vecs[a], vecs[b]
    vc = xor(va, vb)
    c = inv_vecs[vc]
    if c != a and c != b:
        triple = frozenset({a, b, c})
        lines_set.add(triple)

F0 = frozenset(lines_set)
log(f"F0 constructed: {len(F0)} lines")
for t in sorted(F0, key=lambda s: sorted(s)):
    log(f"  {sorted(t)}")

def is_valid_S273(structure):
    """structure: frozenset of 7 frozenset-triples. Check every pair covered exactly once."""
    if len(structure) != 7:
        return False
    pair_count = {}
    for triple in structure:
        if len(triple) != 3:
            return False
        for a, b in combinations(sorted(triple), 2):
            pair_count[(a, b)] = pair_count.get((a, b), 0) + 1
    all_pairs = list(combinations(POINTS, 2))
    if len(pair_count) != len(all_pairs):
        return False
    for pr in all_pairs:
        if pair_count.get(pr, 0) != 1:
            return False
    return True

# sanity: F0 itself valid
assert is_valid_S273(F0), "F0 is not a valid S(2,3,7)!"
log("F0 verified as valid S(2,3,7): PASS")
log()

def apply_perm(perm, structure):
    # perm: tuple where perm[i] = image of point i
    new_lines = set()
    for triple in structure:
        new_lines.add(frozenset(perm[x] for x in triple))
    return frozenset(new_lines)

all_perms = list(permutations(POINTS))
log(f"Total permutations in S7: {len(all_perms)} (expect 5040)")

# ---------------- G1: orbit of F0 under S7 ----------------
log("\n===== GATE G1: orbit size and validity =====")
orbit = set()
orbit_reps = {}  # structure -> one perm that produced it (for reference)
for perm in all_perms:
    img = apply_perm(perm, F0)
    if img not in orbit:
        orbit.add(img)
        orbit_reps[img] = perm

orbit_list = list(orbit)
log(f"Orbit size of F0 under S7: {len(orbit_list)} (expect 30)")
g1_size_pass = (len(orbit_list) == 30)
log(f"G1 orbit-size gate: {'PASS' if g1_size_pass else 'FAIL'}")

all_valid = all(is_valid_S273(s) for s in orbit_list)
log(f"All {len(orbit_list)} orbit members valid S(2,3,7): {'PASS' if all_valid else 'FAIL'}")

# orbit-stabilizer check: |S7|/|orbit| should equal stabilizer order (computed independently in G2)
predicted_stab_order = len(all_perms) // len(orbit_list) if len(orbit_list) > 0 else None
log(f"Orbit-stabilizer prediction: |S7|/|orbit| = {len(all_perms)}/{len(orbit_list)} = {predicted_stab_order} (expect 168)")

# Independent cross-check: direct search for a handful of valid S(2,3,7) systems
# by brute force over triple subsets of the 35 possible triples on 7 points,
# and verify they lie in the computed orbit.
log("\n-- Independent direct-search cross-check --")
all_triples = [frozenset(c) for c in combinations(POINTS, 3)]  # 35 triples
log(f"Total possible triples C(7,3) = {len(all_triples)} (expect 35)")

import random
random.seed(12345)

found_valid = []
# Direct search: randomized greedy construction of S(2,3,7) systems, collect a few distinct ones.
attempts = 0
max_attempts = 200000
target_found = 8
while len(found_valid) < target_found and attempts < max_attempts:
    attempts += 1
    # randomized greedy: shuffle triples, greedily add if no pair conflict, need exactly 7 triples covering all 21 pairs
    shuffled = all_triples[:]
    random.shuffle(shuffled)
    chosen = []
    covered = set()
    for t in shuffled:
        prs = list(combinations(sorted(t), 2))
        if any(p in covered for p in prs):
            continue
        chosen.append(t)
        covered.update(prs)
        if len(chosen) == 7:
            break
    if len(chosen) == 7 and len(covered) == 21:
        struct = frozenset(chosen)
        if is_valid_S273(struct):
            if struct not in found_valid:
                found_valid.append(struct)

log(f"Direct random search: attempts={attempts}, distinct valid S(2,3,7) systems found={len(found_valid)}")
all_in_orbit = all(s in orbit for s in found_valid)
log(f"All directly-found valid systems lie in computed S7-orbit: {'PASS' if all_in_orbit else 'FAIL'}")
if not all_in_orbit:
    for s in found_valid:
        if s not in orbit:
            log(f"  NOT IN ORBIT: {sorted([sorted(t) for t in s])}")

g1_pass = g1_size_pass and all_valid and all_in_orbit and (predicted_stab_order == 168)
log(f"\nG1 OVERALL: {'PASS' if g1_pass else 'FAIL'}")

# ---------------- G2: stabilizer of F0 in S7 ----------------
log("\n===== GATE G2: stabilizer of F0 in S7 =====")
stabilizer = []
for perm in all_perms:
    if apply_perm(perm, F0) == F0:
        stabilizer.append(perm)

log(f"Stabilizer size (brute force over all 5040 perms): {len(stabilizer)} (expect 168)")
g2_pass = (len(stabilizer) == 168)
log(f"G2 gate: {'PASS' if g2_pass else 'FAIL'}")

# ---------------- G3: A7-orbits (even permutations) on the 30 structures ----------------
log("\n===== GATE G3: A7-orbit split of the 30 structures =====")

def perm_sign(perm):
    # compute parity via counting inversions / cycle decomposition
    n = len(perm)
    visited = [False]*n
    sign = 1
    for i in range(n):
        if visited[i]:
            continue
        cycle_len = 0
        j = i
        while not visited[j]:
            visited[j] = True
            j = perm[j]
            cycle_len += 1
        if cycle_len % 2 == 0:
            sign *= -1
    return sign  # +1 even, -1 odd

even_perms = [p for p in all_perms if perm_sign(p) == 1]
odd_perms = [p for p in all_perms if perm_sign(p) == -1]
log(f"Even permutations (A7): {len(even_perms)} (expect 2520)")
log(f"Odd permutations: {len(odd_perms)} (expect 2520)")

# Union-Find to compute orbits of the 30 structures under A7 action
struct_list = orbit_list  # the 30 structures
idx_of = {s: i for i, s in enumerate(struct_list)}
parent = list(range(len(struct_list)))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[ra] = rb

for perm in even_perms:
    for s in struct_list:
        img = apply_perm(perm, s)
        i, j = idx_of[s], idx_of[img]
        union(i, j)

groups = {}
for i in range(len(struct_list)):
    r = find(i)
    groups.setdefault(r, []).append(i)

orbit_sizes = sorted(len(v) for v in groups.values())
log(f"Number of A7-orbits found: {len(groups)}")
log(f"Orbit sizes: {orbit_sizes}")
g3_pass = (len(groups) == 2 and orbit_sizes == [15, 15])
log(f"G3 gate (exactly 2 orbits of size 15): {'PASS' if g3_pass else 'FAIL'}")

# label the two orbit groups
group_reps = list(groups.values())
orbitA_idx = set(group_reps[0]) if len(group_reps) > 0 else set()
orbitB_idx = set(group_reps[1]) if len(group_reps) > 1 else set()
orbitA = set(struct_list[i] for i in orbitA_idx)
orbitB = set(struct_list[i] for i in orbitB_idx)

# ---------------- G4: odd permutations swap the two orbits; stabilizer-in-A7 ----------------
log("\n===== GATE G4: odd-permutation swap + stabilizer-in-A7 =====")

# test ALL odd permutations map orbitA -> orbitB setwise (and vice versa), not just one transposition
swap_ok_all = True
fail_examples = []
for perm in odd_perms:
    imgA = set(apply_perm(perm, s) for s in orbitA)
    if imgA != orbitB:
        swap_ok_all = False
        fail_examples.append(perm)
        if len(fail_examples) > 5:
            break

log(f"Tested all {len(odd_perms)} odd permutations for orbitA -> orbitB swap.")
log(f"All odd permutations swap the two 15-orbits setwise: {'PASS' if swap_ok_all else 'FAIL'}")
if not swap_ok_all:
    log(f"  counterexamples (first few): {fail_examples[:5]}")

# specific single-transposition check as requested
transposition = tuple(1 if i==0 else (0 if i==1 else i) for i in POINTS)  # swap points 0,1
imgA_single = set(apply_perm(transposition, s) for s in orbitA)
single_swap_pass = (imgA_single == orbitB)
log(f"Single-transposition (swap 0,1) test: orbitA -> orbitB: {'PASS' if single_swap_pass else 'FAIL'}")

# stabilizer-in-A7 of F0
stab_in_A7 = [p for p in stabilizer if perm_sign(p) == 1]
stab_in_odd = [p for p in stabilizer if perm_sign(p) == -1]
log(f"\nStabilizer of F0 total size: {len(stabilizer)}")
log(f"Stabilizer elements that are EVEN (in A7): {len(stab_in_A7)}")
log(f"Stabilizer elements that are ODD: {len(stab_in_odd)}")
g4_stab_pass = (len(stab_in_A7) == 168 and len(stab_in_odd) == 0)
log(f"G4 stabilizer-in-A7 gate (all 168 stabilizer elements even, i.e. PSL(2,7) subset A7): "
    f"{'PASS' if g4_stab_pass else 'FAIL (reporting as-is)'}")

g4_pass = swap_ok_all and single_swap_pass  # stabilizer parity reported as-is regardless

# ---------------- Summary ----------------
log("\n===== SUMMARY =====")
log(f"G1 (orbit=30, valid, cross-check, orbit-stab=168): {'PASS' if g1_pass else 'FAIL'}")
log(f"G2 (stabilizer order = 168):                        {'PASS' if g2_pass else 'FAIL'}")
log(f"G3 (A7-orbits = 2 x 15):                             {'PASS' if g3_pass else 'FAIL'}")
log(f"G4 (odd perms swap orbits):                          {'PASS' if g4_pass else 'FAIL'}")
log(f"G4-addendum (stabilizer-in-A7 order 168 / all even):  {'PASS' if g4_stab_pass else 'FAIL (as-is)'}")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
