"""Exhaustive search for a geometric carrier of the 'perm' index-2 character of B4.

B4 = hyperoctahedral group of order 384 (2^4 * 4!), signed permutations of 4
coordinates, acting on 8 points {+-e1,...,+-e4}.

Group element parametrized as g = (sigma, eps):
  sigma: permutation of axis labels 0..3 (tuple, sigma[i] = image axis of axis i)
  eps:   sign tuple of length 4, eps[i] in {+1,-1}

Three nontrivial linear characters (B4_ab = (Z/2)^2):
  flip character:  chi_flip(g)  = prod(eps)          kernel size 192
  perm character:  chi_perm(g)  = sign(sigma)         kernel size 192  <-- target
  det  character:  chi_det(g)   = sign(sigma)*prod(eps)  kernel size 192

All arithmetic is exact integer / sign arithmetic. No floating point.
"""

import itertools
from math import comb

OUT_PATH = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/b4_perm_char_search_results.txt"

log_lines = []


def log(s=""):
    log_lines.append(str(s))


def permutation_sign(perm):
    # perm: tuple, perm[i] = image of i, over 0..n-1. Returns +1 / -1.
    n = len(perm)
    visited = [False] * n
    sign = 1
    for start in range(n):
        if visited[start]:
            continue
        length = 0
        j = start
        while not visited[j]:
            visited[j] = True
            j = perm[j]
            length += 1
        if length % 2 == 0:
            sign *= -1
    return sign


def build_group():
    axes = [0, 1, 2, 3]
    elements = []
    for sigma in itertools.permutations(axes):
        sigma_sign = permutation_sign(sigma)
        for eps in itertools.product([1, -1], repeat=4):
            eps_prod = eps[0] * eps[1] * eps[2] * eps[3]
            # point permutation on 8 points: point p -> axis p//2, sign +1 if p even else -1
            point_perm = [0] * 8
            for p in range(8):
                axis = p // 2
                sign = 1 if p % 2 == 0 else -1
                new_axis = sigma[axis]
                new_sign = sign * eps[axis]
                new_point = new_axis * 2 + (0 if new_sign == 1 else 1)
                point_perm[p] = new_point
            elements.append({
                'sigma': sigma,
                'eps': eps,
                'sigma_sign': sigma_sign,
                'eps_prod': eps_prod,
                'point_perm': tuple(point_perm),
            })
    return elements


GROUP = build_group()
assert len(GROUP) == 384, len(GROUP)

KERNEL_FLIP = frozenset(i for i, g in enumerate(GROUP) if g['eps_prod'] == 1)
KERNEL_PERM = frozenset(i for i, g in enumerate(GROUP) if g['sigma_sign'] == 1)
KERNEL_DET = frozenset(i for i, g in enumerate(GROUP) if g['sigma_sign'] * g['eps_prod'] == 1)
assert len(KERNEL_FLIP) == 192 and len(KERNEL_PERM) == 192 and len(KERNEL_DET) == 192


def classify_subgroup(stab_idx_set):
    """stab_idx_set: frozenset of indices into GROUP forming a subgroup (stabilizer).
    Returns one of 'flip','perm','det','other(size)'."""
    n = len(stab_idx_set)
    if n != 192:
        return 'size=%d' % n
    if stab_idx_set == KERNEL_FLIP:
        return 'flip'
    if stab_idx_set == KERNEL_PERM:
        return 'perm'
    if stab_idx_set == KERNEL_DET:
        return 'det'
    return 'UNRECOGNIZED index-2 subgroup (not one of the 3 kernels)'


# ---------------------------------------------------------------------------
# Category 1: all 2^8 = 256 subsets of the 8 points
# ---------------------------------------------------------------------------

def apply_point_perm_to_set(g, S):
    pp = g['point_perm']
    return frozenset(pp[p] for p in S)


def search_category1():
    points = list(range(8))
    hits = []
    count = 0
    for r in range(0, 9):
        for combo in itertools.combinations(points, r):
            count += 1
            S = frozenset(combo)
            stab = frozenset(i for i, g in enumerate(GROUP) if apply_point_perm_to_set(g, S) == S)
            if len(stab) == 192:
                kind = classify_subgroup(stab)
                hits.append((S, kind))
    assert count == 256, count
    return count, hits


# ---------------------------------------------------------------------------
# Category 2: all perfect matchings of the 8 points (105 of them)
# ---------------------------------------------------------------------------

def all_perfect_matchings(elements):
    elements = list(elements)
    if not elements:
        yield frozenset()
        return
    first = elements[0]
    rest = elements[1:]
    for i, other in enumerate(rest):
        pair = frozenset([first, other])
        remaining = rest[:i] + rest[i + 1:]
        for sub in all_perfect_matchings(remaining):
            yield frozenset([pair]) | sub


def apply_point_perm_to_matching(g, M):
    pp = g['point_perm']
    return frozenset(frozenset(pp[p] for p in pair) for pair in M)


def search_category2():
    matchings = list(all_perfect_matchings(range(8)))
    count = len(matchings)
    hits = []
    for M in matchings:
        stab = frozenset(i for i, g in enumerate(GROUP) if apply_point_perm_to_matching(g, M) == M)
        if len(stab) == 192:
            kind = classify_subgroup(stab)
            hits.append((M, kind))
    return count, hits


# ---------------------------------------------------------------------------
# Category 3: all 4+4 unordered bipartitions of the 8 points (35 of them)
# ---------------------------------------------------------------------------

def apply_point_perm_to_partition(g, part):
    pp = g['point_perm']
    A, B = tuple(part)
    newA = frozenset(pp[p] for p in A)
    newB = frozenset(pp[p] for p in B)
    return frozenset([newA, newB])


def search_category3():
    points = list(range(8))
    seen = set()
    partitions = []
    for combo in itertools.combinations(points, 4):
        A = frozenset(combo)
        B = frozenset(points) - A
        part = frozenset([A, B])
        if part not in seen:
            seen.add(part)
            partitions.append(part)
    count = len(partitions)
    hits = []
    for part in partitions:
        stab = frozenset(i for i, g in enumerate(GROUP) if apply_point_perm_to_partition(g, part) == part)
        if len(stab) == 192:
            kind = classify_subgroup(stab)
            hits.append((part, kind))
    return count, hits


# ---------------------------------------------------------------------------
# Category 4: 16 vertices of the 4-cube {+-1}^4, all 8+8 unordered bipartitions
# (C(16,8)/2 = 6435)
# ---------------------------------------------------------------------------

def apply_vertex_transform(g, v):
    sigma = g['sigma']
    eps = g['eps']
    new_v = [0, 0, 0, 0]
    for i in range(4):
        new_v[sigma[i]] = eps[i] * v[i]
    return tuple(new_v)


def apply_vertex_transform_to_set(g, S):
    return frozenset(apply_vertex_transform(g, v) for v in S)


def search_category4():
    vertices = list(itertools.product([1, -1], repeat=4))
    assert len(vertices) == 16
    seen = set()
    partitions = []
    for combo in itertools.combinations(vertices, 8):
        A = frozenset(combo)
        B = frozenset(vertices) - A
        part = frozenset([A, B])
        key = frozenset([A, B])
        if key not in seen:
            seen.add(key)
            partitions.append(part)
    count = len(partitions)
    expected = comb(16, 8) // 2
    assert count == expected, (count, expected)
    hits = []
    for part in partitions:
        A, B = tuple(part)
        stab = frozenset(
            i for i, g in enumerate(GROUP)
            if frozenset([apply_vertex_transform_to_set(g, A), apply_vertex_transform_to_set(g, B)]) == part
        )
        if len(stab) == 192:
            kind = classify_subgroup(stab)
            hits.append((part, kind))
    return count, hits


# ---------------------------------------------------------------------------
# Category 5: 24 two-faces of the 4-cube. Instead of enumerating all C(24,12)/2
# bipartitions (~1.35e6, changed scope as permitted), enumerate B4-orbits on the
# 24 faces first, then enumerate bipartitions formed as unions of those orbits.
# ---------------------------------------------------------------------------

def apply_face_transform(g, face):
    free, fixed = face  # free: frozenset of axis indices (size2); fixed: tuple of (axis,val) sorted
    sigma = g['sigma']
    eps = g['eps']
    new_free = frozenset(sigma[c] for c in free)
    new_fixed = tuple(sorted((sigma[c], eps[c] * val) for c, val in fixed))
    return (new_free, new_fixed)


def build_faces():
    axes = [0, 1, 2, 3]
    faces = []
    for free_combo in itertools.combinations(axes, 2):
        free = frozenset(free_combo)
        fixed_axes = [a for a in axes if a not in free]
        for signs in itertools.product([1, -1], repeat=2):
            fixed = tuple(sorted(zip(fixed_axes, signs)))
            faces.append((free, fixed))
    assert len(faces) == 24
    return faces


def orbits_of_faces(faces):
    faces_set = set(faces)
    remaining = set(faces_set)
    orbits = []
    while remaining:
        start = next(iter(remaining))
        orbit = set()
        frontier = [start]
        orbit.add(start)
        for g in GROUP:
            img = apply_face_transform(g, start)
            orbit.add(img)
        orbits.append(frozenset(orbit))
        remaining -= orbit
    return orbits


def apply_face_transform_to_set(g, S):
    return frozenset(apply_face_transform(g, f) for f in S)


def search_category5():
    faces = build_faces()
    orbits = orbits_of_faces(faces)
    orbit_sizes = [len(o) for o in orbits]
    # sanity: orbits must partition the 24 faces
    union = set()
    for o in orbits:
        union |= set(o)
    assert union == set(faces), "orbit union mismatch"
    assert sum(orbit_sizes) == 24

    # enumerate unions of orbits summing to exactly 12 faces (bipartitions built
    # from orbit blocks, per the relaxed scope)
    n = len(orbits)
    candidate_bipartitions = []
    seen_keys = set()
    for r in range(0, n + 1):
        for combo_idx in itertools.combinations(range(n), r):
            size = sum(orbit_sizes[i] for i in combo_idx)
            if size != 12:
                continue
            A = frozenset().union(*[orbits[i] for i in combo_idx]) if combo_idx else frozenset()
            B = frozenset(faces) - A
            key = frozenset([A, B])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            candidate_bipartitions.append(key)

    count = len(candidate_bipartitions)
    hits = []
    for part in candidate_bipartitions:
        A, B = tuple(part)
        stab = frozenset(
            i for i, g in enumerate(GROUP)
            if frozenset([apply_face_transform_to_set(g, A), apply_face_transform_to_set(g, B)]) == part
        )
        if len(stab) == 192:
            kind = classify_subgroup(stab)
            hits.append((part, kind))
    return orbit_sizes, count, hits


# ---------------------------------------------------------------------------
# Category 6: ordered structures on the 4 axes
#   (a) 24 orderings (permutations) of the 4 axes
#   (b) 3 pairings (2+2 splits) of the 4 axes
#   (c) 16 sign/orientation assignments on the 4 axes (choice of +e_i or -e_i
#       representative for each axis)
# ---------------------------------------------------------------------------

def search_category6a():
    axes = [0, 1, 2, 3]
    orderings = list(itertools.permutations(axes))
    count = len(orderings)
    hits = []
    stab_sizes = set()
    for order in orderings:
        sigma_of = {}
        stab = []
        for i, g in enumerate(GROUP):
            sigma = g['sigma']
            new_order = tuple(sigma[a] for a in order)
            if new_order == order:
                stab.append(i)
        stab = frozenset(stab)
        stab_sizes.add(len(stab))
        if len(stab) == 192:
            hits.append((order, classify_subgroup(stab)))
    return count, sorted(stab_sizes), hits


def search_category6b():
    axes = [0, 1, 2, 3]
    pairings_raw = [
        frozenset([frozenset([0, 1]), frozenset([2, 3])]),
        frozenset([frozenset([0, 2]), frozenset([1, 3])]),
        frozenset([frozenset([0, 3]), frozenset([1, 2])]),
    ]
    count = len(pairings_raw)
    hits = []
    stab_sizes = set()
    for pairing in pairings_raw:
        stab = []
        for i, g in enumerate(GROUP):
            sigma = g['sigma']
            new_pairing = frozenset(frozenset(sigma[a] for a in pair) for pair in pairing)
            if new_pairing == pairing:
                stab.append(i)
        stab = frozenset(stab)
        stab_sizes.add(len(stab))
        if len(stab) == 192:
            hits.append((pairing, classify_subgroup(stab)))
    return count, sorted(stab_sizes), hits


def search_category6c():
    # orientation assignment: pick a sign d_i in {+1,-1} for each axis i,
    # meaning "the distinguished representative point of axis i is +e_i (d_i=1)
    # or -e_i (d_i=-1)". g=(sigma,eps) sends d to d' with d'(sigma(i)) = eps_i*d_i.
    axes = [0, 1, 2, 3]
    assignments = list(itertools.product([1, -1], repeat=4))
    count = len(assignments)
    hits = []
    stab_sizes = set()
    for d in assignments:
        stab = []
        for i, g in enumerate(GROUP):
            sigma = g['sigma']
            eps = g['eps']
            new_d = [0, 0, 0, 0]
            for a in axes:
                new_d[sigma[a]] = eps[a] * d[a]
            if tuple(new_d) == d:
                stab.append(i)
        stab = frozenset(stab)
        stab_sizes.add(len(stab))
        if len(stab) == 192:
            hits.append((d, classify_subgroup(stab)))
    return count, sorted(stab_sizes), hits


# ---------------------------------------------------------------------------
# Extra sanity check mentioned during analysis: A4-coset subset of the 24
# orderings is NOT part of the six authorized candidate categories (it is a
# 'subset of orderings' object, not one of the six listed candidate shapes),
# so it is NOT searched here. It is only recorded as a category-7 suggestion
# in the final report, per the task's explicit scope restriction.
# ---------------------------------------------------------------------------


def main():
    log("Exhaustive search for the geometric carrier of the B4 'perm' character.")
    log("Group order = %d (checked)." % len(GROUP))
    log("Kernel sizes: flip=%d perm=%d det=%d" % (len(KERNEL_FLIP), len(KERNEL_PERM), len(KERNEL_DET)))
    log("")

    log("=== Category 1: subsets of 8 points (2^8) ===")
    c1_count, c1_hits = search_category1()
    log("enumerated: %d" % c1_count)
    log("index-2 stabilizer hits: %d" % len(c1_hits))
    for S, kind in c1_hits:
        log("  subset(size=%d)=%s -> %s" % (len(S), sorted(S), kind))
    log("")

    log("=== Category 2: perfect matchings of 8 points ===")
    c2_count, c2_hits = search_category2()
    log("enumerated: %d (expected 105)" % c2_count)
    log("index-2 stabilizer hits: %d" % len(c2_hits))
    for M, kind in c2_hits:
        pairs = sorted(tuple(sorted(pair)) for pair in M)
        log("  matching=%s -> %s" % (pairs, kind))
    log("")

    log("=== Category 3: 4+4 bipartitions of 8 points ===")
    c3_count, c3_hits = search_category3()
    log("enumerated: %d (expected 35)" % c3_count)
    log("index-2 stabilizer hits: %d" % len(c3_hits))
    for part, kind in c3_hits:
        A, B = tuple(part)
        log("  {%s | %s} -> %s" % (sorted(A), sorted(B), kind))
    log("")

    log("=== Category 4: 8+8 bipartitions of the 16 cube vertices ===")
    c4_count, c4_hits = search_category4()
    log("enumerated: %d (expected %d)" % (c4_count, comb(16, 8) // 2))
    log("index-2 stabilizer hits: %d" % len(c4_hits))
    for part, kind in c4_hits:
        A, B = tuple(part)
        log("  |A|=%d |B|=%d -> %s ; sample A element=%s" % (len(A), len(B), kind, sorted(A)[0]))
    log("")

    log("=== Category 5: 12+12 bipartitions of the 24 cube 2-faces (orbit-union scope) ===")
    orbit_sizes, c5_count, c5_hits = search_category5()
    log("SCOPE CHANGE: full C(24,12)/2 = %d bipartitions not enumerated (too large)." % (comb(24, 12) // 2))
    log("Instead: B4-orbits on the 24 faces computed first, sizes = %s (sum=%d)." % (orbit_sizes, sum(orbit_sizes)))
    log("Then all bipartitions formed as unions of these orbit-blocks summing to 12+12 enumerated exhaustively.")
    log("enumerated (orbit-union bipartitions): %d" % c5_count)
    log("index-2 stabilizer hits: %d" % len(c5_hits))
    for part, kind in c5_hits:
        A, B = tuple(part)
        log("  |A|=%d |B|=%d -> %s" % (len(A), len(B), kind))
    log("")

    log("=== Category 6a: orderings of the 4 axes (24) ===")
    c6a_count, c6a_stab_sizes, c6a_hits = search_category6a()
    log("enumerated: %d" % c6a_count)
    log("observed stabilizer sizes across all orderings: %s" % c6a_stab_sizes)
    log("index-2 stabilizer hits: %d" % len(c6a_hits))
    log("")

    log("=== Category 6b: 2+2 pairings of the 4 axes (3) ===")
    c6b_count, c6b_stab_sizes, c6b_hits = search_category6b()
    log("enumerated: %d" % c6b_count)
    log("observed stabilizer sizes across all pairings: %s" % c6b_stab_sizes)
    log("index-2 stabilizer hits: %d" % len(c6b_hits))
    log("")

    log("=== Category 6c: orientation assignments on the 4 axes (2^4=16) ===")
    c6c_count, c6c_stab_sizes, c6c_hits = search_category6c()
    log("enumerated: %d" % c6c_count)
    log("observed stabilizer sizes across all assignments: %s" % c6c_stab_sizes)
    log("index-2 stabilizer hits: %d" % len(c6c_hits))
    log("")

    total_enum = c1_count + c2_count + c3_count + c4_count + c5_count + c6a_count + c6b_count + c6c_count
    log("=== Totals ===")
    log("category counts: cat1=%d cat2=%d cat3=%d cat4=%d cat5(orbit-union)=%d cat6a=%d cat6b=%d cat6c=%d"
        % (c1_count, c2_count, c3_count, c4_count, c5_count, c6a_count, c6b_count, c6c_count))
    log("sum of enumerated objects across all categories = %d" % total_enum)

    all_hits = []
    for hits, label in [
        (c1_hits, 'cat1'), (c2_hits, 'cat2'), (c3_hits, 'cat3'), (c4_hits, 'cat4'),
        (c5_hits, 'cat5'),
    ]:
        for _, kind in hits:
            all_hits.append((label, kind))
    for _, kind in c6a_hits:
        all_hits.append(('cat6a', kind))
    for _, kind in c6b_hits:
        all_hits.append(('cat6b', kind))
    for _, kind in c6c_hits:
        all_hits.append(('cat6c', kind))

    kinds_found = set(kind for _, kind in all_hits)
    log("")
    log("=== Gate 1 (survival gate) check ===")
    log("flip carrier found: %s" % ('flip' in kinds_found))
    log("det  carrier found: %s" % ('det' in kinds_found))
    log("perm carrier found: %s" % ('perm' in kinds_found))
    log("unrecognized index-2 subgroup encountered: %s"
        % any(k.startswith('UNRECOGNIZED') for k in kinds_found))

    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(log_lines) + "\n")

    print("\n".join(log_lines))


if __name__ == '__main__':
    main()
