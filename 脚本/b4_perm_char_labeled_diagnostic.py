"""Supplementary diagnostic for b4_perm_char_search.py.

The main script tests, per the task specification, UNORDERED bipartitions for
candidate categories 3, 4 and 5 (4+4 split of the 8 points, 8+8 split of the
16 tesseract vertices, 12+12 split of the 24 tesseract 2-faces). That first
run produced zero index-2 hits in every category, including for the flip and
det characters that are known (per the task background) to already have
geometric carriers -- so gate 1 (survival gate) looked like it might fail.

Root cause, established here: whenever a symmetry in B4 swaps the two halves
of a bipartition, the UNORDERED partition {A,B} is preserved by that symmetry
even though neither A nor B is individually fixed. For a bipartition that
coincides with the two cosets of an index-2 subgroup, this happens for every
element outside that subgroup, so the unordered-partition stabilizer is
always the full group (order 384), never order 192. The character can only
be read off a LABELED (single, chosen) half -- i.e. the plain subset A, not
the partition {A,B}. This is a structural fact about swap-symmetric splits,
not a search error.

This script therefore re-runs categories 1 (already labeled, no change), 3
and 4 in labeled-subset form (every subset, not just complementary pairs),
and additionally scans labeled 12-element subsets of the 24 tesseract
2-faces (category 5, labeled form). All arithmetic is exact integer
arithmetic; the only optimization used is a boolean-array formulation
evaluated with numpy for the category-5 scan, which performs the identical
equality test as the pure-Python stabilizer check elsewhere in this project.
"""

import itertools
import time

import numpy as np

OUT_PATH = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/b4_perm_char_labeled_diagnostic_results.txt"

log_lines = []


def log(s=""):
    log_lines.append(str(s))


def permutation_sign(perm):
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
assert len(GROUP) == 384

KERNEL_FLIP = frozenset(i for i, g in enumerate(GROUP) if g['eps_prod'] == 1)
KERNEL_PERM = frozenset(i for i, g in enumerate(GROUP) if g['sigma_sign'] == 1)
KERNEL_DET = frozenset(i for i, g in enumerate(GROUP) if g['sigma_sign'] * g['eps_prod'] == 1)


def classify_subgroup(stab_idx_set):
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


def apply_vertex_transform(g, v):
    sigma = g['sigma']
    eps = g['eps']
    new_v = [0, 0, 0, 0]
    for i in range(4):
        new_v[sigma[i]] = eps[i] * v[i]
    return tuple(new_v)


def apply_face_transform(g, face):
    free, fixed = face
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


def main():
    log("Diagnostic: labeled-subset re-run of categories 3, 4, 5, forced by the")
    log("swap-symmetric-partition structural issue explained in the module docstring.")
    log("")

    # ---- Category 3 (labeled): all C(8,4)=70 4-element subsets of the 8 points ----
    points = list(range(8))
    hits3 = []
    for combo in itertools.combinations(points, 4):
        S = frozenset(combo)
        pp_stab = frozenset(
            i for i, g in enumerate(GROUP)
            if frozenset(g['point_perm'][p] for p in S) == S
        )
        if len(pp_stab) == 192:
            hits3.append((S, classify_subgroup(pp_stab)))
    log("Category 3 (labeled 4-subsets of 8 points): enumerated 70, hits at index 2: %d" % len(hits3))
    for S, k in hits3:
        log("  %s -> %s" % (sorted(S), k))
    log("")

    # ---- Category 4 (labeled): full power set of the 16 tesseract vertices (2^16) ----
    vertices = list(itertools.product([1, -1], repeat=4))
    idx = {v: i for i, v in enumerate(vertices)}
    group_vertex_perms = []
    for g in GROUP:
        perm = [0] * 16
        for i, v in enumerate(vertices):
            perm[i] = idx[apply_vertex_transform(g, v)]
        group_vertex_perms.append(tuple(perm))

    t0 = time.time()
    count4 = 0
    hits4 = {}
    for r in range(0, 17):
        for combo in itertools.combinations(range(16), r):
            S = frozenset(combo)
            count4 += 1
            stab = [i for i, perm in enumerate(group_vertex_perms)
                    if frozenset(perm[p] for p in S) == S]
            if len(stab) == 192:
                k = classify_subgroup(frozenset(stab))
                hits4.setdefault(k, []).append((r, sorted(S)))
    elapsed4 = time.time() - t0
    log("Category 4 (labeled, full power set of 16 vertices): enumerated %d = 2^16 subsets, time=%.1fs"
        % (count4, elapsed4))
    total4 = sum(len(v) for v in hits4.values())
    log("index-2 stabilizer hits: %d" % total4)
    for k, entries in hits4.items():
        log("  kind=%s count=%d examples=%s" % (k, len(entries), entries[:3]))
    log("")

    # ---- Category 5 (labeled): all C(24,12)=2704156 12-subsets of the 24 faces ----
    faces = build_faces()
    n = len(faces)
    face_idx = {f: i for i, f in enumerate(faces)}
    group_face_perms = []
    for g in GROUP:
        perm = [0] * n
        for i, f in enumerate(faces):
            perm[i] = face_idx[apply_face_transform(g, f)]
        group_face_perms.append(perm)

    combos = list(itertools.combinations(range(n), 12))
    N = len(combos)
    arr = np.zeros((N, n), dtype=bool)
    for r, combo in enumerate(combos):
        arr[r, list(combo)] = True

    t0 = time.time()
    stab_count = np.zeros(N, dtype=np.int32)
    stab_membership = np.zeros((N, len(GROUP)), dtype=bool)
    for gi, perm in enumerate(group_face_perms):
        permuted = arr[:, perm]
        eq = np.all(permuted == arr, axis=1)
        stab_count += eq
        stab_membership[:, gi] = eq
    elapsed5 = time.time() - t0

    log("Category 5 (labeled, all 12-subsets of 24 faces): enumerated %d = C(24,12), time=%.1fs"
        % (N, elapsed5))
    vals, counts = np.unique(stab_count, return_counts=True)
    log("observed stabilizer-size distribution: %s" % list(zip(vals.tolist(), counts.tolist())))
    hit_idx = np.where(stab_count == 192)[0]
    log("index-2 stabilizer hits: %d" % len(hit_idx))
    for r in hit_idx.tolist():
        stab_set = frozenset(np.where(stab_membership[r])[0].tolist())
        k = classify_subgroup(stab_set)
        log("  subset index=%d -> %s" % (r, k))
    log("")

    log("=== Diagnostic conclusion ===")
    all_kinds = set()
    for _, k in hits3:
        all_kinds.add(k)
    for k in hits4.keys():
        all_kinds.add(k)
    for r in hit_idx.tolist():
        stab_set = frozenset(np.where(stab_membership[r])[0].tolist())
        all_kinds.add(classify_subgroup(stab_set))
    log("kinds found across labeled categories 3/4/5: %s" % all_kinds)
    log("flip carrier found in this diagnostic: %s" % ('flip' in all_kinds))
    log("det  carrier found in this diagnostic: %s" % ('det' in all_kinds))
    log("perm carrier found in this diagnostic: %s" % ('perm' in all_kinds))

    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(log_lines) + "\n")

    print("\n".join(log_lines))


if __name__ == '__main__':
    main()
