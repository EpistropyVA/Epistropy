# -*- coding: utf-8 -*-
"""
s21: internal-point equal-weight gates -- does fixing extra structure break
the homogeneity of the 21 internal points of the P=7 conic model?

Reuses s17 machinery verbatim: PG(2,7) point/line construction, conic
A=diag(1,1,-1), point classification (8 shell / 21 internal / 28 external),
the conic-preserving group Phi(PGL(2,7)) of order 336 acting on the 57
points, polarity pole(ell)=A.ell.

Established (from s17 GATE-5): the conic group acts transitively on the 21
internal points (single orbit) and on the 8 shell points (single orbit).
Hence every internal point has stabilizer of order 336/21 = 16.

New in s21: probe whether marking EXTRA structure (one shell point, or the
line-at-infinity/its pole, or a specific Z8 generator) breaks this
homogeneity by shrinking the acting group to a subgroup and recomputing
orbits on the 21 (or remaining 20) internal points.

Exact arithmetic mod 7 throughout, no floating point.
"""

import sys

P = 7


# ================== verbatim from s15/s16/s17 (P=7 fixed machinery) ==================

def normalize(v, p=P):
    v = tuple(x % p for x in v)
    for c in v:
        if c != 0:
            inv = pow(c, p - 2, p)
            return tuple((x * inv) % p for x in v)
    raise ValueError("zero vector")


def all_points(p=P):
    seen = set()
    for a in range(p):
        for b in range(p):
            for c in range(p):
                if a == 0 and b == 0 and c == 0:
                    continue
                seen.add(normalize((a, b, c), p))
    return sorted(seen)


def dot(u, v, p=P):
    return sum(u[i] * v[i] for i in range(3)) % p


def line_points(line, pts, p=P):
    return [pt for pt in pts if dot(line, pt, p) == 0]


def mat_det(M):
    return (M[0][0] * M[1][1] - M[0][1] * M[1][0]) % P


def normalize_mat(M):
    flat = [M[0][0], M[0][1], M[1][0], M[1][1]]
    for c in flat:
        if c != 0:
            inv = pow(c, P - 2, P)
            return tuple(tuple((M[i][j] * inv) % P for j in range(2)) for i in range(2))
    raise ValueError("zero matrix")


def mat_mult(A, B):
    return tuple(
        tuple(sum(A[i][k] * B[k][j] for k in range(2)) % P for j in range(2))
        for i in range(2)
    )


def group_generated(elements_set, identity, cap=None):
    elems = set(elements_set)
    elems.add(identity)
    frontier = list(elems)
    while frontier:
        new_frontier = []
        for a in list(elems):
            for b in frontier:
                for pmat in (normalize_mat(mat_mult(a, b)), normalize_mat(mat_mult(b, a))):
                    if pmat not in elems:
                        elems.add(pmat)
                        new_frontier.append(pmat)
                        if cap is not None and len(elems) > cap:
                            return None
        frontier = new_frontier
    return elems


def mat3_det(M):
    a, b, c = M[0]; d, e, f = M[1]; g, h, i = M[2]
    return (a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)) % P


def mat3_inv(M):
    det = mat3_det(M)
    invdet = pow(det, P - 2, P)
    a, b, c = M[0]; d, e, f = M[1]; g, h, i = M[2]
    adj = (
        ((e * i - f * h) % P, (c * h - b * i) % P, (b * f - c * e) % P),
        ((f * g - d * i) % P, (a * i - c * g) % P, (c * d - a * f) % P),
        ((d * h - e * g) % P, (b * g - a * h) % P, (a * e - b * d) % P),
    )
    return tuple(tuple((x * invdet) % P for x in row) for row in adj)


def mat3_mult(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) % P for j in range(3)) for i in range(3))


def mat3_vec(M, v):
    return tuple(sum(M[i][k] * v[k] for k in range(3)) % P for i in range(3))


def row_vec_mat3(v, M):
    return tuple(sum(v[k] * M[k][j] for k in range(3)) % P for j in range(3))


def transpose3(M):
    return tuple(tuple(M[j][i] for j in range(3)) for i in range(3))


def normalize_mat3(M):
    flat = [M[i][j] for i in range(3) for j in range(3)]
    for c in flat:
        if c != 0:
            inv = pow(c, P - 2, P)
            return tuple(tuple((M[i][j] * inv) % P for j in range(3)) for i in range(3))
    raise ValueError("zero 3x3 matrix")


IDENTITY3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
INV2 = pow(2, P - 2, P)


def Phi(M2):
    a, b = M2[0]; c, d = M2[1]
    row0 = (
        ((a * a - c * c - b * b + d * d) * INV2) % P,
        (a * b - c * d) % P,
        ((a * a - c * c + b * b - d * d) * INV2) % P,
    )
    row1 = (
        (a * c - b * d) % P,
        (a * d + b * c) % P,
        (a * c + b * d) % P,
    )
    row2 = (
        ((a * a + c * c - b * b - d * d) * INV2) % P,
        (a * b + c * d) % P,
        ((a * a + c * c + b * b + d * d) * INV2) % P,
    )
    return normalize_mat3((row0, row1, row2))


def transform_point(M2, pt):
    return normalize(mat3_vec(Phi(M2), pt))


def transform_line(M2, ln):
    inv_phi = mat3_inv(Phi(M2))
    return normalize(row_vec_mat3(ln, inv_phi))


def cross(p, q):
    return normalize((
        (p[1] * q[2] - p[2] * q[1]) % P,
        (p[2] * q[0] - p[0] * q[2]) % P,
        (p[0] * q[1] - p[1] * q[0]) % P,
    ))


def apply3(M, pt):
    return normalize(mat3_vec(M, pt))


def stab_line_3x3(M, ell):
    """line ell is stabilized by 3x3 collineation M iff ell.M^{-1} propto ell (dual action)."""
    img = normalize(row_vec_mat3(ell, mat3_inv(M)))
    return img == normalize(ell)


def orbits_of_group(group_list, domain):
    """Compute orbit partition of `domain` under action of `group_list` (3x3 mats)."""
    remaining = set(domain)
    orbits = []
    while remaining:
        seed = next(iter(remaining))
        orb = set(apply3(M, seed) for M in group_list)
        orb &= set(domain) | orb  # keep as computed (should already be subset if domain closed)
        orbits.append(orb)
        remaining -= orb
    return orbits


def main():
    out = []

    def log(s=""):
        out.append(s)

    log("=" * 70)
    log("s21: internal-point equal-weight gates -- does extra structure")
    log("     break homogeneity of the 21 internal points?")
    log("=" * 70)

    pts = all_points(P)
    lines_all = all_points(P)
    line_to_points = {ln: line_points(ln, pts, P) for ln in lines_all}

    A_mat = ((1, 0, 0), (0, 1, 0), (0, 0, P - 1))

    def quad_form(u, v, p=P):
        return sum(u[i] * A_mat[i][j] * v[j] for i in range(3) for j in range(3)) % p

    def on_conic(pt):
        return quad_form(pt, pt) == 0

    conic_pts = set(pt for pt in pts if on_conic(pt))

    def pole_of(ln):
        return normalize(mat3_vec(A_mat, ln))

    line_class = {}
    for ln in lines_all:
        n = len(set(line_to_points[ln]) & conic_pts)
        if n == 0:
            line_class[ln] = "EXTERNAL"
        elif n == 1:
            line_class[ln] = "TANGENT"
        elif n == 2:
            line_class[ln] = "SECANT"
        else:
            line_class[ln] = f"UNEXPECTED({n})"

    point_class = {}
    point_to_lines = {pt: [] for pt in pts}
    for ln in lines_all:
        for pt in line_to_points[ln]:
            point_to_lines[pt].append(ln)
    for pt in pts:
        if on_conic(pt):
            point_class[pt] = "ON-CONIC"
            continue
        n_tangent_through = sum(1 for ln in point_to_lines[pt] if line_class[ln] == "TANGENT")
        if n_tangent_through == 0:
            point_class[pt] = "INTERNAL"
        elif n_tangent_through == 2:
            point_class[pt] = "EXTERNAL"
        else:
            point_class[pt] = f"UNEXPECTED(tangents={n_tangent_through})"

    shell_points = sorted(conic_pts)
    internal_points = sorted([pt for pt, c in point_class.items() if c == "INTERNAL"])
    external_points = sorted([pt for pt, c in point_class.items() if c == "EXTERNAL"])

    log(f"\n  |points|=57 check: {len(pts) == 57}")
    log(f"  shell(on-conic)={len(shell_points)}  internal={len(internal_points)}  external={len(external_points)}")

    # ---- build PGL(2,7) (2x2, 336 elements) and the conic group (3x3 images, 336 elements) ----
    pgl_elements = set()
    for a in range(P):
        for b in range(P):
            for c in range(P):
                for d in range(P):
                    M = ((a, b), (c, d))
                    if mat_det(M) != 0:
                        pgl_elements.add(normalize_mat(M))
    pgl_elements = sorted(pgl_elements)
    identity2 = normalize_mat(((1, 0), (0, 1)))

    def mat_order_in_pgl(M):
        cur2 = M
        ordr = 1
        while True:
            cur2n = normalize_mat(cur2)
            if cur2n == identity2:
                return ordr
            cur2 = mat_mult(cur2, M)
            ordr += 1
            if ordr > 400:
                return -1

    conic_group_set = set(Phi(g) for g in pgl_elements)
    conic_group = sorted(conic_group_set)
    log(f"\n  |PGL(2,7)| = {len(pgl_elements)} (expect 336)")
    log(f"  |Phi(PGL(2,7))| (conic group, 3x3 images) = {len(conic_group)} (expect 336)")
    group_order_ok = (len(pgl_elements) == 336) and (len(conic_group) == 336)

    all_gates_pass = True

    # ==================== GATE-1 ====================
    log("\n" + "=" * 70)
    log("[GATE-1] baseline homogeneity reconfirmation")
    log("=" * 70)

    base = internal_points[0]
    orbit_base = set(apply3(M, base) for M in conic_group)
    single_orbit = (orbit_base == set(internal_points)) and (len(orbit_base) == 21)
    log(f"\n  orbit of base internal point {base}: size {len(orbit_base)} (expect 21)")
    log(f"  orbit == set of 21 internal points: {orbit_base == set(internal_points)} -> "
        f"{'PASS' if single_orbit else 'FAIL'}")

    def stabilizer(group_list, pt):
        return [M for M in group_list if apply3(M, pt) == pt]

    stab_sizes = {}
    for pt in internal_points:
        stab_sizes[pt] = len(stabilizer(conic_group, pt))
    all_stab_16 = all(v == 16 for v in stab_sizes.values())
    log(f"\n  stabilizer order for every internal point == 16: {all_stab_16}")
    if not all_stab_16:
        bad = {k: v for k, v in stab_sizes.items() if v != 16}
        log(f"    mismatches (first 5): {list(bad.items())[:5]}")

    # spot-check 3 pairs for conjugacy of stabilizers
    pairs_to_check = [
        (internal_points[0], internal_points[1]),
        (internal_points[0], internal_points[10]),
        (internal_points[5], internal_points[20]),
    ]
    conj_results = []
    for p_, q_ in pairs_to_check:
        g_pq = None
        for M in conic_group:
            if apply3(M, p_) == q_:
                g_pq = M
                break
        if g_pq is None:
            conj_results.append((p_, q_, False, "no transporting element found (unexpected)"))
            continue
        stab_p = set(stabilizer(conic_group, p_))
        stab_q = set(stabilizer(conic_group, q_))
        conj_of_stab_p = set(
            normalize_mat3(mat3_mult(mat3_mult(g_pq, s), mat3_inv(g_pq))) for s in stab_p
        )
        ok = (conj_of_stab_p == stab_q)
        conj_results.append((p_, q_, ok, f"|Stab(p)|={len(stab_p)} |Stab(q)|={len(stab_q)} "
                                          f"g.Stab(p).g^-1==Stab(q): {ok}"))

    log("\n  conjugacy spot-checks (3 pairs, explicit transporting element g found and used):")
    for p_, q_, ok, detail in conj_results:
        log(f"    pair p={p_} q={q_}: {detail} -> {'PASS' if ok else 'FAIL'}")
    all_conj_ok = all(r[2] for r in conj_results)

    gate1_pass = group_order_ok and single_orbit and all_stab_16 and all_conj_ok
    log(f"\n  GATE-1 VERDICT: {'PASS' if gate1_pass else 'FAIL'}")
    if gate1_pass:
        log("  BASELINE = HOMOGENEOUS, ALL-21-EQUAL-WEIGHT-UNDER-FULL-GROUP")
    all_gates_pass &= gate1_pass

    # ==================== GATE-2 ====================
    log("\n" + "=" * 70)
    log("[GATE-2] break by marking one shell point")
    log("=" * 70)

    p0 = shell_points[0]
    log(f"\n  fixed shell point p0 = {p0} (first in sorted point-index order among the 8 shell points)")

    stab_p0 = stabilizer(conic_group, p0)
    log(f"  |Stab(p0)| = {len(stab_p0)} (expect 336/8 = 42)")
    stab_p0_order_ok = (len(stab_p0) == 42)

    orbits_g2 = orbits_of_group(stab_p0, internal_points)
    orbits_g2_sorted = sorted(orbits_g2, key=lambda s: -len(s))
    partition_g2 = [len(o) for o in orbits_g2_sorted]
    log(f"\n  Stab(p0) orbits on the 21 internal points: sizes = {partition_g2}")
    log(f"  sum check: {sum(partition_g2)} == 21 -> {sum(partition_g2) == 21}")

    if len(orbits_g2_sorted) == 1:
        log("\n  STILL-HOMOGENEOUS-UNDER-SHELL-MARK (legal negative outcome)")
    else:
        log(f"\n  SPLIT-BY-SHELL-MARK: 21 = {' + '.join(str(x) for x in partition_g2)}")
        log("\n  incidence diagnosis per orbit (line through p0,q classified via line_class):")
        for idx, orb in enumerate(orbits_g2_sorted):
            rep = sorted(orb)[0]
            types_in_orbit = set()
            for q in orb:
                ln = cross(p0, q)
                types_in_orbit.add(line_class.get(ln, "UNKNOWN"))
            log(f"    orbit #{idx+1} size={len(orb)} representative q={rep} "
                f"line(p0,q) classes across orbit: {sorted(types_in_orbit)}")

    log(f"\n  GATE-2 VERDICT: {'PASS' if stab_p0_order_ok and sum(partition_g2) == 21 else 'FAIL'}")
    gate2_pass = stab_p0_order_ok and sum(partition_g2) == 21
    all_gates_pass &= gate2_pass

    # ==================== GATE-3 ====================
    log("\n" + "=" * 70)
    log("[GATE-3] break by marking the infinity line instead")
    log("=" * 70)

    ell_inf = normalize((0, 0, 1))
    pole_ellinf = pole_of(ell_inf)
    log(f"\n  ell_inf = {ell_inf}, pole(ell_inf) = {pole_ellinf}")
    pole_is_internal = point_class.get(pole_ellinf) == "INTERNAL"
    log(f"  pole(ell_inf) classified INTERNAL: {pole_is_internal}")

    stab_ellinf = [M for M in conic_group if stab_line_3x3(M, ell_inf)]
    log(f"\n  |Stab(ell_inf)| = {len(stab_ellinf)} (expect 16)")
    stab_ellinf_ok = (len(stab_ellinf) == 16)

    # pole is fixed by construction (any M stabilizing the line stabilizes its pole under polarity)
    pole_fixed = all(apply3(M, pole_ellinf) == pole_ellinf for M in stab_ellinf)
    log(f"  pole(ell_inf) fixed by every element of Stab(ell_inf): {pole_fixed} -> singleton orbit")

    remaining_20 = [pt for pt in internal_points if pt != pole_ellinf]
    orbits_g3 = orbits_of_group(stab_ellinf, remaining_20)
    orbits_g3_sorted = sorted(orbits_g3, key=lambda s: -len(s))
    partition_g3 = [len(o) for o in orbits_g3_sorted]
    log(f"\n  Stab(ell_inf) orbits on remaining 20 internal points: sizes = {partition_g3}")
    log(f"  sum check: {sum(partition_g3)} == 20 -> {sum(partition_g3) == 20}")
    log(f"\n  full partition of 21 (including the pole singleton): 21 = 1 + {' + '.join(str(x) for x in partition_g3)}")

    if len(orbits_g3_sorted) == 1:
        log("  (remaining 20 form a single orbit)")
    else:
        log("  incidence diagnosis per orbit (line through pole,q classified via line_class):")
        for idx, orb in enumerate(orbits_g3_sorted):
            rep = sorted(orb)[0]
            types_in_orbit = set()
            for q in orb:
                ln = cross(pole_ellinf, q)
                types_in_orbit.add(line_class.get(ln, "UNKNOWN"))
            log(f"    orbit #{idx+1} size={len(orb)} representative q={rep} "
                f"line(pole,q) classes across orbit: {sorted(types_in_orbit)}")

    partition_g2_full = sorted(partition_g2, reverse=True)
    partition_g3_full = sorted([1] + partition_g3, reverse=True)
    same_shape = (partition_g2_full == partition_g3_full)
    log(f"\n  comparison to GATE-2 partition: G2={partition_g2_full}  G3(with pole)={partition_g3_full}")
    log(f"  identical partition shape: {same_shape}")

    gate3_pass = pole_is_internal and stab_ellinf_ok and pole_fixed and sum(partition_g3) == 20
    log(f"\n  GATE-3 VERDICT: {'PASS' if gate3_pass else 'FAIL'}")
    all_gates_pass &= gate3_pass

    # ==================== GATE-4 ====================
    log("\n" + "=" * 70)
    log("[GATE-4] break by marking a chosen Z8 addressing (sharpest cut)")
    log("=" * 70)

    stab_ellinf_2x2 = [g for g in pgl_elements if transform_line(g, ell_inf) == ell_inf]
    order8_elems = [g for g in stab_ellinf_2x2 if mat_order_in_pgl(g) == 8]
    log(f"\n  |Stab(ell_inf) as 2x2 PGL elements| = {len(stab_ellinf_2x2)} (expect 16)")
    log(f"  order-8 elements found: {len(order8_elems)} (expect 4, forming Aut(Z8) choices)")

    gate4_items_ok = True
    if len(order8_elems) != 4:
        log("  CANNOT-RUN: expected exactly 4 order-8 elements")
        gate4_items_ok = False
        centralizer_g0 = []
        partition_g4 = []
    else:
        g0_2x2 = order8_elems[0]
        g0 = normalize_mat3(Phi(g0_2x2))
        log(f"\n  fixed generator g0 (3x3 image) = {g0}")

        centralizer_g0 = [
            M for M in conic_group
            if normalize_mat3(mat3_mult(M, g0)) == normalize_mat3(mat3_mult(g0, M))
        ]
        log(f"  |Centralizer(g0)| in conic group = {len(centralizer_g0)}")

        remaining_20b = [pt for pt in internal_points if pt != pole_ellinf]
        g0_fixes_pole = (apply3(g0, pole_ellinf) == pole_ellinf)
        log(f"  g0 fixes pole(ell_inf): {g0_fixes_pole}")

        orbits_g4 = orbits_of_group(centralizer_g0, remaining_20b)
        orbits_g4_sorted = sorted(orbits_g4, key=lambda s: -len(s))
        partition_g4 = [len(o) for o in orbits_g4_sorted]
        log(f"\n  Centralizer(g0) orbits on remaining 20 internal points: sizes = {partition_g4}")
        log(f"  sum check: {sum(partition_g4)} == 20 -> {sum(partition_g4) == 20}")
        log(f"\n  full partition of 21: 21 = 1 + {' + '.join(str(x) for x in partition_g4)}")

        more_broken = len(centralizer_g0) < len(stab_ellinf)
        log(f"\n  |Centralizer(g0)|={len(centralizer_g0)} vs |Stab(ell_inf)|={len(stab_ellinf)}: "
            f"generator-fix breaks MORE symmetry: {more_broken}")

        partition_g3_cmp = sorted([1] + partition_g3, reverse=True)
        partition_g4_cmp = sorted([1] + partition_g4, reverse=True)
        log(f"  partition comparison: G3(with pole)={partition_g3_cmp}  G4(with pole)={partition_g4_cmp}  "
            f"identical: {partition_g3_cmp == partition_g4_cmp}")

        gate4_items_ok = (sum(partition_g4) == 20)

    gate4_pass = gate4_items_ok
    log(f"\n  GATE-4 VERDICT: {'PASS' if gate4_pass else 'FAIL'}")
    all_gates_pass &= gate4_pass

    # ==================== GATE-5 ====================
    log("\n" + "=" * 70)
    log("[GATE-5] summary verdict")
    log("=" * 70)

    def fmt_partition(p):
        return "+".join(str(x) for x in sorted(p, reverse=True))

    log("\n  Extra structure fixed          -> residual group order -> partition of 21")
    log(f"  none (full conic group)        -> {len(conic_group):>3}             -> 21 = 21 (homogeneous)")
    log(f"  1 shell point                  -> {len(stab_p0):>3}             -> 21 = {fmt_partition(partition_g2)}")
    log(f"  1 external line / its pole     -> {len(stab_ellinf):>3}             -> 21 = 1+{fmt_partition(partition_g3)}")
    if centralizer_g0:
        log(f"  pole + specific Z8 generator   -> {len(centralizer_g0):>3}             -> 21 = 1+{fmt_partition(partition_g4)}")
    else:
        log("  pole + specific Z8 generator   -> CANNOT-RUN")

    log("\n  WHAT CAUSES INEQUALITY: the amount of extra discrete choice injected.")
    log("  Each additional bit of chosen structure (a marked shell point, a marked")
    log("  infinity line/pole, a marked specific Z8 generator among the 4 Aut(Z8)")
    log("  choices) shrinks the residual symmetry group and can further split the 21")
    log("  internal points into unequal orbits. With ZERO extra structure the 21 are")
    log("  exactly equal (single orbit, all stabilizers conjugate of order 16),")
    log("  confirming s17 GATE-5's finding as the ground truth -- this does NOT")
    log("  contradict it, it locates where the inequality actually enters: at the")
    log("  moment extra structure (e.g. an addressing/gluing choice) is imposed.")

    # ---------------- FINAL ----------------
    log("\n" + "=" * 70)
    log("FINAL SUMMARY")
    log("=" * 70)
    log(f"  GATE-1 (baseline homogeneity):            {'PASS' if gate1_pass else 'FAIL'}")
    log(f"  GATE-2 (break by shell-point mark):        {'PASS' if gate2_pass else 'FAIL'}")
    log(f"  GATE-3 (break by infinity-line mark):      {'PASS' if gate3_pass else 'FAIL'}")
    log(f"  GATE-4 (break by Z8-generator mark):       {'PASS' if gate4_pass else 'FAIL'}")
    log(f"\n  ALL GATES: {'PASS' if all_gates_pass else 'FAIL'}")

    text = "\n".join(out)
    print(text)

    results_path = (r"D:\AI thoery\.agent\scripts\有趣的拓扑和几何的互洽\W3升维阶梯"
                     r"\s21_internal_point_equal_weight_gates_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    return 0 if all_gates_pass else 1


if __name__ == "__main__":
    sys.exit(main())
