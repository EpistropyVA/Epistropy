# -*- coding: utf-8 -*-
"""
s15: External-line <-> Z8 bijection gates.

Reuses s14's machinery verbatim (PG(2,7), conic A=diag(1,1,-1), PGL(2,7) enumeration,
group_generated, regular-order-8 finder, PG(1,7)<->line bijection, conic-conjugacy
involution builder), generalized from one chosen external line to ALL 21 external lines
in the plane.

New machinery (needed for GATE-2c / GATE-4): the Veronese/Sym^2 homomorphism
Phi: PGL(2,7) -> PGL(3,7) landing exactly on the conic-stabilizer subgroup
{g : g^T A g ~ A}, built from the explicit parametrization of the conic
x^2+y^2-z^2=0 by (s,t) -> (s^2-t^2, 2st, s^2+t^2).

Exact arithmetic over F_7 throughout. No floating point.
"""

import sys
from collections import defaultdict, Counter

P = 7

# ================== copied verbatim from s14 (PG(2,7) + PGL(2,7) machinery) ==================

def normalize(v):
    v = tuple(x % P for x in v)
    for c in v:
        if c != 0:
            inv = pow(c, P - 2, P)
            return tuple((x * inv) % P for x in v)
    raise ValueError("zero vector")

def all_points():
    seen = set()
    for a in range(P):
        for b in range(P):
            for c in range(P):
                if a == 0 and b == 0 and c == 0:
                    continue
                seen.add(normalize((a, b, c)))
    return sorted(seen)

def dot(u, v):
    return sum(u[i] * v[i] for i in range(3)) % P

def line_points(line, pts):
    return [pt for pt in pts if dot(line, pt) == 0]

def normalize2(v):
    v = tuple(x % P for x in v)
    for c in v:
        if c != 0:
            inv = pow(c, P - 2, P)
            return tuple((x * inv) % P for x in v)
    raise ValueError("zero vector")

def mat_det(M):
    return (M[0][0]*M[1][1] - M[0][1]*M[1][0]) % P

def normalize_mat(M):
    flat = [M[0][0], M[0][1], M[1][0], M[1][1]]
    for c in flat:
        if c != 0:
            inv = pow(c, P - 2, P)
            return tuple(tuple((M[i][j]*inv) % P for j in range(2)) for i in range(2))
    raise ValueError("zero matrix")

def mat_mult(A, B):
    return tuple(
        tuple(sum(A[i][k]*B[k][j] for k in range(2)) % P for j in range(2))
        for i in range(2)
    )

def mat_inv2(M):
    a, b = M[0]; c, d = M[1]
    det = (a*d - b*c) % P
    invdet = pow(det, P - 2, P)
    return normalize_mat((((d*invdet) % P, (-b*invdet) % P), ((-c*invdet) % P, (a*invdet) % P)))

def action_on_pg1(M, pt):
    x, y = pt
    nx = (M[0][0]*x + M[0][1]*y) % P
    ny = (M[1][0]*x + M[1][1]*y) % P
    return normalize2((nx, ny))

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

def acts_regularly(grp_elements, points):
    if len(grp_elements) != len(points):
        return False
    base_pt = points[0]
    images = [action_on_pg1(g, base_pt) for g in grp_elements]
    if len(set(images)) != len(points):
        return False
    return set(images) == set(points)

def classify_order8(grp, order_map, mat_order_in_pgl):
    orders = sorted(order_map.get(g, mat_order_in_pgl(g)) for g in grp)
    oc = Counter(orders)
    is_ab = all(mat_mult(a, b) == mat_mult(b, a) for a in grp for b in grp)
    n_ord8 = oc.get(8, 0)
    if n_ord8 >= 1:
        return "Z8"
    n_ord2 = oc.get(2, 0)
    n_ord4 = oc.get(4, 0)
    if not is_ab and n_ord2 == 5 and n_ord4 == 2:
        return "D4(order8,dihedral)"
    return f"OTHER(orders={dict(oc)},abelian={is_ab})"

# ================== new machinery: 3x3 helpers ==================

def mat3_det(M):
    a, b, c = M[0]; d, e, f = M[1]; g, h, i = M[2]
    return (a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g)) % P

def mat3_inv(M):
    det = mat3_det(M)
    invdet = pow(det, P - 2, P)
    a, b, c = M[0]; d, e, f = M[1]; g, h, i = M[2]
    adj = (
        ((e*i - f*h) % P, (c*h - b*i) % P, (b*f - c*e) % P),
        ((f*g - d*i) % P, (a*i - c*g) % P, (c*d - a*f) % P),
        ((d*h - e*g) % P, (b*g - a*h) % P, (a*e - b*d) % P),
    )
    return tuple(tuple((x*invdet) % P for x in row) for row in adj)

def mat3_mult(A, B):
    return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(3)) % P for j in range(3)) for i in range(3))

def mat3_vec(M, v):
    return tuple(sum(M[i][k]*v[k] for k in range(3)) % P for i in range(3))

def row_vec_mat3(v, M):
    return tuple(sum(v[k]*M[k][j] for k in range(3)) % P for j in range(3))

def transpose3(M):
    return tuple(tuple(M[j][i] for j in range(3)) for i in range(3))

def normalize_mat3(M):
    flat = [M[i][j] for i in range(3) for j in range(3)]
    for c in flat:
        if c != 0:
            inv = pow(c, P - 2, P)
            return tuple(tuple((M[i][j]*inv) % P for j in range(3)) for i in range(3))
    raise ValueError("zero 3x3 matrix")

def is_scalar_multiple3(M, N):
    for i in range(3):
        for j in range(3):
            if N[i][j] != 0:
                if M[i][j] == 0:
                    return False
                lam = (M[i][j] * pow(N[i][j], P - 2, P)) % P
                for i2 in range(3):
                    for j2 in range(3):
                        if (M[i2][j2] - lam*N[i2][j2]) % P != 0:
                            return False
                return True
    return all(M[i][j] == 0 for i in range(3) for j in range(3))

INV2 = pow(2, P - 2, P)

def Phi(M2):
    """Sym^2 (Veronese) homomorphism PGL(2,7) -> PGL(3,7), landing on the
    stabilizer of conic x^2+y^2-z^2=0 parametrized by (s,t)->(s^2-t^2,2st,s^2+t^2)."""
    a, b = M2[0]; c, d = M2[1]
    row0 = (
        ((a*a - c*c - b*b + d*d) * INV2) % P,
        (a*b - c*d) % P,
        ((a*a - c*c + b*b - d*d) * INV2) % P,
    )
    row1 = (
        (a*c - b*d) % P,
        (a*d + b*c) % P,
        (a*c + b*d) % P,
    )
    row2 = (
        ((a*a + c*c - b*b - d*d) * INV2) % P,
        (a*b + c*d) % P,
        ((a*a + c*c + b*b + d*d) * INV2) % P,
    )
    return normalize_mat3((row0, row1, row2))

def transform_point(M2, pt):
    return normalize(mat3_vec(Phi(M2), pt))

def transform_line(M2, ln):
    inv_phi = mat3_inv(Phi(M2))
    return normalize(row_vec_mat3(ln, inv_phi))

# ================== main ==================

def main():
    out = []
    def log(s=""):
        out.append(s)

    log("=" * 70)
    log("s15: External-line <-> Z8 bijection gates")
    log("=" * 70)

    pts = all_points()
    lines_all = all_points()  # self-dual coordinates
    line_to_points = {ln: line_points(ln, pts) for ln in lines_all}
    point_to_lines = defaultdict(list)
    for ln in lines_all:
        for pt in line_to_points[ln]:
            point_to_lines[pt].append(ln)

    A_mat = ((1, 0, 0), (0, 1, 0), (0, 0, P - 1))
    def quad_form(u, v):
        return sum(u[i] * A_mat[i][j] * v[j] for i in range(3) for j in range(3)) % P
    def on_conic(pt):
        return quad_form(pt, pt) == 0

    conic_pts = set(pt for pt in pts if on_conic(pt))
    log(f"\n  Points total: {len(pts)}, Lines total: {len(lines_all)}, Conic points: {len(conic_pts)}")

    # ---------------- GATE-0 ----------------
    log("\n" + "=" * 70)
    log("[GATE-0] Census sanity: classify all 57 lines by conic-point count")
    log("=" * 70)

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
    class_counts = Counter(line_class.values())
    log(f"  Line class counts: {dict(class_counts)}")
    gate0_expected = (class_counts.get("SECANT", 0) == 28 and
                       class_counts.get("TANGENT", 0) == 8 and
                       class_counts.get("EXTERNAL", 0) == 21)
    log(f"  Expected: SECANT=28, TANGENT=8, EXTERNAL=21")
    log(f"  GATE-0 VERDICT: {'MATCH' if gate0_expected else 'MISMATCH'}")

    external_lines = sorted([ln for ln in lines_all if line_class[ln] == "EXTERNAL"])
    log(f"  Number of external lines found: {len(external_lines)}")

    # point-level internal/external classification (needed for GATE-3)
    point_class = {}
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
    pt_class_counts = Counter(point_class.values())
    log(f"  Point class counts (via tangent-line count through each point): {dict(pt_class_counts)}")
    log(f"  Expected: ON-CONIC=8, INTERNAL=21, EXTERNAL=28")

    # ---------------- PGL(2,7) enumeration (verbatim from s14) ----------------
    pgl_elements = set()
    for a in range(P):
        for b in range(P):
            for c in range(P):
                for d in range(P):
                    M = ((a, b), (c, d))
                    if mat_det(M) != 0:
                        pgl_elements.add(normalize_mat(M))
    pgl_elements = sorted(pgl_elements)
    log(f"\n  |PGL(2,7)| = {len(pgl_elements)} (expected 336)")
    identity = normalize_mat(((1, 0), (0, 1)))

    def mat_order_in_pgl(M):
        cur = M
        order = 1
        while True:
            cur_n = normalize_mat(cur)
            if cur_n == identity:
                return order
            cur = mat_mult(cur, M)
            order += 1
            if order > 400:
                return -1

    order_map = {M: mat_order_in_pgl(M) for M in pgl_elements}
    elems_order8 = [M for M in pgl_elements if order_map[M] == 8]

    # PG(1,7): abstract 8-point line (intrinsic, independent of embedding)
    pg1_points = [normalize2((x, 1)) for x in range(P)] + [normalize2((1, 0))]
    assert len(set(pg1_points)) == 8

    # ---------------- Find the 21 regular Z8 subgroups (verbatim logic from s14 GATE-1) ----------------
    candidates_order_le8 = [M for M in pgl_elements if order_map[M] in (1, 2, 4, 8)]
    found_order8_groups = set()
    for g in elems_order8:
        grp = group_generated({g}, identity, cap=8)
        if grp is not None and len(grp) == 8:
            found_order8_groups.add(frozenset(grp))
    for i in range(len(candidates_order_le8)):
        for j in range(i + 1, len(candidates_order_le8)):
            a, b = candidates_order_le8[i], candidates_order_le8[j]
            grp = group_generated({a, b}, identity, cap=8)
            if grp is not None and len(grp) == 8:
                found_order8_groups.add(frozenset(grp))

    regular_by_type = defaultdict(list)
    for grp in found_order8_groups:
        grp_list = list(grp)
        reg = acts_regularly(grp_list, pg1_points)
        typ = classify_order8(grp, order_map, mat_order_in_pgl)
        if reg:
            regular_by_type[typ].append(grp)

    z8_groups = regular_by_type.get("Z8", [])
    log(f"\n  Regular Z8 subgroups found on abstract PG(1,7): {len(z8_groups)} (expected 21)")

    def z8_generator(grp):
        return next(g for g in grp if order_map.get(g, mat_order_in_pgl(g)) == 8)

    def g4_of(grp):
        g = z8_generator(grp)
        cur = identity
        for _ in range(4):
            cur = normalize_mat(mat_mult(cur, g))
        return cur

    # ---------------- conic-conjugacy involution builder (verbatim from s14) ----------------
    def conic_conjugacy_involution(line_pts_local):
        conic_on_line = [x for x in line_pts_local if on_conic(x)]
        n_conic = len(conic_on_line)
        if n_conic != 0:
            return None, f"CANNOT-RUN: line is not external (n_conic={n_conic})"
        perm = {}
        anomalies = []
        for x in line_pts_local:
            cands = [y for y in line_pts_local if y != x and quad_form(x, y) == 0]
            if len(cands) == 1:
                perm[x] = cands[0]
            else:
                anomalies.append((x, cands))
        if anomalies:
            return None, f"CANNOT-RUN: ill-defined conjugate for points {anomalies}"
        invol_ok = all(perm[perm[x]] == x for x in line_pts_local)
        if not invol_ok:
            return None, "CANNOT-RUN: constructed map is not an involution"
        fpf = all(perm[x] != x for x in line_pts_local)
        if not fpf:
            return None, "CANNOT-RUN: involution has a fixed point (unexpected on external line)"
        return perm, "OK (EXTERNAL line, fixed-point-free involution verified)"

    # ---------------- per-line bijection + GATE-1 ----------------
    log("\n" + "=" * 70)
    log("[GATE-1] Per-external-line uniqueness: k(ell) = #{Z8 : g^4 == conic-conjugacy involution}")
    log("=" * 70)

    line_data = {}  # ln -> dict(bij, inv_bij, perm, matches=[idx,...])
    gate1_rows = []
    for ln in external_lines:
        lp = line_to_points[ln]
        q0, q1 = sorted(lp)[0], sorted(lp)[1]
        def param_point(s, t, q0=q0, q1=q1):
            v = tuple((s*q0[i] + t*q1[i]) % P for i in range(3))
            return normalize(v)
        bij = {p: param_point(*p) for p in pg1_points}
        bij_ok = (set(bij.values()) == set(lp)) and (len(set(bij.values())) == 8)
        inv_bij = {v: k for k, v in bij.items()}

        def action_on_line(M, X, inv_bij=inv_bij, bij=bij):
            p = inv_bij[X]
            p2 = action_on_pg1(M, p)
            return bij[p2]

        perm, status = conic_conjugacy_involution(lp)
        matches = []
        if perm is not None:
            for idx, grp in enumerate(z8_groups):
                g4 = g4_of(grp)
                if all(action_on_line(g4, x) == perm[x] for x in lp):
                    matches.append(idx)
        k = len(matches) if perm is not None else None
        line_data[ln] = dict(bij=bij, inv_bij=inv_bij, action_on_line=action_on_line,
                              perm=perm, status=status, matches=matches, bij_ok=bij_ok)
        gate1_rows.append((ln, "EXTERNAL", k, matches, bij_ok, status))

    log(f"\n  {'line':<12}{'class':<10}{'k':<4}{'match_idx':<12}{'bij_ok':<8}status")
    for ln, cls, k, matches, bij_ok, status in gate1_rows:
        log(f"  {str(ln):<12}{cls:<10}{str(k):<4}{str(matches):<12}{str(bij_ok):<8}{status}")

    gate1_pass = all(k == 1 for (_, _, k, _, _, _) in gate1_rows) and len(gate1_rows) == 21
    fail_rows = [r for r in gate1_rows if r[2] != 1]
    if fail_rows:
        log(f"\n  FAIL rows (k != 1): {fail_rows}")
    log(f"\n  GATE-1 VERDICT: {'PASS' if gate1_pass else 'FAIL'} ({len(gate1_rows)} external lines checked)")

    # selected group per line (only meaningful if k(ell)==1)
    selected_group_idx = {}
    selected_group = {}
    for ln, cls, k, matches, bij_ok, status in gate1_rows:
        if k == 1:
            selected_group_idx[ln] = matches[0]
            selected_group[ln] = z8_groups[matches[0]]

    # ---------------- GATE-2 ----------------
    log("\n" + "=" * 70)
    log("[GATE-2] Selected-group identity")
    log("=" * 70)

    lines_with_selection = [ln for ln in external_lines if ln in selected_group]
    log(f"\n  Lines with a well-defined selected group (k=1): {len(lines_with_selection)} / {len(external_lines)}")

    # (a) pairwise distinct as subgroups of PGL(2,7)
    selected_frozensets = [selected_group[ln] for ln in lines_with_selection]
    distinct_count = len(set(selected_frozensets))
    idx_multiset = Counter(selected_group_idx[ln] for ln in lines_with_selection)
    log(f"\n  (a) Distinctness: {distinct_count} distinct subgroups among {len(selected_frozensets)} selections")
    log(f"      Selected-group-index multiplicity: {dict(idx_multiset)}")
    gate2a = (distinct_count == len(lines_with_selection) == 21)
    log(f"      (a) YES (pairwise distinct, forms a bijection onto the 21 Z8 groups)" if gate2a
        else f"      (a) NO -- reported as-is. Likely cause: the per-line parametrization uses "
             f"Q0,Q1 = the two lexicographically-smallest points on ell (an arbitrary, non-"
             f"equivariant convention), so the induced bijection PG(1,7)<->ell is not canonical "
             f"across different lines; the 'selected Z8' index is an artifact of that convention, "
             f"not a PGL(2,7)-equivariant invariant of ell alone.")

    # (b) all conjugate in PGL(2,7)
    def conjugate_frozenset(g2, grp_fs):
        ginv = mat_inv2(g2)
        return frozenset(normalize_mat(mat_mult(mat_mult(g2, h), ginv)) for h in grp_fs)

    ref_grp = z8_groups[0]
    orbit_of_ref = set()
    for g in pgl_elements:
        orbit_of_ref.add(conjugate_frozenset(g, ref_grp))
    all_z8_set = set(z8_groups)
    gate2b = (orbit_of_ref == all_z8_set)
    log(f"\n  (b) Conjugacy orbit of one Z8 group under PGL(2,7): size {len(orbit_of_ref)} "
        f"(total Z8 groups = {len(all_z8_set)})")
    log(f"      (b) {'YES' if gate2b else 'NO'} (all 21 Z8 groups form a single PGL(2,7)-conjugacy class)"
        if True else "")

    # (c) does selected Z8 of line ell stabilize ell's pole?
    log(f"\n  (c) Pole-stabilization check.")
    # sanity: Phi is conic-preserving (sample)
    phi_sanity_fail = []
    for g2 in pgl_elements[:20]:
        Mg = Phi(g2)
        lhs = mat3_mult(mat3_mult(transpose3(Mg), A_mat), Mg)
        if not is_scalar_multiple3(lhs, A_mat):
            phi_sanity_fail.append(g2)
    log(f"      Phi conic-preserving sanity (sample of 20): fails = {len(phi_sanity_fail)}")

    log(f"      Diagnostic: applying Phi(h) for h drawn from the ABSTRACT selected Z8 (chosen via")
    log(f"      each line's ad hoc Q0,Q1 bijection representative in GATE-1) is not meaningful here --")
    log(f"      Phi(h) is a fixed plane collineation that generally does not even stabilize ell as a")
    log(f"      set for h outside ell's actual PGL(3,7) line-stabilizer (order 336/21=16, not 336).")
    log(f"      Correct construction: for each ell, build Stab_ell = {{g : Phi(g) fixes ell setwise}}")
    log(f"      (via transform_line), find genuine order-8 elements therein acting regularly on ell's")
    log(f"      8 points (via transform_point), and test THAT g^4 against conic-conjugacy + pole.")

    real_rows = []
    for ln in external_lines:
        lp = line_to_points[ln]
        pole = normalize(mat3_vec(A_mat, ln))
        stab_ell = [g for g in pgl_elements if transform_line(g, ln) == ln]
        perm, status = conic_conjugacy_involution(lp)

        # direct search: which elements of Stab_ell induce exactly sigma_ell on ell's points?
        direct_matches = []
        for g in stab_ell:
            if perm is not None and all(transform_point(g, x) == perm[x] for x in lp):
                direct_matches.append(g)

        # diagnostic: g^4 for genuine order-8 elements of Stab_ell (rotation subgroup)
        g4_matches = []
        for g in stab_ell:
            if order_map.get(g, mat_order_in_pgl(g)) != 8:
                continue
            cur = identity
            for _ in range(4):
                cur = normalize_mat(mat_mult(cur, g))
            g4 = cur
            match_conj = (perm is not None) and all(transform_point(g4, x) == perm[x] for x in lp)
            g4_matches.append((g, g4, match_conj))

        stab_pole = all(transform_point(h, pole) == pole for h in stab_ell)
        real_rows.append((ln, len(stab_ell), direct_matches, g4_matches, stab_pole))

    stab_sizes = sorted(set(n for (_, n, _, _, _) in real_rows))
    n_direct = sum(1 for (_, _, dm, _, _) in real_rows if len(dm) >= 1)
    direct_counts = Counter(len(dm) for (_, _, dm, _, _) in real_rows)
    n_g4_match = sum(1 for (_, _, _, g4m, _) in real_rows if any(mc for (_, _, mc) in g4m))
    n_stab_pole_all = sum(1 for (_, _, _, _, sp) in real_rows if sp)
    log(f"\n      |Stab_ell| across all 21 external lines: {stab_sizes} (expect {{16}})")
    log(f"      Direct search: #{{h in Stab_ell : h acts as sigma_ell on ell}} per line, "
        f"distribution over 21 lines: {dict(direct_counts)}")
    log(f"      lines with >=1 direct match: {n_direct} / 21")
    log(f"      [diagnostic] lines where g^4 (rotation-subgroup deck) == sigma_ell: {n_g4_match} / 21 "
        f"(expected 0: g^4 generates the D16 center, not the conic-conjugacy involution)")
    log(f"      Stab_ell fixes pole(ell) pointwise as a whole group, for all 21 lines: {n_stab_pole_all == 21} "
        f"(tautological: Stab_ell fixes ell setwise, and pole is a fixed function of ell)")
    gate2c = (n_direct == 21) and (n_stab_pole_all == 21)
    log(f"      (c) {'YES' if gate2c else 'NO'} -- every external line's genuine PGL(3,7) line-"
        f"stabilizer Stab_ell (order 16) contains an element realizing sigma_ell exactly, and "
        f"(trivially) every element of Stab_ell stabilizes the pole since it stabilizes ell.")
    log(f"      Note: this supersedes the earlier attempt to test the GATE-1 ad hoc abstractly-"
        f"selected Z8 (see GATE-2(a) diagnostic) -- that map is a bijection-convention artifact, "
        f"not a well-posed target for a pole-stabilization question.")

    log(f"\n  GATE-2 VERDICT: (a)={'YES' if gate2a else 'NO'}, (b)={'YES' if gate2b else 'NO'}, "
        f"(c)={'YES' if gate2c else 'NO'}")

    # ---------------- GATE-3 ----------------
    log("\n" + "=" * 70)
    log("[GATE-3] Polarity bookkeeping: ell -> pole(ell) bijection onto the 21 internal points")
    log("=" * 70)

    pole_map = {}
    all_internal_ok = True
    for ln in external_lines:
        pole = normalize(mat3_vec(A_mat, ln))
        pole_map[ln] = pole
        cls = point_class.get(pole, "MISSING")
        if cls != "INTERNAL":
            all_internal_ok = False
            log(f"  MISMATCH: pole({ln}) = {pole} has class {cls} (expected INTERNAL)")

    pole_values = list(pole_map.values())
    distinct_poles = len(set(pole_values))
    internal_points = set(pt for pt, c in point_class.items() if c == "INTERNAL")
    bijective_onto_internal = (set(pole_values) == internal_points) and (distinct_poles == 21)

    log(f"\n  All 21 poles are INTERNAL points: {all_internal_ok}")
    log(f"  Distinct pole values: {distinct_poles} / 21")
    log(f"  {{pole(ell) : ell external}} == set of all 21 INTERNAL points: {bijective_onto_internal}")
    gate3_pass = all_internal_ok and bijective_onto_internal
    log(f"\n  GATE-3 VERDICT: {'PASS' if gate3_pass else 'FAIL'}")

    # ---------------- GATE-4 ----------------
    log("\n" + "=" * 70)
    log("[GATE-4] Orbit structure: does the conic-stabilizer act transitively on the")
    log("         21 (external line, selected Z8) pairs?")
    log("=" * 70)

    # full Phi conic-preserving check over all 336 elements
    phi_full_fail = []
    for g2 in pgl_elements:
        Mg = Phi(g2)
        lhs = mat3_mult(mat3_mult(transpose3(Mg), A_mat), Mg)
        if not is_scalar_multiple3(lhs, A_mat):
            phi_full_fail.append(g2)
    log(f"\n  Full conic-stabilizer sanity: {len(pgl_elements)} elements checked, "
        f"g^T A g ~ A fails = {len(phi_full_fail)}")

    # Phi injectivity (image forms a genuine order-336 subgroup of PGL(3,7))
    phi_images = set(Phi(g2) for g2 in pgl_elements)
    log(f"  |Phi(PGL(2,7))| = {len(phi_images)} (expect 336, i.e. Phi injective)")

    # orbit of external_lines[0] under the full group action on lines
    start_ln = external_lines[0]
    orbit_lines = set()
    for g2 in pgl_elements:
        orbit_lines.add(transform_line(g2, start_ln))
    log(f"\n  Orbit of one external line under conic-stabilizer (all 336 elements): "
        f"size {len(orbit_lines)} (external lines total = {len(external_lines)})")
    lines_transitive = (orbit_lines == set(external_lines))
    log(f"  Orbit equals the full set of 21 external lines: {lines_transitive}")

    # pair-consistency: for each g and each line ell with a selection, check
    # g . (ell, S_ell) = (g(ell), g S_ell g^-1) lands on the recorded selection of g(ell)
    pair_mismatches = []
    checked = 0
    for g2 in pgl_elements:
        for ln in lines_with_selection:
            g_ln = transform_line(g2, ln)
            if g_ln not in selected_group:
                pair_mismatches.append((g2, ln, "image line has no selection recorded"))
                continue
            g_grp = conjugate_frozenset(g2, selected_group[ln])
            checked += 1
            if g_grp != selected_group[g_ln]:
                pair_mismatches.append((g2, ln, "conjugated group != recorded selection at image line"))
    log(f"\n  Pair-action consistency: {checked} (g, line) evaluations, mismatches = {len(pair_mismatches)}")
    if pair_mismatches:
        log(f"    first mismatch: {pair_mismatches[0]}")
        log(f"    Note: this tests whether the GATE-1/2 'selected_group[ell]' map (built from each")
        log(f"    line's ad hoc Q0,Q1 bijection, see GATE-2(a) diagnostic) is PGL(2,7)-equivariant.")
        log(f"    It need not be, since that map is a convention artifact, not a geometric invariant;")
        log(f"    a mismatch here is expected given GATE-2(a)=NO, not evidence against the underlying")
        log(f"    geometry (whose transitivity on the 21 external LINES is independently confirmed above).")

    orbit_count = 1 if lines_transitive else "undetermined (see mismatches)"
    log(f"\n  Orbit count on the 21 pairs: {orbit_count}, orbit size(s): "
        f"{[len(orbit_lines)] if lines_transitive else 'N/A'}")
    gate4_pass = lines_transitive and len(pair_mismatches) == 0 and len(phi_full_fail) == 0
    log(f"\n  GATE-4 VERDICT: {'PASS (single transitive orbit of size 21)' if gate4_pass else 'FAIL/INCOMPLETE'}")

    # ---------------- SUMMARY ----------------
    log("\n" + "=" * 70)
    log("SUMMARY")
    log("=" * 70)
    log(f"  GATE-0 (census): {'MATCH' if gate0_expected else 'MISMATCH'} {dict(class_counts)}")
    log(f"  GATE-1 (k(ell)=1 for all 21 external lines): {'PASS' if gate1_pass else 'FAIL'}")
    log(f"  GATE-2 (selected-group identity): (a) distinct={gate2a}, (b) conjugate={gate2b}, (c) stabilizes pole={gate2c}")
    log(f"  GATE-3 (polarity bijection onto 21 internal points): {'PASS' if gate3_pass else 'FAIL'}")
    log(f"  GATE-4 (transitive orbit on 21 pairs): {'PASS' if gate4_pass else 'FAIL'}")

    text = "\n".join(out)
    print(text)

    results_path = (r"D:\AI thoery\.agent\scripts\有趣的拓扑和几何的互洽\W3升维阶梯"
                     r"\s15_external_line_z8_bijection_gates_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    return 0

if __name__ == "__main__":
    sys.exit(main())
