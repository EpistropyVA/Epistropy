# -*- coding: utf-8 -*-
"""
s17: affine frame lock -- infinity-line choice = origin lock = 45-degree rotation
Z8 = double lock at p=7.

Reuses s15/s16 machinery verbatim (PG(2,7) construction, conic A=diag(1,1,-1),
point/line classification, polarity pole(ell)=A.ell, PGL(2,7) enumeration,
Veronese homomorphism Phi: PGL(2,7) -> PGL(3,7), per-line stabilizer Stab_ell,
located unique Z8 <= Stab_ell).

New in s17: (1) identify line-at-infinity z=0 as the external line whose pole
is the affine center; (2) enumerate the 8 conic points in the affine chart
z=1 and check the axis/diagonal octant structure; (3) build the 45-degree
projective rotation R directly (not via Phi) and verify it IS the Z8 located
by s15/s16 machinery for Stab(line-at-infinity); (4) recount conic order p+1
and QR(2 mod p) across p=3,5,7,11 to show the double lock at p=7;
(5) recount conic-group transitivity on the 21 internal points (no lock at
the projective layer).

Exact arithmetic mod p throughout, no floating point.
"""

import sys
from collections import Counter

P = 7

# ================== verbatim from s15/s16 (P=7 fixed machinery) ==================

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

IDENTITY3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

INV2 = pow(2, P - 2, P)

def Phi(M2):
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


def main():
    out = []
    def log(s=""):
        out.append(s)

    log("=" * 70)
    log("s17: affine frame lock -- infinity-line choice = origin lock = ")
    log("     45-degree rotation Z8 = double lock at p=7")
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

    external_lines = sorted([ln for ln in lines_all if line_class[ln] == "EXTERNAL"])
    secant_lines = sorted([ln for ln in lines_all if line_class[ln] == "SECANT"])
    internal_points = sorted([pt for pt, c in point_class.items() if c == "INTERNAL"])

    all_gates_pass = True

    # ---------------- GATE-1 ----------------
    log("\n" + "=" * 70)
    log("[GATE-1] infinity line = external, pole = affine center")
    log("=" * 70)

    ell_inf = normalize((0, 0, 1))
    n_conic_on_ellinf = len(set(line_to_points[ell_inf]) & conic_pts)
    g1a = (n_conic_on_ellinf == 0) and (line_class[ell_inf] == "EXTERNAL")
    log(f"\n  line-at-infinity ell_inf = {ell_inf}")
    log(f"  conic points on ell_inf: {n_conic_on_ellinf} (expect 0), class={line_class[ell_inf]}"
        f" -> {'PASS' if g1a else 'FAIL'}")

    pole_ellinf = pole_of(ell_inf)
    affine_center = normalize((0, 0, 1))
    g1b = (pole_ellinf == affine_center)
    log(f"  pole(ell_inf) = {pole_ellinf}, affine center = {affine_center} -> {'PASS' if g1b else 'FAIL'}")

    gate1_pass = g1a and g1b
    log(f"\n  GATE-1 VERDICT: {'PASS' if gate1_pass else 'FAIL'}")
    if gate1_pass:
        log("  ORIGIN-LOCK = INFINITY-LINE-CHOICE")
    all_gates_pass &= gate1_pass

    # ---------------- GATE-2 ----------------
    log("\n" + "=" * 70)
    log("[GATE-2] octant configuration -- 8 conic points in affine chart z=1")
    log("=" * 70)

    affine_conic_pts = set()
    for pt in conic_pts:
        a, b, c = pt
        if c == 0:
            log(f"\n  UNEXPECTED: conic point {pt} at infinity (c=0)")
            continue
        inv_c = pow(c, P - 2, P)
        affine_conic_pts.add(((a * inv_c) % P, (b * inv_c) % P))

    expected_axis = {(1, 0), (P - 1, 0), (0, 1), (0, P - 1)}
    expected_diag = {(2, 2), (2, P - 2), (P - 2, 2), (P - 2, P - 2)}
    expected_set = expected_axis | expected_diag

    log(f"\n  8 conic points, affine (x,y) with z=1 (mod {P}):")
    for pt in sorted(affine_conic_pts):
        tag = "axis" if pt in expected_axis else ("diagonal" if pt in expected_diag else "UNEXPECTED")
        log(f"    {pt}  [{tag}]")

    gate2_pass = (len(affine_conic_pts) == 8) and (affine_conic_pts == expected_set)
    log(f"\n  expected axis points {{(±1,0),(0,±1)}} = {sorted(expected_axis)}")
    log(f"  expected diagonal points {{(±2,±2)}}    = {sorted(expected_diag)}")
    log(f"\n  GATE-2 VERDICT: {'PASS' if gate2_pass else 'FAIL'}")
    all_gates_pass &= gate2_pass

    # ---------------- GATE-3 ----------------
    log("\n" + "=" * 70)
    log("[GATE-3] 45-degree rotation = the origin's Z8")
    log("=" * 70)

    # find c with 2c^2 = 1 mod P
    c_candidates = [c for c in range(1, P) if (2 * c * c) % P == 1]
    log(f"\n  candidates c with 2c^2=1 (mod {P}): {c_candidates}")
    gate3_items = []

    if not c_candidates:
        log("  CANNOT-RUN: no c with 2c^2=1 mod 7 -- unexpected")
        gate3_pass = False
    else:
        c = c_candidates[0]
        log(f"  using c = {c}  (2*{c}^2 = {(2*c*c) % P} mod {P})")

        R = ((c, (-c) % P, 0), (c, c, 0), (0, 0, 1))
        log(f"  R (projective, affine linear part) = {R}")

        # (a) R preserves the conic: R^T A R propto A
        RtAR = mat3_mult(transpose3(R), mat3_mult(A_mat, R))
        item_a = (normalize_mat3(RtAR) == normalize_mat3(A_mat))
        gate3_items.append(("(a) R preserves conic: R^T A R propto A", item_a))
        log(f"\n  (a) R^T A R propto A: normalize(R^T A R)={normalize_mat3(RtAR)} "
            f"vs normalize(A)={normalize_mat3(A_mat)} -> {'PASS' if item_a else 'FAIL'}")

        # (b) R has order 8 as a collineation
        cur = IDENTITY3
        order = None
        powers = [IDENTITY3]
        for k in range(1, 17):
            cur = normalize_mat3(mat3_mult(cur, R))
            powers.append(cur)
            if cur == IDENTITY3:
                order = k
                break
        item_b = (order == 8)
        gate3_items.append(("(b) R has order 8", item_b))
        log(f"  (b) order(R) as projective collineation = {order} -> {'PASS' if item_b else 'FAIL'}")

        # (c) R^4 = diag(-1,-1,1) = affine antipodal map about center
        R4 = powers[4] if order is not None and len(powers) > 4 else normalize_mat3(mat3_mult(mat3_mult(mat3_mult(R, R), R), R))
        antipodal = normalize_mat3(((P - 1, 0, 0), (0, P - 1, 0), (0, 0, 1)))
        item_c = (R4 == antipodal)
        gate3_items.append(("(c) R^4 = diag(-1,-1,1) antipodal", item_c))
        log(f"  (c) R^4 = {R4}, antipodal diag(-1,-1,1) normalized = {antipodal} -> {'PASS' if item_c else 'FAIL'}")

        # (d) R acts on the 8 conic points as a single 8-cycle alternating axis-diagonal
        def apply3(M, pt):
            return normalize(mat3_vec(M, pt))

        conic_sorted = sorted(conic_pts)
        start = conic_sorted[0]
        cyc = [start]
        cur_pt = start
        for _ in range(7):
            cur_pt = apply3(R, cur_pt)
            cyc.append(cur_pt)
        back = apply3(R, cyc[-1])
        is_8cycle = (len(set(cyc)) == 8) and (back == start)

        def cls_of_affine(pt):
            a, b, cc = pt
            if cc == 0:
                return "INF"
            inv_c = pow(cc, P - 2, P)
            ap = ((a * inv_c) % P, (b * inv_c) % P)
            if ap in expected_axis:
                return "axis"
            if ap in expected_diag:
                return "diagonal"
            return "UNEXPECTED"

        tags = [cls_of_affine(pt) for pt in cyc]
        alternates = all(tags[i] != tags[(i + 1) % 8] for i in range(8)) and set(tags) == {"axis", "diagonal"}
        item_d = is_8cycle and alternates
        gate3_items.append(("(d) single 8-cycle alternating axis-diagonal", item_d))
        log(f"  (d) 8-cycle: {cyc}")
        log(f"      tags:     {tags}")
        log(f"      distinct=8: {len(set(cyc))==8}, closes: {back==start}, alternates: {alternates} "
            f"-> {'PASS' if item_d else 'FAIL'}")

        # (e) <R> = the unique Z8 inside Stab(ell_inf), located by s15/s16 machinery
        pgl_elements = set()
        for a in range(P):
            for b in range(P):
                for cc in range(P):
                    for d in range(P):
                        M = ((a, b), (cc, d))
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

        order_map = {M: mat_order_in_pgl(M) for M in pgl_elements}

        stab_ellinf = [g for g in pgl_elements if transform_line(g, ell_inf) == ell_inf]
        order8_elems = [g for g in stab_ellinf if order_map.get(g, -1) == 8]

        z8_grp_2x2 = None
        z8_status = "OK"
        if len(order8_elems) != 4:
            z8_status = f"CANNOT-RUN: expected 4 order-8 elements in Stab(ell_inf), found {len(order8_elems)}"
        else:
            cand = group_generated({order8_elems[0]}, identity2, cap=8)
            if cand is None or len(cand) != 8:
                z8_status = "CANNOT-RUN: order-8 element did not generate an order-8 group"
            elif not all(g in cand for g in order8_elems):
                z8_status = "CANNOT-RUN: the 4 order-8 elements do not all lie in one cyclic Z8"
            else:
                z8_grp_2x2 = cand

        r_stabilizes_ellinf = False
        z8_from_R = set()
        z8_from_s16 = set()
        item_e = False
        if z8_grp_2x2 is not None:
            # R stabilizes ell_inf as a line? Check R (3x3) fixes ell_inf under the *line* action:
            # a line ell is stabilized by collineation M iff M^{-T} ell propto ell (dual action),
            # equivalently ell . M^{-1} propto ell. Use direct row-vector transform.
            Rinv = mat3_inv(R)
            ell_img = normalize(row_vec_mat3(ell_inf, Rinv))
            r_stabilizes_ellinf = (ell_img == ell_inf)

            z8_from_R = set(normalize_mat3(m) for m in powers[:8])
            z8_from_s16 = set(normalize_mat3(Phi(g)) for g in z8_grp_2x2)
            item_e = r_stabilizes_ellinf and (z8_from_R == z8_from_s16)

        gate3_items.append(("(e) <R> = unique Z8 in Stab(ell_inf) (s15/s16 located)", item_e))
        log(f"\n  (e) z8_status(Stab_ell_inf)={z8_status}")
        log(f"      R stabilizes ell_inf: {r_stabilizes_ellinf}")
        log(f"      |<R> as set of normalized 3x3 mats| = {len(z8_from_R)}, "
            f"|Phi(Z8_s16)| = {len(z8_from_s16)}, equal-as-sets: {z8_from_R == z8_from_s16 if z8_from_R and z8_from_s16 else 'N/A'}"
            f" -> {'PASS' if item_e else 'FAIL'}")

        # (f) R^4's pairing of the 8 conic points = the 4 diameters = affine antipodal pairs
        pairing_R4 = {}
        for pt in conic_pts:
            pairing_R4[pt] = apply3(R4, pt)
        involution_ok = all(pairing_R4[pairing_R4[x]] == x for x in conic_pts)
        fpf_ok = all(pairing_R4[x] != x for x in conic_pts)

        def to_affine(pt):
            a, b, cc = pt
            inv_c = pow(cc, P - 2, P)
            return ((a * inv_c) % P, (b * inv_c) % P)

        antipodal_ok = True
        mismatches_f = []
        for x in conic_pts:
            xa = to_affine(x)
            ya = to_affine(pairing_R4[x])
            expect = ((-xa[0]) % P, (-xa[1]) % P)
            if ya != expect:
                antipodal_ok = False
                mismatches_f.append((xa, ya, expect))

        item_f = involution_ok and fpf_ok and antipodal_ok
        gate3_items.append(("(f) R^4 pairing = 4 diameters = affine antipodal pairs", item_f))
        log(f"\n  (f) R^4 involution on conic points: {involution_ok}, fixed-point-free: {fpf_ok}, "
            f"matches (x,y)<->(-x,-y): {antipodal_ok} -> {'PASS' if item_f else 'FAIL'}")
        if mismatches_f:
            log(f"      first mismatch (affine x, R^4(x), expected -x): {mismatches_f[0]}")

        gate3_pass = all(v for _, v in gate3_items)

    log("\n  GATE-3 item summary:")
    for name, v in gate3_items:
        log(f"    {name}: {'PASS' if v else 'FAIL'}")
    log(f"\n  GATE-3 VERDICT: {'PASS' if gate3_pass else 'FAIL'}")
    all_gates_pass &= gate3_pass

    # ---------------- GATE-4 ----------------
    log("\n" + "=" * 70)
    log("[GATE-4] why 7 -- double lock")
    log("=" * 70)

    def count_conic_points_modp(p):
        seen = set()
        for a in range(p):
            for b in range(p):
                for cc in range(p):
                    if a == 0 and b == 0 and cc == 0:
                        continue
                    if (a * a + b * b - cc * cc) % p == 0:
                        seen.add(normalize((a, b, cc), p))
        return len(seen)

    def is_QR(x, p):
        x = x % p
        if x == 0:
            return None
        return pow(x, (p - 1) // 2, p) == 1

    def has_sqrt(x, p):
        x = x % p
        for r in range(p):
            if (r * r) % p == x:
                return r
        return None

    log("\n  (i) conic order p+1, computed directly on x^2+y^2=z^2:")
    primes_i = [3, 5, 7, 11]
    lock_i_rows = []
    for p in primes_i:
        n = count_conic_points_modp(p)
        ok = (n == p + 1)
        lock_i_rows.append((p, n, p + 1, ok))
        log(f"    p={p:<3} conic points = {n:<4} (expect p+1={p+1:<3}) -> {'PASS' if ok else 'FAIL'}"
            f"{'   <- SHELL=8' if n == 8 else ''}")
    lock_i_ok = all(ok for _, _, _, ok in lock_i_rows)
    shell8_primes = [p for p, n, _, _ in lock_i_rows if n == 8]
    lock_i_unique = (shell8_primes == [7])
    log(f"\n  lock (i): conic order formula verified for p in {primes_i}: {'PASS' if lock_i_ok else 'FAIL'}")
    log(f"  shell=8 occurs only at p={shell8_primes} -> SHELL-8-FORCES-P7: {'PASS' if lock_i_unique else 'FAIL'}")

    log("\n  (ii) 45-degree step exists iff 2 is a QR mod p iff p == +/-1 mod 8:")
    lock_ii_rows = []
    for p in primes_i:
        qr2 = is_QR(2, p)
        r = has_sqrt(2, p)
        mod8 = p % 8
        pred = (mod8 == 1 or mod8 == 7)  # p == +/-1 mod 8
        consistent = (qr2 == pred)
        lock_ii_rows.append((p, qr2, r, mod8, pred, consistent))
        log(f"    p={p:<3} 2 is QR: {str(qr2):<5} sqrt(2)={str(r):<5} p mod 8={mod8:<2} "
            f"p==+/-1 mod 8: {str(pred):<5} Euler<->direct-search consistent: {consistent}")
    lock_ii_ok = all(row[5] for row in lock_ii_rows)
    qr2_primes = [row[0] for row in lock_ii_rows if row[1]]
    log(f"\n  lock (ii) computational check (Euler criterion matches direct sqrt search "
        f"for p in {primes_i}): {'PASS' if lock_ii_ok else 'FAIL'}")
    log(f"  2 is QR at p in {qr2_primes}")

    p7_has_both = (7 in shell8_primes) and (7 in qr2_primes)
    log(f"\n  SHELL-8-FORCES-P7: shell=8 uniquely at p=7 (from lock i)")
    log(f"  SQRT2-EXISTS-AT-P7: 2 is QR mod 7 (7 == -1 mod 8) (from lock ii)")
    log(f"  coincidence at p=7: both hold simultaneously -> {p7_has_both}")
    log("\n  NOTE (honest framing, not inflated): lock (i) ALONE already determines p=7")
    log("  uniquely (shell size 8 = p+1 forces p=7). Lock (ii) is a CONSISTENCY")
    log("  REQUIREMENT that p=7 happens to also satisfy (2 is QR mod 7, since 7=-1 mod 8);")
    log("  it is not an independent second derivation of p=7 from a disjoint premise.")

    gate4_pass = lock_i_ok and lock_i_unique and lock_ii_ok and p7_has_both
    log(f"\n  GATE-4 VERDICT: {'PASS' if gate4_pass else 'FAIL'}")
    all_gates_pass &= gate4_pass

    # ---------------- GATE-5 ----------------
    log("\n" + "=" * 70)
    log("[GATE-5] projective layer does not lock the origin (control)")
    log("=" * 70)

    pgl_elements5 = set()
    for a in range(P):
        for b in range(P):
            for cc in range(P):
                for d in range(P):
                    M = ((a, b), (cc, d))
                    if mat_det(M) != 0:
                        pgl_elements5.add(normalize_mat(M))
    pgl_elements5 = sorted(pgl_elements5)
    log(f"\n  |PGL(2,7)| = {len(pgl_elements5)} (expect 336)")

    base = internal_points[0]
    orbit = set()
    frontier = {base}
    while frontier:
        new_frontier = set()
        for pt in frontier:
            for g in pgl_elements5:
                img = transform_point(g, pt)
                if img not in orbit:
                    orbit.add(img)
                    new_frontier.add(img)
        frontier = new_frontier - orbit if False else (new_frontier - orbit)
        # simple closure: since group action, one full pass over generators from base suffices,
        # but to be safe compute full orbit via all group elements applied to base directly
        break
    # direct full-orbit computation (group already fully enumerated)
    orbit = set(transform_point(g, base) for g in pgl_elements5)

    transitive = (orbit == set(internal_points)) and (len(orbit) == 21)
    all_internal = all(point_class.get(pt) == "INTERNAL" for pt in orbit)
    log(f"\n  orbit of base point {base} under Phi(PGL(2,7)): size {len(orbit)} (expect 21)")
    log(f"  orbit == set of 21 INTERNAL points: {orbit == set(internal_points)}")
    log(f"  all orbit members classified INTERNAL: {all_internal}")

    gate5_pass = transitive and all_internal
    log(f"\n  GATE-5 VERDICT: {'PASS' if gate5_pass else 'FAIL'}")
    if gate5_pass:
        log("  PROJECTIVE-LAYER-DOES-NOT-LOCK-ORIGIN -- 21 legal frames;")
        log("  lock enters only with infinity-line designation.")
    all_gates_pass &= gate5_pass

    # ---------------- SUMMARY ----------------
    log("\n" + "=" * 70)
    log("SUMMARY")
    log("=" * 70)
    log(f"  GATE-1 (infinity line = external, pole = center): {'PASS' if gate1_pass else 'FAIL'}")
    log(f"  GATE-2 (octant configuration): {'PASS' if gate2_pass else 'FAIL'}")
    log(f"  GATE-3 (45-degree rotation = origin's Z8): {'PASS' if gate3_pass else 'FAIL'}")
    log(f"  GATE-4 (why 7 -- double lock): {'PASS' if gate4_pass else 'FAIL'}")
    log(f"  GATE-5 (projective layer control): {'PASS' if gate5_pass else 'FAIL'}")
    log(f"\n  ALL GATES: {'PASS' if all_gates_pass else 'FAIL'}")

    text = "\n".join(out)
    print(text)

    results_path = (r"D:\AI thoery\.agent\scripts\有趣的拓扑和几何的互洽\W3升维阶梯"
                     r"\s17_affine_frame_lock_gates_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    return 0 if all_gates_pass else 1


if __name__ == "__main__":
    sys.exit(main())
