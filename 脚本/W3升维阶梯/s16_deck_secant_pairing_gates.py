# -*- coding: utf-8 -*-
"""
s16: deck = secant pairing through the pole.

Reuses s15's machinery verbatim: PG(2,7) construction, conic A=diag(1,1,-1),
point/line classification (SECANT/TANGENT/EXTERNAL lines; ON-CONIC/INTERNAL/
EXTERNAL points via tangent-count), the Veronese homomorphism Phi: PGL(2,7)->
PGL(3,7) landing on the conic-stabilizer, per-line stabilizer Stab_ell (order
16, via transform_line), and the located cyclic Z8 <= Stab_ell (elements of
abstract PGL(2,7)-order 8 lying in Stab_ell; there are exactly 4 = phi(8),
all generating the SAME cyclic subgroup -- that is the "unique Z8" fact).

New in s16: deck = g^4 for that Z8 is evaluated as a permutation of the 8
CONIC points (via transform_point / Phi), not of ell's own 8 points. This is
compared against the partition of the 8 conic points induced by the 4 secant
lines through p = pole(ell).

Exact arithmetic over F_7 throughout. No floating point.
"""

import sys
from collections import defaultdict, Counter

P = 7

# ================== copied verbatim from s15 ==================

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

# ================== mat3 helpers (verbatim from s15) ==================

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

# ================== new: join / meet via cross product (self-dual coords) ==================

def cross(u, v):
    return normalize((
        (u[1]*v[2] - u[2]*v[1]) % P,
        (u[2]*v[0] - u[0]*v[2]) % P,
        (u[0]*v[1] - u[1]*v[0]) % P,
    ))

def join_points(p, q):
    """Line through two distinct points p,q (self-dual coords: same cross-product formula)."""
    return cross(p, q)

def meet_lines(l1, l2):
    """Point of intersection of two distinct lines l1,l2."""
    return cross(l1, l2)


def main():
    out = []
    def log(s=""):
        out.append(s)

    log("=" * 70)
    log("s16: deck = secant pairing through the pole")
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

    # ---------------- SETUP: line classification ----------------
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
    setup_ok = (class_counts.get("SECANT", 0) == 28 and
                class_counts.get("TANGENT", 0) == 8 and
                class_counts.get("EXTERNAL", 0) == 21)
    if not setup_ok:
        log(f"  CANNOT-RUN: line census mismatch {dict(class_counts)}")
        text = "\n".join(out)
        print(text)
        results_path = (r"D:\AI thoery\.agent\scripts\有趣的拓扑和几何的互洽\W3升维阶梯"
                         r"\s16_deck_secant_pairing_gates_results.txt")
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        return 1
    log(f"  [setup] Line census: {dict(class_counts)} (SECANT=28, TANGENT=8, EXTERNAL=21) OK")

    external_lines = sorted([ln for ln in lines_all if line_class[ln] == "EXTERNAL"])
    tangent_lines = sorted([ln for ln in lines_all if line_class[ln] == "TANGENT"])
    secant_lines = sorted([ln for ln in lines_all if line_class[ln] == "SECANT"])

    # point-level internal/external classification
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
    setup_ok2 = (pt_class_counts.get("ON-CONIC", 0) == 8 and
                 pt_class_counts.get("INTERNAL", 0) == 21 and
                 pt_class_counts.get("EXTERNAL", 0) == 28)
    log(f"  [setup] Point census: {dict(pt_class_counts)} (ON-CONIC=8, INTERNAL=21, EXTERNAL=28) "
        f"{'OK' if setup_ok2 else 'MISMATCH'}")
    if not setup_ok2:
        log("  CANNOT-RUN: point census mismatch")
        text = "\n".join(out)
        print(text)
        results_path = (r"D:\AI thoery\.agent\scripts\有趣的拓扑和几何的互洽\W3升维阶梯"
                         r"\s16_deck_secant_pairing_gates_results.txt")
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        return 1

    # ---------------- GATE-1 (incidence census by point class) ----------------
    log("\n" + "=" * 70)
    log("[GATE-1] Incidence census by point class")
    log("=" * 70)

    expected = {
        "INTERNAL": {"SECANT": 4, "TANGENT": 0, "EXTERNAL": 4},
        "ON-CONIC": {"SECANT": 7, "TANGENT": 1, "EXTERNAL": 0},
        "EXTERNAL": {"SECANT": 3, "TANGENT": 2, "EXTERNAL": 3},
    }
    per_point_counts = {}
    for pt in pts:
        c = Counter(line_class[ln] for ln in point_to_lines[pt])
        per_point_counts[pt] = {"SECANT": c.get("SECANT", 0), "TANGENT": c.get("TANGENT", 0),
                                 "EXTERNAL": c.get("EXTERNAL", 0)}

    gate1_pass = True
    log(f"\n  {'class':<10}{'n_pts':<7}{'secant':<8}{'tangent':<9}{'external':<9}{'verdict'}")
    for cls in ("INTERNAL", "ON-CONIC", "EXTERNAL"):
        members = [pt for pt in pts if point_class[pt] == cls]
        exp = expected[cls]
        mism = [pt for pt in members if per_point_counts[pt] != exp]
        cls_pass = (len(mism) == 0) and (len(members) == {"INTERNAL": 21, "ON-CONIC": 8, "EXTERNAL": 28}[cls])
        gate1_pass = gate1_pass and cls_pass
        label = "  ORIGIN-NEVER-ON-SHELL" if cls == "INTERNAL" else ""
        log(f"  {cls:<10}{len(members):<7}{exp['SECANT']:<8}{exp['TANGENT']:<9}{exp['EXTERNAL']:<9}"
            f"{'PASS' if cls_pass else 'FAIL'}{label}")
        if mism:
            log(f"    mismatched points ({len(mism)}): {mism[:5]}{' ...' if len(mism) > 5 else ''}")

    log(f"\n  GATE-1 VERDICT: {'PASS' if gate1_pass else 'FAIL'} "
        f"(21/21 internal, 8/8 shell, 28/28 external)")

    # ---------------- PGL(2,7) enumeration ----------------
    pgl_elements = set()
    for a in range(P):
        for b in range(P):
            for c in range(P):
                for d in range(P):
                    M = ((a, b), (c, d))
                    if mat_det(M) != 0:
                        pgl_elements.add(normalize_mat(M))
    pgl_elements = sorted(pgl_elements)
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
    log(f"\n  |PGL(2,7)| = {len(pgl_elements)} (expected 336)")

    # polarity: pole(ell) = A . ell
    def pole_of(ln):
        return normalize(mat3_vec(A_mat, ln))

    # ---------------- GATE-2 (MAIN): deck = secant pairing through the pole ----------------
    log("\n" + "=" * 70)
    log("[GATE-2] MAIN -- deck = secant pairing through the pole")
    log("=" * 70)

    # sanity: bijection ell <-> pole(ell) onto the 21 internal points (needed to index by p)
    poles = {ln: pole_of(ln) for ln in external_lines}
    pole_set = set(poles.values())
    internal_points = sorted([pt for pt, c in point_class.items() if c == "INTERNAL"])
    poles_ok = (len(pole_set) == 21) and (pole_set == set(internal_points)) and \
               all(point_class[p] == "INTERNAL" for p in pole_set)
    log(f"\n  Polarity ell -> pole(ell) bijects onto the 21 internal points: {poles_ok}")

    gate2_rows = []
    n_pass = 0
    for ln in external_lines:
        p = poles[ln]

        # (a) secants through p, and the partition they induce on the 8 conic points
        secants_p = [s for s in secant_lines if dot(s, p) == 0]
        pairs_from_secants = []
        secant_pair_bad = False
        for s in secants_p:
            onc = [x for x in line_to_points[s] if x in conic_pts]
            if len(onc) != 2:
                secant_pair_bad = True
                continue
            pairs_from_secants.append(frozenset(onc))
        partition_a = set(pairs_from_secants)

        # (b) unique Z8 <= Stab_ell, deck = g^4 as permutation of the 8 conic points
        stab_ell = [g for g in pgl_elements if transform_line(g, ln) == ln]
        order8_elems = [g for g in stab_ell if order_map.get(g, -1) == 8]

        z8_status = "OK"
        deck_2x2 = None
        if len(order8_elems) != 4:
            z8_status = f"CANNOT-RUN: expected 4 order-8 elements in Stab_ell, found {len(order8_elems)}"
        else:
            z8_grp = group_generated({order8_elems[0]}, identity, cap=8)
            if z8_grp is None or len(z8_grp) != 8:
                z8_status = "CANNOT-RUN: order-8 element did not generate an order-8 group"
            elif not all(g in z8_grp for g in order8_elems):
                z8_status = "CANNOT-RUN: the 4 order-8 elements do not all lie in one cyclic Z8 (uniqueness fails)"
            else:
                g = order8_elems[0]
                cur = identity
                for _ in range(4):
                    cur = normalize_mat(mat_mult(cur, g))
                deck_2x2 = cur  # g^4

        partition_b = set()
        deck_status = z8_status
        if deck_2x2 is not None:
            deck_perm = {x: transform_point(deck_2x2, x) for x in conic_pts}
            involution_ok = all(deck_perm[deck_perm[x]] == x for x in conic_pts)
            fpf_ok = all(deck_perm[x] != x for x in conic_pts)
            if not involution_ok:
                deck_status = "CANNOT-RUN: g^4 is not an involution on the conic points"
            elif not fpf_ok:
                deck_status = "CANNOT-RUN: g^4 has a fixed point among conic points"
            else:
                for x in conic_pts:
                    partition_b.add(frozenset({x, deck_perm[x]}))
                deck_status = "OK"

        match = (not secant_pair_bad) and (len(secants_p) == 4) and (len(partition_a) == 4) and \
                (deck_status == "OK") and (len(partition_b) == 4) and (partition_a == partition_b)
        if match:
            n_pass += 1
        gate2_rows.append((ln, p, len(secants_p), len(partition_a), len(partition_b), match, z8_status, deck_status))

    log(f"\n  {'ell':<10}{'pole':<10}{'#secants':<10}{'#pairsA':<9}{'#pairsB':<9}{'match'}")
    for ln, p, nsec, npa, npb, match, zst, dst in gate2_rows:
        log(f"  {str(ln):<10}{str(p):<10}{nsec:<10}{npa:<9}{npb:<9}{'PASS' if match else 'FAIL'}")
        if not match:
            log(f"    z8_status={zst}  deck_status={dst}")

    gate2_pass = poles_ok and (n_pass == 21) and (len(gate2_rows) == 21)
    log(f"\n  GATE-2 VERDICT: {'PASS' if gate2_pass else 'FAIL'} ({n_pass}/21 internal points matched)")

    # stash per-line data needed for GATE-3
    gate2_data = {}
    for ln in external_lines:
        p = poles[ln]
        secants_p = [s for s in secant_lines if dot(s, p) == 0]
        stab_ell = [g for g in pgl_elements if transform_line(g, ln) == ln]
        order8_elems = [g for g in stab_ell if order_map.get(g, -1) == 8]
        z8_grp = None
        if len(order8_elems) == 4:
            cand = group_generated({order8_elems[0]}, identity, cap=8)
            if cand is not None and len(cand) == 8 and all(g in cand for g in order8_elems):
                z8_grp = cand
        gate2_data[ln] = dict(p=p, secants_p=secants_p, z8_grp=z8_grp)

    # ---------------- GATE-3 (4x2 realization) ----------------
    log("\n" + "=" * 70)
    log("[GATE-3] 4x2 realization -- Z8/<deck> ~= Z4 acts regularly on the 4 secants")
    log("=" * 70)

    n_gate3_pass = 0
    gate3_rows = []
    for ln in external_lines:
        d = gate2_data[ln]
        secants_p = d["secants_p"]
        z8_grp = d["z8_grp"]
        p = d["p"]

        if z8_grp is None or len(secants_p) != 4:
            gate3_rows.append((ln, "CANNOT-RUN: missing Z8 or not 4 secants"))
            continue

        pairs_of_secant = {}
        ok = True
        for s in secants_p:
            onc = [x for x in line_to_points[s] if x in conic_pts]
            if len(onc) != 2:
                ok = False
                break
            pairs_of_secant[s] = frozenset(onc)
        if not ok:
            gate3_rows.append((ln, "CANNOT-RUN: secant not meeting conic in 2 points"))
            continue

        pair_list = list(pairs_of_secant.values())  # 4 distinct pairs, in bijection with secants_p
        pair_set = set(pair_list)
        if len(pair_set) != 4:
            gate3_rows.append((ln, "CANNOT-RUN: secant->pair map not injective"))
            continue

        # action of z8_grp on the 4 pairs (well-defined check)
        well_defined = True
        perms = {}  # h -> dict pair->pair
        for h in z8_grp:
            hp = {}
            for pair in pair_list:
                a, b = tuple(pair)
                image = frozenset({transform_point(h, a), transform_point(h, b)})
                if image not in pair_set:
                    well_defined = False
                hp[pair] = image
            perms[h] = hp
        if not well_defined:
            gate3_rows.append((ln, "FAIL: Z8 action does not permute the 4 pairs (not well-defined)"))
            continue

        # kernel of Z8 -> S4(pairs)
        kernel = [h for h in z8_grp if all(perms[h][pair] == pair for pair in pair_list)]
        kernel_size = len(kernel)

        # image acts regularly (transitive + free) on 4 pairs iff |image|=4 and orbit of base pair = all 4
        base_pair = pair_list[0]
        orbit = set(perms[h][base_pair] for h in z8_grp)
        transitive = (orbit == pair_set)
        image_size = 8 // kernel_size if kernel_size > 0 else None
        regular = transitive and (image_size == 4) and (kernel_size == 2)

        # kernel should be exactly <deck>
        deck_2x2 = None
        g = next(x for x in z8_grp if order_map.get(x, -1) == 8)
        cur = identity
        for _ in range(4):
            cur = normalize_mat(mat_mult(cur, g))
        deck_2x2 = cur
        kernel_is_deck_subgroup = (set(kernel) == {identity, deck_2x2})

        row_pass = well_defined and transitive and regular and kernel_is_deck_subgroup
        if row_pass:
            n_gate3_pass += 1
        gate3_rows.append((ln, f"kernel_size={kernel_size} image_size={image_size} "
                                f"transitive={transitive} regular={regular} "
                                f"kernel=<deck>={kernel_is_deck_subgroup} -> "
                                f"{'PASS' if row_pass else 'FAIL'}"))

    log(f"\n  {'ell':<10}detail")
    for ln, detail in gate3_rows:
        log(f"  {str(ln):<10}{detail}")

    gate3_pass = (n_gate3_pass == 21) and (len(gate3_rows) == 21)
    log(f"\n  GATE-3 VERDICT: {'PASS' if gate3_pass else 'FAIL'} ({n_gate3_pass}/21)")
    if gate3_pass:
        log("  SEWING-4x2-REALIZED: 4 secants x 2 shell-points, deck = within-secant swap.")

    # ---------------- GATE-4 (trichotomy closure) ----------------
    log("\n" + "=" * 70)
    log("[GATE-4] Trichotomy closure")
    log("=" * 70)

    # tangent line at each shell point
    tangent_at = {}
    for x in conic_pts:
        tx = [ln for ln in point_to_lines[x] if line_class[ln] == "TANGENT"]
        tangent_at[x] = tx[0] if len(tx) == 1 else None
    tangent_at_ok = all(v is not None for v in tangent_at.values()) and len(tangent_at) == 8
    log(f"\n  Each shell point has a unique tangent line: {tangent_at_ok} (8/8)")

    # secant(join of i,j) -> pole  vs  tangent_i meet tangent_j
    secant_to_pair = {}
    secant_bad = []
    for s in secant_lines:
        onc = [x for x in line_to_points[s] if x in conic_pts]
        if len(onc) != 2:
            secant_bad.append(s)
            continue
        secant_to_pair[s] = frozenset(onc)

    mismatches = []
    pole_to_secant = {}
    for s, pair in secant_to_pair.items():
        i, j = tuple(pair)
        pole_s = pole_of(s)
        ti, tj = tangent_at[i], tangent_at[j]
        meet_pt = meet_lines(ti, tj) if (ti is not None and tj is not None) else None
        if meet_pt != pole_s:
            mismatches.append((s, pair, pole_s, meet_pt))
        pole_to_secant.setdefault(pole_s, []).append(s)

    n_secants_checked = len(secant_to_pair)
    n_match = n_secants_checked - len(mismatches)
    log(f"\n  secant(i,j) -> pole(secant) == tangent_i meet tangent_j: {n_match}/{n_secants_checked} match")
    if mismatches:
        log(f"    first mismatch: {mismatches[0]}")

    # bijection: 28 secants <-> 28 external points == C(8,2) shell pairs
    external_points = set(pt for pt, c in point_class.items() if c == "EXTERNAL")
    pole_values = set(pole_to_secant.keys())
    poles_are_external = all(point_class.get(pv) == "EXTERNAL" for pv in pole_values)
    injective = all(len(v) == 1 for v in pole_to_secant.values())
    bijective_28 = (len(pole_values) == 28) and (pole_values == external_points) and injective
    pairs_distinct = len(set(secant_to_pair.values())) == 28
    from math import comb
    log(f"\n  Secants total: {len(secant_lines)} (expect 28); distinct shell-pairs induced: "
        f"{len(set(secant_to_pair.values()))} (expect C(8,2)={comb(8,2)}) -> {'OK' if pairs_distinct else 'MISMATCH'}")
    log(f"  {{pole(secant)}} == 28 EXTERNAL points, injective: {bijective_28} "
        f"(poles all EXTERNAL: {poles_are_external}, distinct pole count: {len(pole_values)})")

    # tangent -> its own tangency point (8/8)
    tangent_pole_ok = 0
    tangent_rows = []
    for x in conic_pts:
        tx = tangent_at[x]
        pole_tx = pole_of(tx)
        ok = (pole_tx == x)
        if ok:
            tangent_pole_ok += 1
        tangent_rows.append((x, tx, pole_tx, ok))
    log(f"\n  Tangent line -> its own tangency point: {tangent_pole_ok}/8")

    # external line -> internal point (21/21, recount)
    ext_internal_ok = sum(1 for ln in external_lines if point_class.get(pole_of(ln)) == "INTERNAL")
    log(f"  External line -> internal point (recount): {ext_internal_ok}/21")

    gate4_pass = (tangent_at_ok and len(mismatches) == 0 and n_secants_checked == 28 and
                  bijective_28 and pairs_distinct and tangent_pole_ok == 8 and ext_internal_ok == 21)
    log(f"\n  GATE-4 VERDICT: {'PASS' if gate4_pass else 'FAIL'}")
    if gate4_pass:
        log("\n  Trichotomy ledger (completed):")
        log("    8  shell     (ON-CONIC) = conic cut")
        log("    21 internal  (INTERNAL) = addressing registers (Sylow)")
        log("    28 external  (EXTERNAL) = shell-pair shadows")

    # ---------------- SUMMARY ----------------
    log("\n" + "=" * 70)
    log("SUMMARY")
    log("=" * 70)
    log(f"  GATE-1 (incidence census by point class): {'PASS' if gate1_pass else 'FAIL'}")
    log(f"  GATE-2 (MAIN: deck = secant pairing through the pole): {'PASS' if gate2_pass else 'FAIL'} ({n_pass}/21)")
    log(f"  GATE-3 (4x2 realization): {'PASS' if gate3_pass else 'FAIL'} ({n_gate3_pass}/21)")
    log(f"  GATE-4 (trichotomy closure): {'PASS' if gate4_pass else 'FAIL'}")

    text = "\n".join(out)
    print(text)

    results_path = (r"D:\AI thoery\.agent\scripts\有趣的拓扑和几何的互洽\W3升维阶梯"
                     r"\s16_deck_secant_pairing_gates_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    return 0

if __name__ == "__main__":
    sys.exit(main())
