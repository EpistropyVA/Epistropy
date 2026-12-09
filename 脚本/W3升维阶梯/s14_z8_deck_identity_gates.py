# -*- coding: utf-8 -*-
"""
s14: Z8 deck-identity gates.
Reuses PG(2,7)/PGL(2,7)/group_generated machinery from s12 verbatim (copied functions).

GATE-1: reproduce s12's 21 D4 + 21 Z8 regular order-8 subgroups on PG(1,7) (sanity).
GATE-2: for each Z8 found -- unique involution, g^4 same for every order-8 generator,
        acts as 4 disjoint transpositions with no fixed point on the 8 points.
GATE-3: D4 census -- every D4 has exactly 5 involutions; print SU(2) obstruction theorem line.
GATE-4: conic conjugacy involution on a chosen pencil line (real PG(2,7) line, real conic
        x^2+y^2-z^2=0, matrix A=diag(1,1,-1)) vs g^4 of each Z8 (and involutions of each D4
        as control). Count k out of 21 Z8 groups where g^4 == conic-conjugacy involution.
GATE-4b: repeat GATE-4 across available line classes (secant/tangent/external) among the
         8 pencil lines through P0.

Exact arithmetic over F_7. No floating point.
"""

import itertools
import sys
from collections import defaultdict, Counter

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


P = 7

# ---------------- copied verbatim (trimmed) from s12 ----------------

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

# PG(1,7) + PGL(2,7) machinery (verbatim from s12 GATE-C)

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
    n_ord2 = oc.get(2, 0)
    n_ord4 = oc.get(4, 0)
    n_ord8 = oc.get(8, 0)
    if n_ord8 >= 1:
        return "Z8"
    if is_ab and n_ord2 == 7:
        return "Z2^3"
    if is_ab and n_ord4 == 2 and n_ord2 >= 1:
        return "Z4xZ2"
    if not is_ab and n_ord2 == 5 and n_ord4 == 2:
        return "D4(order8,dihedral)"
    if not is_ab and n_ord2 == 1 and n_ord4 == 6:
        return "Q8"
    return f"UNCLASSIFIED(orders={dict(oc)},abelian={is_ab})"

# ---------------- main ----------------

def main():
    out = []
    def log(s=""):
        out.append(s)

    log("="*70)
    log("s14: Z8 deck-identity gates")
    log("="*70)

    # ---- PG(2,7) real geometry: points, conic, chosen pencil line ----
    pts = all_points()
    lines = all_points()
    line_to_points = {ln: line_points(ln, pts) for ln in lines}
    point_to_lines = defaultdict(list)
    for ln in lines:
        for pt in line_to_points[ln]:
            point_to_lines[pt].append(ln)

    P0 = normalize((0, 0, 1))
    pencil_P0 = point_to_lines[P0]
    log(f"\n  P0 = {P0}, pencil through P0: {len(pencil_P0)} lines")

    # conic x^2+y^2-z^2=0, matrix A = diag(1,1,-1 mod 7)
    A = ((1, 0, 0), (0, 1, 0), (0, 0, P - 1))
    def quad_form(u, v):
        # u^T A v
        return sum(u[i] * A[i][j] * v[j] for i in range(3) for j in range(3)) % P
    def on_conic(pt):
        return quad_form(pt, pt) == 0

    conic_pts = set(pt for pt in pts if on_conic(pt))
    log(f"  Conic x^2+y^2=z^2 has {len(conic_pts)} points (expected 8)")

    # classify pencil lines by intersection with conic
    line_class = {}
    for ln in pencil_P0:
        n = len(set(line_to_points[ln]) & conic_pts)
        if n == 0:
            line_class[ln] = "EXTERNAL"
        elif n == 1:
            line_class[ln] = "TANGENT"
        elif n == 2:
            line_class[ln] = "SECANT"
        else:
            line_class[ln] = f"UNEXPECTED({n})"
    log(f"  Pencil line classes: {[(ln, line_class[ln]) for ln in pencil_P0]}")

    chosen_line = pencil_P0[0]
    line_pts = line_to_points[chosen_line]
    log(f"\n  Chosen pencil line ell = {chosen_line}, class = {line_class[chosen_line]}")
    log(f"  Points on ell (8): {line_pts}")

    # parametrize ell by PG(1,7): pick two base points Q0,Q1 on ell (first two sorted)
    Q0, Q1 = sorted(line_pts)[0], sorted(line_pts)[1]
    log(f"  Base points for parametrization: Q0={Q0}, Q1={Q1}")

    def param_point(s, t):
        v = tuple((s*Q0[i] + t*Q1[i]) % P for i in range(3))
        return normalize(v)

    pg1_points = []
    for x in range(P):
        pg1_points.append((x, 1))
    pg1_points.append((1, 0))
    pg1_points = [normalize2(v) for v in pg1_points]
    assert len(set(pg1_points)) == 8

    bij = {}
    for p in pg1_points:
        s, t = p
        bij[p] = param_point(s, t)
    bij_image = set(bij.values())
    bij_ok = (bij_image == set(line_pts)) and (len(bij) == 8) and (len(bij_image) == 8)
    log(f"  Bijection PG(1,7) <-> ell well-defined (8 distinct images, matches ell's points): {bij_ok}")
    inv_bij = {v: k for k, v in bij.items()}

    def action_on_line(M, X):
        p = inv_bij[X]
        p2 = action_on_pg1(M, p)
        return bij[p2]

    # ---- PGL(2,7) enumeration ----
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
    involutions = [M for M in pgl_elements if order_map[M] == 2]
    elems_order4 = [M for M in pgl_elements if order_map[M] == 4]
    elems_order8 = [M for M in pgl_elements if order_map[M] == 8]
    log(f"  Involutions: {len(involutions)}, order-4: {len(elems_order4)}, order-8: {len(elems_order8)}")

    # ---------------- GATE 1 ----------------
    log("\n" + "="*70)
    log("[GATE-1] Sanity reproduction: regular order-8 subgroups on PG(1,7)")
    log("="*70)

    candidates_order_le8 = [M for M in pgl_elements if order_map[M] in (1, 2, 4, 8)]
    found_order8_groups = set()
    for g in elems_order8:
        grp = group_generated({g}, identity, cap=8)
        if grp is not None and len(grp) == 8:
            found_order8_groups.add(frozenset(grp))
    for a, b in itertools.combinations(candidates_order_le8, 2):
        grp = group_generated({a, b}, identity, cap=8)
        if grp is not None and len(grp) == 8:
            found_order8_groups.add(frozenset(grp))

    log(f"  Total distinct order-8 subgroups found: {len(found_order8_groups)}")

    regular_by_type = defaultdict(list)
    for grp in found_order8_groups:
        grp_list = list(grp)
        reg = acts_regularly(grp_list, pg1_points)
        typ = classify_order8(grp, order_map, mat_order_in_pgl)
        if reg:
            regular_by_type[typ].append(grp)

    n_d4 = len(regular_by_type.get("D4(order8,dihedral)", []))
    n_z8 = len(regular_by_type.get("Z8", []))
    log(f"  Regular order-8 subgroups by type: D4={n_d4}, Z8={n_z8}, others={ {k:len(v) for k,v in regular_by_type.items() if k not in ('D4(order8,dihedral)','Z8')} }")

    gate1_expected = (n_d4 == 21 and n_z8 == 21)
    if gate1_expected:
        log("  GATE-1 VERDICT: MATCH (21 D4 + 21 Z8 reproduced)")
    else:
        log(f"  GATE-1 VERDICT: MISMATCH -- actual counts D4={n_d4}, Z8={n_z8} (expected 21/21)")

    z8_groups = regular_by_type.get("Z8", [])
    d4_groups = regular_by_type.get("D4(order8,dihedral)", [])

    # ---------------- GATE 2 ----------------
    log("\n" + "="*70)
    log("[GATE-2] Deck position forced in Z8: unique involution, g^4 well-defined, 4 disjoint transpositions")
    log("="*70)

    gate2_all_pass = True
    gate2_details = []
    for idx, grp in enumerate(z8_groups):
        grp_list = list(grp)
        invs_in_grp = [g for g in grp_list if order_map.get(g, mat_order_in_pgl(g)) == 2]
        unique_inv_ok = (len(invs_in_grp) == 1)

        gens = [g for g in grp_list if order_map.get(g, mat_order_in_pgl(g)) == 8]
        g4_values = set()
        for g in gens:
            cur = identity
            for _ in range(4):
                cur = normalize_mat(mat_mult(cur, g))
            g4_values.add(cur)
        g4_consistent = (len(g4_values) == 1)
        g4 = list(g4_values)[0] if g4_consistent else None
        g4_matches_inv = g4_consistent and unique_inv_ok and (g4 == invs_in_grp[0])

        # action on pg1_points: 4 disjoint transpositions, no fixed point
        if g4_consistent:
            perm_pairs = []
            fixed = 0
            seen_pts = set()
            for p in pg1_points:
                q = action_on_pg1(g4, p)
                if q == p:
                    fixed += 1
                if p not in seen_pts:
                    perm_pairs.append((p, q))
                    seen_pts.add(p)
                    seen_pts.add(q)
            n_transp = sum(1 for p, q in perm_pairs if p != q)
            shape_ok = (fixed == 0 and n_transp == 4)
        else:
            shape_ok = False
            fixed = None
            n_transp = None

        grp_pass = unique_inv_ok and g4_consistent and g4_matches_inv and shape_ok
        gate2_all_pass = gate2_all_pass and grp_pass
        gate2_details.append((idx, len(invs_in_grp), g4_consistent, g4_matches_inv, fixed, n_transp, grp_pass))

    log(f"  Checked {len(z8_groups)} Z8 groups.")
    for idx, ninv, g4c, g4m, fixed, ntr, gp in gate2_details:
        log(f"    Z8 #{idx}: n_involutions={ninv}, g^4 consistent across generators={g4c}, "
            f"g^4==the involution={g4m}, fixed_points={fixed}, transpositions={ntr}, PASS={gp}")

    log(f"\n  GATE-2 VERDICT: {'PASS' if (gate2_all_pass and len(z8_groups) == 21) else 'FAIL'} "
        f"(all {len(z8_groups)} Z8 groups checked)")

    # ---------------- GATE 3 ----------------
    log("\n" + "="*70)
    log("[GATE-3] D4 spin obstruction census")
    log("="*70)

    d4_inv_counts = []
    for grp in d4_groups:
        n_inv = sum(1 for g in grp if order_map.get(g, mat_order_in_pgl(g)) == 2)
        d4_inv_counts.append(n_inv)
    all_five = all(n == 5 for n in d4_inv_counts)
    log(f"  Checked {len(d4_groups)} D4 groups. Involution counts: {Counter(d4_inv_counts)}")
    log(f"  All D4 groups have exactly 5 involutions: {all_five}")
    log("\n  THEOREM (census check, not new computation):")
    log("    SU(2) has a UNIQUE involution (namely -1, the kernel of SU(2)->SO(3)).")
    log("    D4 has FIVE involutions (as verified above).")
    log("    A subgroup embedding into SU(2) must have at most one involution.")
    log("    ==> unique-involution obstruction: D4 admits no SU(2) embedding.")
    log("    ==> D4-EXCLUDED-UNDER-SPIN-LIFT.")
    log(f"\n  GATE-3 VERDICT: {'PASS' if (all_five and len(d4_groups) == 21) else 'FAIL'}")

    # ---------------- GATE 4 ----------------
    def conic_conjugacy_involution(line_pts_local, label=""):
        """Return (perm_dict or None, status_string). perm_dict maps point->conjugate point."""
        conic_on_line = [x for x in line_pts_local if on_conic(x)]
        n_conic = len(conic_on_line)
        if n_conic == 1:
            cls = "TANGENT"
        elif n_conic == 2:
            cls = "SECANT"
        elif n_conic == 0:
            cls = "EXTERNAL"
        else:
            cls = f"UNEXPECTED({n_conic})"

        # tangent case: at the tangency point, x^T A y = 0 holds for ALL y on the line (degenerate)
        if cls == "TANGENT":
            tp = conic_on_line[0]
            degenerate_count = sum(1 for y in line_pts_local if y != tp and quad_form(tp, y) == 0)
            if degenerate_count == len(line_pts_local) - 1:
                return None, f"CANNOT-RUN: line is TANGENT at {tp}; conjugacy relation degenerate there (x^T A y=0 for all y on line)"

        perm = {}
        anomalies = []
        for x in line_pts_local:
            cands = [y for y in line_pts_local if y != x and quad_form(x, y) == 0]
            if len(cands) == 1:
                perm[x] = cands[0]
            elif len(cands) == 0 and on_conic(x):
                perm[x] = x  # self-conjugate tangency point, fixed
            else:
                anomalies.append((x, cands))
        if anomalies:
            return None, f"CANNOT-RUN: ill-defined conjugate for points {anomalies} on {cls} line"
        # verify involution: perm(perm(x)) == x
        invol_ok = all(perm[perm[x]] == x for x in line_pts_local)
        if not invol_ok:
            return None, f"CANNOT-RUN: constructed map on {cls} line is not an involution"
        return perm, f"OK ({cls} line, {n_conic} conic point(s) on it)"

    log("\n" + "="*70)
    log("[GATE-4] Deck = conic-conjugacy involution (main verdict)")
    log("="*70)

    ell_perm, ell_status = conic_conjugacy_involution(line_pts, label="chosen")
    log(f"\n  Conic-conjugacy involution on chosen line ell={chosen_line} (class {line_class[chosen_line]}): {ell_status}")
    if ell_perm is not None:
        log(f"  Involution pairs: {[(x, y) for x, y in ell_perm.items()]}")

    def compare_g4_to_conic(grp_z8_list, grp_d4_list, ell_perm_local, tag):
        results_z8 = []
        if ell_perm_local is None:
            for idx in range(len(grp_z8_list)):
                results_z8.append((idx, "CANNOT-RUN"))
            k_z8 = None
        else:
            k_z8 = 0
            for idx, grp in enumerate(grp_z8_list):
                gens = [g for g in grp if order_map.get(g, mat_order_in_pgl(g)) == 8]
                cur = identity
                for _ in range(4):
                    cur = normalize_mat(mat_mult(cur, gens[0]))
                g4 = cur
                match = all(action_on_line(g4, x) == ell_perm_local[x] for x in line_pts)
                results_z8.append((idx, match))
                if match:
                    k_z8 += 1

        results_d4 = []
        if ell_perm_local is None:
            k_d4 = None
        else:
            k_d4 = 0
            for idx, grp in enumerate(grp_d4_list):
                invs = [g for g in grp if order_map.get(g, mat_order_in_pgl(g)) == 2]
                any_match = False
                for inv in invs:
                    if all(action_on_line(inv, x) == ell_perm_local[x] for x in line_pts):
                        any_match = True
                        break
                results_d4.append((idx, any_match))
                if any_match:
                    k_d4 += 1

        log(f"\n  [{tag}] Z8 groups matching conic-conjugacy (g^4 == involution): k = {k_z8} / {len(grp_z8_list)}")
        log(f"  [{tag}] D4 groups matching conic-conjugacy (any involution): k = {k_d4} / {len(grp_d4_list)}")
        return k_z8, k_d4

    k_z8_main, k_d4_main = compare_g4_to_conic(z8_groups, d4_groups, ell_perm, "chosen line")

    if ell_perm is not None:
        if k_z8_main is not None and k_z8_main >= 1:
            log(f"\n  GATE-4 VERDICT: DECK-GEOMETRIC (k={k_z8_main} >= 1: deck identity g^4 matches conic-conjugacy for at least one Z8)")
        else:
            log(f"\n  GATE-4 VERDICT: DECK-NOT-CONIC-CONJUGACY (k=0, negative result, reported as-is)")
    else:
        log(f"\n  GATE-4 VERDICT: CANNOT-RUN ({ell_status})")

    # ---------------- GATE 4b ----------------
    log("\n" + "="*70)
    log("[GATE-4b] Line-class robustness")
    log("="*70)

    classes_present = {}
    for ln in pencil_P0:
        cls = line_class[ln]
        if cls not in classes_present:
            classes_present[cls] = ln
    log(f"\n  Available line classes among the 8 pencil lines through P0: {list(classes_present.keys())}")

    gate4b_results = {}
    for cls, ln in classes_present.items():
        lp = line_to_points[ln]
        # need a bijection for THIS line too, for action_on_line to work generically;
        # rebuild param + bijection per line
        q0, q1 = sorted(lp)[0], sorted(lp)[1]
        def param_point_local(s, t, q0=q0, q1=q1):
            v = tuple((s*q0[i] + t*q1[i]) % P for i in range(3))
            return normalize(v)
        bij_local = {}
        for p in pg1_points:
            s, t = p
            bij_local[p] = param_point_local(s, t)
        inv_bij_local = {v: k for k, v in bij_local.items()}
        bij_local_ok = (set(bij_local.values()) == set(lp))

        def action_on_line_local(M, X, inv_bij_local=inv_bij_local, bij_local=bij_local):
            p = inv_bij_local[X]
            p2 = action_on_pg1(M, p)
            return bij_local[p2]

        perm_local, status_local = conic_conjugacy_involution(lp, label=cls)
        log(f"\n  Class {cls}: line={ln}, bijection well-defined={bij_local_ok}, conic-involution status: {status_local}")

        if perm_local is None:
            gate4b_results[cls] = ("CANNOT-RUN", status_local)
            continue

        k_z8_local = 0
        for grp in z8_groups:
            gens = [g for g in grp if order_map.get(g, mat_order_in_pgl(g)) == 8]
            cur = identity
            for _ in range(4):
                cur = normalize_mat(mat_mult(cur, gens[0]))
            g4 = cur
            match = all(action_on_line_local(g4, x) == perm_local[x] for x in lp)
            if match:
                k_z8_local += 1
        k_d4_local = 0
        for grp in d4_groups:
            invs = [g for g in grp if order_map.get(g, mat_order_in_pgl(g)) == 2]
            any_match = False
            for inv in invs:
                if all(action_on_line_local(inv, x) == perm_local[x] for x in lp):
                    any_match = True
                    break
            if any_match:
                k_d4_local += 1
        gate4b_results[cls] = (k_z8_local, k_d4_local)
        log(f"  Class {cls}: k_Z8 = {k_z8_local} / {len(z8_groups)}, k_D4 = {k_d4_local} / {len(d4_groups)}")

    log(f"\n  GATE-4b per-class summary: {gate4b_results}")

    # ---------------- SUMMARY ----------------
    log("\n" + "="*70)
    log("SUMMARY")
    log("="*70)
    log(f"  GATE-1 (sanity 21 D4 + 21 Z8): {'MATCH' if gate1_expected else 'MISMATCH'} (D4={n_d4}, Z8={n_z8})")
    log(f"  GATE-2 (deck forced in Z8): {'PASS' if (gate2_all_pass and len(z8_groups)==21) else 'FAIL'}")
    log(f"  GATE-3 (D4 five involutions / SU(2) obstruction): {'PASS' if (all_five and len(d4_groups)==21) else 'FAIL'}")
    log(f"  GATE-4 (deck == conic-conjugacy, chosen line {line_class.get(chosen_line)}): "
        f"k_Z8={k_z8_main}, k_D4={k_d4_main}")
    log(f"  GATE-4b (per line class): {gate4b_results}")

    text = "\n".join(out)
    print(text)

    results_path = _here("s14_z8_deck_identity_gates_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    return 0

if __name__ == "__main__":
    sys.exit(main())
