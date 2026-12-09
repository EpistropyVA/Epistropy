# -*- coding: utf-8 -*-
"""
GATE A/B/C falsification computation for W3 -> PG(2,7) pencil-closure candidate.
Exact arithmetic over F_7 (Python ints mod 7). No floating point.

Writes results to s12_pg27_pencil_closure_gates_results.txt (in same directory).
"""

import itertools
import sys
from collections import defaultdict

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


P = 7

# ---------- basic F_7 vector/point utilities ----------

def normalize(v):
    """Normalize a nonzero vector in F_7^3 up to scalar: first nonzero coord -> 1."""
    v = tuple(x % P for x in v)
    for c in v:
        if c != 0:
            inv = pow(c, P - 2, P)
            return tuple((x * inv) % P for x in v)
    raise ValueError("zero vector")

def all_points():
    """All 57 points of PG(2,7) as normalized triples."""
    seen = set()
    for a in range(P):
        for b in range(P):
            for c in range(P):
                if a == 0 and b == 0 and c == 0:
                    continue
                nv = normalize((a, b, c))
                seen.add(nv)
    return sorted(seen)

def dot(u, v):
    return sum(u[i] * v[i] for i in range(3)) % P

def line_points(line, pts):
    """All points on a line (line is a normalized triple, same space as points by duality)."""
    return [pt for pt in pts if dot(line, pt) == 0]

def points_on_common_line(pt_a, pt_b):
    """Find the unique line through two distinct points: solve dot(l, a)=0, dot(l,b)=0."""
    # cross product of a and b gives the line coordinates (up to scalar), works over F_7 too
    a, b = pt_a, pt_b
    cx = (a[1]*b[2] - a[2]*b[1]) % P
    cy = (a[2]*b[0] - a[0]*b[2]) % P
    cz = (a[0]*b[1] - a[1]*b[0]) % P
    return normalize((cx, cy, cz))

def main():
    out = []
    def log(s=""):
        out.append(s)

    log("="*70)
    log("GATE A/B/C : PG(2,7) pencil-closure falsification")
    log("="*70)

    pts = all_points()
    lines = all_points()  # same underlying set by duality (points = lines = normalized triples)

    log(f"\n[GATE-A] Basic incidence structure of PG(2,7)")
    log(f"  Number of points: {len(pts)}  (expected 57)")
    log(f"  Number of lines : {len(lines)}  (expected 57)")

    # every line has exactly 8 points
    line_pt_counts = []
    line_to_points = {}
    for ln in lines:
        lp = line_points(ln, pts)
        line_to_points[ln] = lp
        line_pt_counts.append(len(lp))
    ok_line8 = all(c == 8 for c in line_pt_counts)
    log(f"  Every line has exactly 8 points: {ok_line8} (set of counts = {set(line_pt_counts)})")

    # every point on exactly 8 lines
    point_line_counts = defaultdict(int)
    point_to_lines = defaultdict(list)
    for ln in lines:
        for pt in line_to_points[ln]:
            point_line_counts[pt] += 1
            point_to_lines[pt].append(ln)
    ok_pt8 = all(point_line_counts[pt] == 8 for pt in pts)
    log(f"  Every point on exactly 8 lines: {ok_pt8} (set of counts = {set(point_line_counts.values())})")

    # any two distinct lines meet in exactly 1 point
    two_lines_ok = True
    sample_checks = 0
    for l1, l2 in itertools.combinations(lines, 2):
        common = set(line_to_points[l1]) & set(line_to_points[l2])
        if len(common) != 1:
            two_lines_ok = False
            break
        sample_checks += 1
    log(f"  Any two distinct lines meet in exactly 1 point: {two_lines_ok}  (checked {sample_checks} pairs)")

    # any two distinct points lie on exactly 1 line
    two_points_ok = True
    sample_checks2 = 0
    for p1, p2 in itertools.combinations(pts, 2):
        common = set(point_to_lines[p1]) & set(point_to_lines[p2])
        if len(common) != 1:
            two_points_ok = False
            break
        sample_checks2 += 1
    log(f"  Any two distinct points lie on exactly 1 line: {two_points_ok}  (checked {sample_checks2} pairs)")

    # Fix P0 = [0:0:1]
    P0 = normalize((0, 0, 1))
    log(f"\n  Distinguished point P0 = {P0}")
    pencil_P0 = point_to_lines[P0]
    log(f"  Pencil through P0: {len(pencil_P0)} lines (expected 8)")

    # partition of other 56 points into 8 groups of 7
    groups = []
    covered = set()
    for ln in pencil_P0:
        grp = [pt for pt in line_to_points[ln] if pt != P0]
        groups.append(grp)
        covered.update(grp)
    sizes = [len(g) for g in groups]
    log(f"  Group sizes (should all be 7): {sizes}")
    log(f"  Total points covered (excl P0, should be 56, no P0): {len(covered)}  P0 in covered: {P0 in covered}")
    # check partition (disjoint, union = all pts minus P0)
    disjoint_ok = True
    seen_union = set()
    total = 0
    for g in groups:
        total += len(g)
        seen_union.update(g)
    disjoint_ok = (total == len(seen_union))
    other_pts = set(pts) - {P0}
    partition_ok = disjoint_ok and (seen_union == other_pts)
    log(f"  Partition property (disjoint & union = all 56 non-P0 points): {partition_ok}")

    gate_a_pass = ok_line8 and ok_pt8 and two_lines_ok and two_points_ok and (len(pencil_P0) == 8) and partition_ok and all(s == 7 for s in sizes)
    log(f"\n  GATE-A VERDICT: {'PASS' if gate_a_pass else 'FAIL'}")

    # ---------------- GATE B ----------------
    log("\n" + "="*70)
    log("[GATE-B] Conic vs pencil distribution")
    log("="*70)

    # conic C: x^2 + y^2 = z^2  i.e.  x^2+y^2-z^2 = 0
    def on_conic(pt):
        x, y, z = pt
        return (x*x + y*y - z*z) % P == 0

    conic_pts = [pt for pt in pts if on_conic(pt)]
    log(f"\n  Conic C: x^2+y^2=z^2 has {len(conic_pts)} points (expected 8)")
    log(f"  Conic points: {conic_pts}")

    # classify all points as ON (8), INTERNAL (0 tangents), EXTERNAL (2 tangents)
    # For each point Q not on C, a tangent line through Q is a line meeting C in exactly 1 point.
    # Since C has 8 points, secants through Q meet in 2 points, tangents in 1 (won't have 0-count lines
    # through Q that miss C entirely too -- need num tangent lines through Q).
    def tangents_through(Q):
        count = 0
        for ln in point_to_lines[Q]:
            inter = set(line_to_points[ln]) & set(conic_pts)
            if len(inter) == 1:
                count += 1
        return count

    on_list, internal_list, external_list = [], [], []
    for pt in pts:
        if on_conic(pt):
            on_list.append(pt)
            continue
        t = tangents_through(pt)
        if t == 0:
            internal_list.append(pt)
        elif t == 2:
            external_list.append(pt)
        else:
            # unexpected count; record anyway
            log(f"  ! unexpected tangent count {t} at point {pt}")
            external_list.append(pt) if t > 0 else internal_list.append(pt)

    log(f"\n  ON conic: {len(on_list)} (expected 8)")
    log(f"  INTERNAL (0 tangents): {len(internal_list)} (expected 21)")
    log(f"  EXTERNAL (2 tangents): {len(external_list)} (expected 28)")

    gate_b_counts_ok = (len(on_list) == 8 and len(internal_list) == 21 and len(external_list) == 28)
    log(f"  Counts 8/21/28 verified: {gate_b_counts_ok}")

    # representative shape for one point of each class
    def pencil_shape(P0_):
        """Return sorted tuple of counts of conic points on each of the 8 pencil lines through P0_."""
        shape = []
        for ln in point_to_lines[P0_]:
            cnt = len(set(line_to_points[ln]) & set(conic_pts))
            shape.append(cnt)
        return tuple(sorted(shape, reverse=True))

    log("\n  Representative shapes (one point per class):")
    rep_on = on_list[0]
    rep_internal = internal_list[0]
    rep_external = external_list[0]
    log(f"    ON-class rep {rep_on}: shape = {pencil_shape(rep_on)}")
    log(f"    INTERNAL-class rep {rep_internal}: shape = {pencil_shape(rep_internal)}")
    log(f"    EXTERNAL-class rep {rep_external}: shape = {pencil_shape(rep_external)}")

    # exhaustive over ALL 57 points
    log("\n  Exhaustive shape census over all 57 points:")
    shape_counter = defaultdict(int)
    shape_by_class = defaultdict(lambda: defaultdict(int))
    target_shape = tuple([1]*8)
    achievers = []
    for pt in pts:
        shp = pencil_shape(pt)
        shape_counter[shp] += 1
        if pt in on_list:
            cls = "ON"
        elif pt in internal_list:
            cls = "INTERNAL"
        else:
            cls = "EXTERNAL"
        shape_by_class[cls][shp] += 1
        if shp == target_shape:
            achievers.append(pt)

    log(f"\n  Complete shape inventory (shape -> count of P0 achieving it):")
    for shp, cnt in sorted(shape_counter.items(), key=lambda kv: (-kv[1], kv[0])):
        log(f"    {shp} : {cnt} points")

    log(f"\n  Breakdown by class:")
    for cls in ("ON", "INTERNAL", "EXTERNAL"):
        log(f"    {cls}:")
        for shp, cnt in sorted(shape_by_class[cls].items(), key=lambda kv: (-kv[1], kv[0])):
            log(f"      {shp} : {cnt} points")

    log(f"\n  Preregistered target shape [1,1,1,1,1,1,1,1]: achieved by {len(achievers)} points")
    if achievers:
        log(f"    Achieving points: {achievers}")
    gate_b_target_achieved = len(achievers) > 0

    log(f"\n  GATE-B VERDICT: counts-check={'PASS' if gate_b_counts_ok else 'FAIL'}; "
        f"target-shape-[1]*8 {'ACHIEVED (unexpected!)' if gate_b_target_achieved else 'NEVER ACHIEVED (as theory predicts)'}")

    # ---------------- GATE C ----------------
    log("\n" + "="*70)
    log("[GATE-C] Octant group Z2^3 obstruction test in PGL(2,7)")
    log("="*70)

    # PG(1,7): 8 points = [x:1] for x in F_7, plus [1:0]
    def normalize2(v):
        v = tuple(x % P for x in v)
        for c in v:
            if c != 0:
                inv = pow(c, P - 2, P)
                return tuple((x * inv) % P for x in v)
        raise ValueError("zero vector")

    pg1_points = []
    for x in range(P):
        pg1_points.append((x, 1))
    pg1_points.append((1, 0))
    pg1_points = [normalize2(v) for v in pg1_points]
    assert len(set(pg1_points)) == 8
    log(f"\n  PG(1,7) points (8): {pg1_points}")

    # PGL(2,7): all invertible 2x2 matrices over F_7 mod scalar equivalence
    def mat_det(M):
        return (M[0][0]*M[1][1] - M[0][1]*M[1][0]) % P

    def normalize_mat(M):
        """Normalize matrix up to scalar: first nonzero entry (row-major) -> 1."""
        flat = [M[0][0], M[0][1], M[1][0], M[1][1]]
        for c in flat:
            if c != 0:
                inv = pow(c, P - 2, P)
                nm = tuple(tuple((M[i][j]*inv) % P for j in range(2)) for i in range(2))
                return nm
        raise ValueError("zero matrix")

    pgl_elements = set()
    for a in range(P):
        for b in range(P):
            for c in range(P):
                for d in range(P):
                    M = ((a, b), (c, d))
                    if mat_det(M) % P != 0:
                        pgl_elements.add(normalize_mat(M))
    pgl_elements = sorted(pgl_elements)
    log(f"\n  |PGL(2,7)| = {len(pgl_elements)} (expected 336)")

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

    identity = normalize_mat(((1,0),(0,1)))

    def is_identity_action(M):
        """Check if M acts as identity on all 8 points of PG(1,7) (i.e. M is scalar, already handled by normalize)."""
        return all(action_on_pg1(M, pt) == pt for pt in pg1_points)

    # find elements of order <=2 (as projective transformations, i.e. M*M = scalar*I effectively,
    # but since we've normalized M already (mod scalar), "order 2 in PGL" means M composed with M,
    # normalized, equals identity matrix (mod scalar == already normalized identity)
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
                return -1  # safety

    # collect elements of order exactly <=2 (identity has order 1, involutions order 2)
    order_map = {}
    for M in pgl_elements:
        o = mat_order_in_pgl(M)
        order_map[M] = o

    involutions = [M for M in pgl_elements if order_map[M] == 2]
    log(f"\n  Number of involutions (order 2) in PGL(2,7): {len(involutions)}")
    log(f"  Identity element: {identity}")

    # verify action is faithful (only identity acts trivially)
    trivial_actors = [M for M in pgl_elements if is_identity_action(M) and M != identity]
    log(f"  Non-identity elements acting trivially on PG(1,7) (should be none, faithful action): {len(trivial_actors)}")

    order_dist = defaultdict(int)
    for M in pgl_elements:
        order_dist[order_map[M]] += 1
    log(f"\n  Order distribution in PGL(2,7): {dict(sorted(order_dist.items()))}")

    # Enumerate all elementary abelian 2-subgroups: build up from commuting involutions.
    # Start with {identity, t} for each involution t, then try to extend by commuting involutions
    # whose product with existing group elements is also an involution or identity, forming a group closed under mult.
    def group_generated(elements_set, cap=None):
        """Closure under multiplication. If cap is set and closure exceeds cap,
        return None early (subgroup larger than target — caller only wants small groups)."""
        elems = set(elements_set)
        elems.add(identity)
        frontier = list(elems)
        while frontier:
            new_frontier = []
            for a in list(elems):
                for b in frontier:
                    for p in (normalize_mat(mat_mult(a, b)), normalize_mat(mat_mult(b, a))):
                        if p not in elems:
                            elems.add(p)
                            new_frontier.append(p)
                            if cap is not None and len(elems) > cap:
                                return None
            frontier = new_frontier
        return elems

    # find all subgroups generated by pairs of commuting involutions -> candidate Klein four groups
    def commute(a, b):
        return normalize_mat(mat_mult(a,b)) == normalize_mat(mat_mult(b,a))

    klein_four_groups = set()
    for t1, t2 in itertools.combinations(involutions, 2):
        if not commute(t1, t2):
            continue
        grp = group_generated({t1, t2}, cap=4)
        if grp is None:
            continue
        if len(grp) == 4 and all(order_map.get(g, mat_order_in_pgl(g)) in (1,2) for g in grp):
            klein_four_groups.add(frozenset(grp))

    log(f"\n  Number of distinct Klein-four (Z2 x Z2) subgroups found: {len(klein_four_groups)}")

    # Try to extend any Klein four group to order 8 elementary abelian (Z2^3) by adjoining a third
    # commuting involution not already in the group.
    elab_rank3_found = []
    for kfg in klein_four_groups:
        kfg_list = list(kfg)
        # candidate involutions that commute with ALL nonidentity elements of kfg
        non_id = [g for g in kfg_list if g != identity]
        candidates = [t for t in involutions if t not in kfg and all(commute(t, g) for g in non_id)]
        for cand in candidates:
            grp = group_generated(set(kfg_list) | {cand}, cap=8)
            if grp is None:
                continue
            if len(grp) == 8 and all((order_map.get(g, mat_order_in_pgl(g))) in (1,2) for g in grp):
                elab_rank3_found.append(frozenset(grp))

    elab_rank3_found = set(elab_rank3_found)
    log(f"  Number of elementary abelian rank-3 (Z2^3, order 8) subgroups found: {len(elab_rank3_found)}")

    max_elab_rank = 2 if klein_four_groups and not elab_rank3_found else (3 if elab_rank3_found else (1 if involutions else 0))
    log(f"  Maximal elementary abelian 2-subgroup rank found: {max_elab_rank}")

    # regularity check: does group G (as a set of matrices) act regularly (simply transitively) on 8 points?
    def acts_regularly(grp_elements, points):
        if len(grp_elements) != len(points):
            return False
        # transitive + free (only identity has a fixed point... actually simply transitive means
        # for each pair (p,q) there's exactly one g in G with g.p = q)
        base_pt = points[0]
        images = [action_on_pg1(g, base_pt) for g in grp_elements]
        if len(set(images)) != len(points):
            return False  # not even transitive on base point orbit / not free
        return set(images) == set(points)

    # check regularity for any Z2^3 candidates found
    z23_regular = []
    for grp in elab_rank3_found:
        if acts_regularly(list(grp), pg1_points):
            z23_regular.append(grp)

    log(f"\n  Z2^3 subgroups (order 8) acting REGULARLY on the 8 pencil points: {len(z23_regular)}")
    gate_c_z23_realizable = len(z23_regular) > 0

    # Sylow-2 subgroup: order 16 (336 = 16*21). Find one Sylow-2 subgroup via a 2-Sylow generation:
    # take an element of order 8 or 16 if any exist, or build via involutions/order-4 elements.
    elems_order4 = [M for M in pgl_elements if order_map[M] == 4]
    elems_order8 = [M for M in pgl_elements if order_map[M] == 8]
    elems_order16 = [M for M in pgl_elements if order_map[M] == 16]
    log(f"\n  Elements of order 4: {len(elems_order4)}, order 8: {len(elems_order8)}, order 16: {len(elems_order16)}")

    # try to build Sylow-2 by generating group from a high 2-power order element + involutions/commuting els
    # generic approach: gather all elements whose order is a power of 2 (1,2,4,8,16), then find a subgroup of order 16
    two_power_elems = [M for M in pgl_elements if order_map[M] in (1,2,4,8,16)]
    log(f"  Total elements with 2-power order (candidates for Sylow-2 membership): {len(two_power_elems)}")

    # Find an actual Sylow 2-subgroup: pick an element of maximal 2-power order, generate cyclic group,
    # then try extending by conjugation-stable involutions to reach order 16.
    sylow2 = None
    if elems_order16:
        # order 16 means the whole cyclic subgroup already IS Sylow-2 (since |Sylow2|=16)
        g = elems_order16[0]
        sylow2 = group_generated({g})
    elif elems_order8:
        g = elems_order8[0]
        base_cyclic = group_generated({g})
        # try to extend by an involution normalizing this cyclic group to reach order 16
        for t in involutions:
            if t in base_cyclic:
                continue
            grp = group_generated(base_cyclic | {t}, cap=16)
            if grp is not None and len(grp) == 16:
                sylow2 = grp
                break
    if sylow2 is None:
        # fallback: brute force search combining order-4 elements
        for g4 in elems_order4:
            base_cyclic = group_generated({g4})
            for t in involutions:
                if t in base_cyclic:
                    continue
                grp = group_generated(base_cyclic | {t}, cap=16)
                if grp is not None and len(grp) == 16:
                    sylow2 = grp
                    break
            if sylow2 is not None:
                break

    if sylow2 is not None:
        log(f"\n  Sylow-2 subgroup found, order = {len(sylow2)} (expected 16)")
        sylow_orders = sorted(order_map.get(g, mat_order_in_pgl(g)) for g in sylow2)
        log(f"  Element order multiset in this Sylow-2: {sylow_orders}")
        # identify isomorphism type roughly by order distribution
        from collections import Counter
        oc = Counter(sylow_orders)
        log(f"  Order distribution: {dict(sorted(oc.items()))}")
        # Semidihedral SD16 order dist: 1x1, 2x? etc. Dihedral D8(order16) has 1 id, 9 involutions,...
        # We just report distribution and let reader classify; also check if abelian
        is_abelian = all(mat_mult(a,b) == mat_mult(b,a) for a in sylow2 for b in sylow2 if a!=b) if len(sylow2)<=16 else None
        log(f"  Sylow-2 abelian: {is_abelian}")
    else:
        log("\n  Could not construct explicit Sylow-2 subgroup via this method (see element order census above).")

    # DIAGNOSTIC: enumerate ALL regular subgroups of order 8 in PGL(2,7) acting on PG(1,7), classify iso type
    log("\n" + "-"*70)
    log("[DIAGNOSTIC] All order-8 subgroups of PGL(2,7) acting regularly on PG(1,7)")
    log("-"*70)

    # Strategy: enumerate all subgroups of order 8 by generating from subsets of elements with order
    # dividing 8 (1,2,4,8). Brute force over pairs/triples of generators, dedupe by frozenset.
    candidates_order_le8 = [M for M in pgl_elements if order_map[M] in (1,2,4,8)]
    found_order8_groups = set()

    # generate from single elements of order 8 (cyclic Z8)
    for g in elems_order8:
        grp = group_generated({g}, cap=8)
        if grp is not None and len(grp) == 8:
            found_order8_groups.add(frozenset(grp))

    # generate from pairs of order-4 and order-2 elements etc. Try all pairs among candidates_order_le8
    for a, b in itertools.combinations(candidates_order_le8, 2):
        grp = group_generated({a, b}, cap=8)
        if grp is not None and len(grp) == 8:
            found_order8_groups.add(frozenset(grp))

    # also include previously found klein-four-extended Z2^3 groups (already in the pair-search generally,
    # but ensure included)
    for grp in elab_rank3_found:
        found_order8_groups.add(grp)

    log(f"\n  Total distinct order-8 subgroups found (by any generation method): {len(found_order8_groups)}")

    def classify_order8(grp):
        orders = sorted(order_map.get(g, mat_order_in_pgl(g)) for g in grp)
        from collections import Counter
        oc = Counter(orders)
        is_ab = all(mat_mult(a,b) == mat_mult(b,a) for a in grp for b in grp)
        n_ord2 = oc.get(2,0)
        n_ord4 = oc.get(4,0)
        n_ord8 = oc.get(8,0)
        if n_ord8 == 2 and n_ord4==1 and n_ord2==1:
            # wait Z8 has phi(8)=4 elements of order8, 1 of order4, 1 of order2, 1 identity -> check properly
            pass
        if n_ord8 >= 1:
            return "Z8"
        if is_ab and n_ord2 == 7:
            return "Z2^3"
        if is_ab and n_ord4 == 2 and n_ord2 == 5:
            return "Z4xZ2"
        if is_ab and n_ord4 == 2 and n_ord2 >=1:
            return "Z4xZ2"
        if not is_ab and n_ord2 == 5 and n_ord4 == 2:
            return "D4(order8,dihedral)"
        if not is_ab and n_ord2 == 1 and n_ord4 == 6:
            return "Q8"
        return f"UNCLASSIFIED(orders={dict(oc)},abelian={is_ab})"

    regular_by_type = defaultdict(int)
    all_type_examples = {}
    for grp in found_order8_groups:
        grp_list = list(grp)
        reg = acts_regularly(grp_list, pg1_points)
        typ = classify_order8(grp)
        if reg:
            regular_by_type[typ] += 1
            if typ not in all_type_examples:
                all_type_examples[typ] = grp_list

    log(f"\n  Regular order-8 subgroups by isomorphism type:")
    if regular_by_type:
        for typ, cnt in sorted(regular_by_type.items()):
            log(f"    {typ}: {cnt} subgroup(s) act regularly")
    else:
        log("    (none found to act regularly)")

    log(f"\n  Non-regular order-8 subgroup type census (all found, regular or not):")
    type_census = defaultdict(int)
    for grp in found_order8_groups:
        typ = classify_order8(grp)
        type_census[typ] += 1
    for typ, cnt in sorted(type_census.items()):
        log(f"    {typ}: {cnt} total subgroup(s) of this type found")

    gate_c_verdict = "Z2^3-REALIZABLE" if gate_c_z23_realizable else "Z2^3-OBSTRUCTED"
    log(f"\n  GATE-C VERDICT: {gate_c_verdict}")
    log(f"  (max elementary-abelian 2-subgroup rank found: {max_elab_rank}; "
        f"Sylow-2 order: {len(sylow2) if sylow2 else 'NOT CONSTRUCTED'})")

    # ---------------- SUMMARY ----------------
    log("\n" + "="*70)
    log("SUMMARY")
    log("="*70)
    log(f"  GATE-A (sentinels): {'PASS' if gate_a_pass else 'FAIL'}")
    log(f"  GATE-B (conic target shape [1]*8 achieved): {'YES (unexpected)' if gate_b_target_achieved else 'NO (as predicted)'}")
    log(f"  GATE-C (Z2^3 regular on pencil): {gate_c_verdict}")

    text = "\n".join(out)
    print(text)

    results_path = _here("s12_pg27_pencil_closure_gates_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    return 0

if __name__ == "__main__":
    sys.exit(main())
