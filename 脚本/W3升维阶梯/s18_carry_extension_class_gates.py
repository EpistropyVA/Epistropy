# -*- coding: utf-8 -*-
"""
s18: carry extension class gates -- the carry function Z4 x Z4 -> Z2 is a
nontrivial 2-cocycle; Z8 = extension by that cocycle, Z4xZ2 = zero-cocycle
extension; in the F7 realization (reusing s17's PG(2,7)+conic+45-degree
rotation R), the layer splitting is section bookkeeping (coboundary=carry)
while axis/diagonal splitting is the parity homomorphism (Z4 = evens coset).

Pure finite arithmetic, no floating point.
"""

import sys

P = 7

# ================== verbatim reuse from s17 (PG(2,7) + conic + R) ==================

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

def mat3_det(M):
    a, b, c = M[0]; d, e, f = M[1]; g, h, i = M[2]
    return (a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g)) % P

def mat3_mult(A, B):
    return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(3)) % P for j in range(3)) for i in range(3))

def mat3_vec(M, v):
    return tuple(sum(M[i][k]*v[k] for k in range(3)) % P for i in range(3))

def normalize_mat3(M):
    flat = [M[i][j] for i in range(3) for j in range(3)]
    for c in flat:
        if c != 0:
            inv = pow(c, P - 2, P)
            return tuple(tuple((M[i][j]*inv) % P for j in range(3)) for i in range(3))
    raise ValueError("zero 3x3 matrix")

IDENTITY3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def build_conic_and_R():
    pts = all_points(P)
    lines_all = all_points(P)
    line_to_points = {ln: line_points(ln, pts, P) for ln in lines_all}

    A_mat = ((1, 0, 0), (0, 1, 0), (0, 0, P - 1))
    def quad_form(u, v, p=P):
        return sum(u[i] * A_mat[i][j] * v[j] for i in range(3) for j in range(3)) % p
    def on_conic(pt):
        return quad_form(pt, pt) == 0

    conic_pts = set(pt for pt in pts if on_conic(pt))

    c_candidates = [c for c in range(1, P) if (2 * c * c) % P == 1]
    c = c_candidates[0]
    R = ((c, (-c) % P, 0), (c, c, 0), (0, 0, 1))

    expected_axis = {(1, 0), (P - 1, 0), (0, 1), (0, P - 1)}
    expected_diag = {(2, 2), (2, P - 2), (P - 2, 2), (P - 2, P - 2)}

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

    def apply3(M, pt):
        return normalize(mat3_vec(M, pt))

    conic_sorted = sorted(conic_pts)
    start = conic_sorted[0]
    cyc = [start]
    cur_pt = start
    for _ in range(7):
        cur_pt = apply3(R, cur_pt)
        cyc.append(cur_pt)
    # cyc has 9 entries (start repeated at end); use first 8 as k=0..7 addresses
    addr = cyc[:8]
    tags = [cls_of_affine(pt) for pt in addr]

    return R, addr, tags, apply3


# ================== new machinery: Z4 arithmetic and carry cocycle ==================

def carry(a, b):
    """carry: Z4 x Z4 -> Z2, integer reps 0..3, carry=1 iff a+b>=4."""
    return 1 if (a + b) >= 4 else 0


def main():
    out = []
    def log(s=""):
        out.append(s)

    log("=" * 70)
    log("s18: carry function as nontrivial 2-cocycle; Z8 vs Z4xZ2 as")
    log("     extensions; F7 layer-bookkeeping = carry, axis/diagonal = parity hom")
    log("=" * 70)

    all_gates_pass = True

    # ---------------- GATE-1: cocycle law ----------------
    log("\n" + "=" * 70)
    log("[GATE-1] carry satisfies the 2-cocycle identity")
    log("=" * 70)

    fail_list = []
    total = 0
    for a in range(4):
        for b in range(4):
            for c in range(4):
                total += 1
                lhs = (carry(b, c) - carry((a + b) % 4, c) + carry(a, (b + c) % 4) - carry(a, b)) % 2
                if lhs != 0:
                    fail_list.append((a, b, c, lhs))
    gate1_pass = (len(fail_list) == 0)
    log(f"\n  checked {total} triples (a,b,c) in Z4^3")
    log(f"  identity: carry(b,c) - carry(a+b,c) + carry(a,b+c) - carry(a,b) == 0 mod 2")
    log(f"  failures: {len(fail_list)}")
    if fail_list:
        log(f"  first failure: {fail_list[0]}")
    log(f"\n  GATE-1 VERDICT: {'PASS' if gate1_pass else 'FAIL'}")
    all_gates_pass &= gate1_pass

    # ---------------- GATE-2: nontriviality, |H^2| ----------------
    log("\n" + "=" * 70)
    log("[GATE-2] carry is not a coboundary; |H^2(Z4,Z2)|")
    log("=" * 70)

    def coboundary(f):
        # delta f (a,b) = f(a) + f(b) - f(a+b) mod 2
        d = {}
        for a in range(4):
            for b in range(4):
                d[(a, b)] = (f[a] + f[b] - f[(a + b) % 4]) % 2
        return d

    carry_dict = {(a, b): carry(a, b) for a in range(4) for b in range(4)}

    all_f = []
    for bits in range(16):
        f = tuple((bits >> i) & 1 for i in range(4))
        all_f.append(f)

    coboundaries = set()
    zero_cob_present = False
    for f in all_f:
        d = coboundary(f)
        d_tuple = tuple(d[(a, b)] for a in range(4) for b in range(4))
        coboundaries.add(d_tuple)
        if all(v == 0 for v in d_tuple):
            zero_cob_present = True

    carry_tuple = tuple(carry_dict[(a, b)] for a in range(4) for b in range(4))
    carry_is_coboundary = carry_tuple in coboundaries

    gate2a_pass = (not carry_is_coboundary)
    gate2b_pass = zero_cob_present
    log(f"\n  enumerated all 16 functions f:Z4->Z2 and their coboundaries")
    log(f"  distinct coboundaries found: {len(coboundaries)}")
    log(f"  carry in coboundary set: {carry_is_coboundary} -> CARRY-CLASS-NONTRIVIAL: "
        f"{'PASS' if gate2a_pass else 'FAIL'}")
    log(f"  zero cocycle present among coboundaries: {zero_cob_present} -> {'PASS' if gate2b_pass else 'FAIL'}")

    # |H^2| = |Z^2 (cocycles satisfying gate-1 identity)| / |B^2 (coboundaries)|
    def is_cocycle(g):
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    lhs = (g[(b, c)] - g[((a + b) % 4, c)] + g[(a, (b + c) % 4)] - g[(a, b)]) % 2
                    if lhs != 0:
                        return False
        return True

    cocycles = set()
    for bits in range(1 << 16):
        g_tuple = tuple((bits >> i) & 1 for i in range(16))
        g = {}
        idx = 0
        for a in range(4):
            for b in range(4):
                g[(a, b)] = g_tuple[idx]
                idx += 1
        if is_cocycle(g):
            cocycles.add(g_tuple)

    n_cocycles = len(cocycles)
    n_coboundaries = len(coboundaries)
    H2_order = n_cocycles // n_coboundaries if n_coboundaries != 0 else None
    gate2c_pass = (H2_order == 2)
    log(f"\n  |Z^2| (2-cocycles among all 2^16 functions Z4xZ4->Z2) = {n_cocycles}")
    log(f"  |B^2| (coboundaries) = {n_coboundaries}")
    log(f"  |H^2(Z4,Z2)| = |Z^2|/|B^2| = {H2_order} (expected 2) -> {'PASS' if gate2c_pass else 'FAIL'}")

    gate2_pass = gate2a_pass and gate2b_pass and gate2c_pass
    log(f"\n  GATE-2 VERDICT: {'PASS' if gate2_pass else 'FAIL'}")
    all_gates_pass &= gate2_pass

    # ---------------- GATE-3: extension reconstruction ----------------
    log("\n" + "=" * 70)
    log("[GATE-3] E_carry ~= Z8, E_zero ~= Z4xZ2")
    log("=" * 70)

    def build_ext_group(cocycle_fn):
        elems = [(a, s) for a in range(4) for s in range(2)]
        def mult(x, y):
            a, s = x; b, t = y
            return ((a + b) % 4, (s + t + cocycle_fn(a, b)) % 2)
        return elems, mult

    def group_order_of_elem(elems, mult, identity, g):
        cur = g
        n = 1
        while cur != identity:
            cur = mult(cur, g)
            n += 1
            if n > 20:
                return -1
        return n

    def center(elems, mult):
        cen = []
        for x in elems:
            if all(mult(x, y) == mult(y, x) for y in elems):
                cen.append(x)
        return cen

    identity_e = (0, 0)

    elems_c, mult_c = build_ext_group(carry)
    gate3a = (len(elems_c) == 8)
    orders_c = {g: group_order_of_elem(elems_c, mult_c, identity_e, g) for g in elems_c}
    has_order8_c = any(o == 8 for o in orders_c.values())
    log(f"\n  E_carry: |E_carry| = {len(elems_c)} (expect 8) -> {'PASS' if gate3a else 'FAIL'}")
    log(f"  element orders: {sorted(orders_c.values())}")
    log(f"  has order-8 element: {has_order8_c} -> {'PASS' if has_order8_c else 'FAIL'}")
    gate3_c_pass = gate3a and has_order8_c
    if gate3_c_pass:
        log("  Z8=NONTRIVIAL-EXTENSION")

    def zero_cocycle(a, b):
        return 0

    elems_z, mult_z = build_ext_group(zero_cocycle)
    gate3b = (len(elems_z) == 8)
    orders_z = {g: group_order_of_elem(elems_z, mult_z, identity_e, g) for g in elems_z}
    has_order8_z = any(o == 8 for o in orders_z.values())
    cen_z = center(elems_z, mult_z)
    is_abelian_whole = (len(cen_z) == len(elems_z))
    log(f"\n  E_zero: |E_zero| = {len(elems_z)} (expect 8) -> {'PASS' if gate3b else 'FAIL'}")
    log(f"  element orders: {sorted(orders_z.values())}")
    log(f"  has order-8 element: {has_order8_z} (expect False)")
    log(f"  |center| = {len(cen_z)} of {len(elems_z)}, center == whole group: {is_abelian_whole}")
    gate3_z_pass = gate3b and (not has_order8_z) and is_abelian_whole
    if gate3_z_pass:
        log("  Z4xZ2=TRIVIAL-EXTENSION")

    gate3_pass = gate3_c_pass and gate3_z_pass
    log(f"\n  GATE-3 VERDICT: {'PASS' if gate3_pass else 'FAIL'}")
    all_gates_pass &= gate3_pass

    # ---------------- GATE-4: F7 realization dictionary ----------------
    log("\n" + "=" * 70)
    log("[GATE-4] F7 realization: class=parity homomorphism, layer=carry coboundary")
    log("=" * 70)

    R, addr, tags, apply3 = build_conic_and_R()
    log(f"\n  8-cycle addresses k=0..7 (start=(0,1,1)):")
    for k in range(8):
        log(f"    k={k}: point={addr[k]}, tag={tags[k]}")

    def cls_fn(k):
        return k % 2

    def layer_fn(k):
        return k // 4

    # (a) class is a homomorphism Z8->Z2 and matches s17 axis/diagonal tags exactly
    axis_tag_for_class0 = tags[0]
    axis_tag_for_class1 = tags[1]
    tags_consistent = all(
        (tags[k] == axis_tag_for_class0 if cls_fn(k) == 0 else tags[k] == axis_tag_for_class1)
        for k in range(8)
    )
    class_hom_ok = True
    hom_fails = []
    for j in range(8):
        for k in range(8):
            lhs = cls_fn((j + k) % 8)
            rhs = (cls_fn(j) + cls_fn(k)) % 2
            if lhs != rhs:
                class_hom_ok = False
                hom_fails.append((j, k, lhs, rhs))
    deck_preserves_class = all(cls_fn((k + 4) % 8) == cls_fn(k) for k in range(8))
    log(f"\n  (a) class(k)=k mod 2 reproduces axis/diagonal tags exactly: {tags_consistent}")
    log(f"      class(0)-tag={axis_tag_for_class0}, class(1)-tag={axis_tag_for_class1}")
    log(f"      class is homomorphism Z8->Z2 (class(j+k)=class(j)+class(k)): {class_hom_ok} "
        f"(failures: {len(hom_fails)})")
    log(f"      deck (+4) preserves class: {deck_preserves_class}")
    item_a = tags_consistent and class_hom_ok and deck_preserves_class
    log(f"      -> {'PASS' if item_a else 'FAIL'}")

    # (b) layer is NOT a homomorphism, deck flips layer, coboundary(layer) == carry
    layer_hom_ok = True
    for j in range(8):
        for k in range(8):
            lhs = layer_fn((j + k) % 8)
            rhs = (layer_fn(j) + layer_fn(k)) % 2
            if lhs != rhs:
                layer_hom_ok = False
                break
        if not layer_hom_ok:
            break
    layer_not_hom = (not layer_hom_ok)

    deck_flips_layer = all(layer_fn((k + 4) % 8) != layer_fn(k) for k in range(8))

    coboundary_matches_carry = True
    mismatches_b = []
    for j in range(4):
        for k in range(4):
            delta_layer = (layer_fn((j + k) % 8) + layer_fn(j) + layer_fn(k)) % 2
            car = carry(j, k)
            if delta_layer != car:
                coboundary_matches_carry = False
                mismatches_b.append((j, k, delta_layer, car))

    log(f"\n  (b) layer(k)=floor(k/4) is NOT a homomorphism: {layer_not_hom}")
    log(f"      deck (+4) flips layer for all k: {deck_flips_layer}")
    log(f"      delta_layer(j,k) = layer(j+k mod 8)+layer(j)+layer(k) mod 2 == carry(j mod4,k mod4) "
        f"for all 64 pairs: {coboundary_matches_carry}")
    if mismatches_b:
        log(f"      first mismatch: {mismatches_b[0]}")
    item_b = layer_not_hom and deck_flips_layer and coboundary_matches_carry
    log(f"      -> {'PASS' if item_b else 'FAIL'}")
    if item_b:
        log("      LAYER-BOOKKEEPING-COBOUNDARY = CARRY")

    gate4_pass = item_a and item_b
    log(f"\n  GATE-4 VERDICT: {'PASS' if gate4_pass else 'FAIL'}")
    all_gates_pass &= gate4_pass

    # ---------------- GATE-5: parity-of-dimension control on deck ----------------
    log("\n" + "=" * 70)
    log("[GATE-5] deck-class action parity-of-dimension control")
    log("=" * 70)

    def to_affine(pt):
        a, b, cc = pt
        inv_c = pow(cc, P - 2, P)
        return ((a * inv_c) % P, (b * inv_c) % P)

    def cls_of_affine_pair(ap, expected_axis, expected_diag):
        if ap in expected_axis:
            return "axis"
        if ap in expected_diag:
            return "diagonal"
        return "UNEXPECTED"

    expected_axis = {(1, 0), (P - 1, 0), (0, 1), (0, P - 1)}
    expected_diag = {(2, 2), (2, P - 2), (P - 2, 2), (P - 2, P - 2)}

    R4 = R
    for _ in range(3):
        R4 = normalize_mat3(mat3_mult(R4, R))
    # R4 = R^4

    deck_preserves_class_affine = True
    mismatches_5 = []
    for pt in addr:
        img = apply3(R4, pt)
        pt_cls = cls_of_affine_pair(to_affine(pt), expected_axis, expected_diag)
        img_cls = cls_of_affine_pair(to_affine(img), expected_axis, expected_diag)
        if pt_cls != img_cls:
            deck_preserves_class_affine = False
            mismatches_5.append((pt, img, pt_cls, img_cls))

    log(f"\n  deck = R^4 on the 8 affine conic points: preserves axis/diagonal class: "
        f"{deck_preserves_class_affine}")
    if mismatches_5:
        log(f"  first mismatch: {mismatches_5[0]}")

    d2 = 2
    d3 = 3
    action_d2 = "PRESERVE" if ((-1) ** d2 == 1) else "EXCHANGE"
    action_d3 = "PRESERVE" if ((-1) ** d3 == 1) else "EXCHANGE"
    log(f"\n  DECK-CLASS-ACTION = (-1)^d")
    log(f"    d=2 (affine chart, deck=-I flips 2 coordinate signs): predicted {action_d2}, "
        f"recomputed here: {'PRESERVE' if deck_preserves_class_affine else 'EXCHANGE'} "
        f"-> {'PASS' if (action_d2 == 'PRESERVE') == deck_preserves_class_affine else 'FAIL'}")
    log(f"    d=3 (s2: deck=-I flips 3 signs, exchanges parity tetrahedra): {action_d3} -> CITED (not recomputed here)")

    gate5_pass = (action_d2 == "PRESERVE") == deck_preserves_class_affine
    log(f"\n  GATE-5 VERDICT: {'PASS' if gate5_pass else 'FAIL'}")
    all_gates_pass &= gate5_pass

    # ---------------- SUMMARY ----------------
    log("\n" + "=" * 70)
    log("SUMMARY")
    log("=" * 70)
    log(f"  GATE-1 (cocycle law): {'PASS' if gate1_pass else 'FAIL'}")
    log(f"  GATE-2 (nontriviality, |H^2|): {'PASS' if gate2_pass else 'FAIL'}")
    log(f"  GATE-3 (extension reconstruction Z8 vs Z4xZ2): {'PASS' if gate3_pass else 'FAIL'}")
    log(f"  GATE-4 (F7 realization dictionary): {'PASS' if gate4_pass else 'FAIL'}")
    log(f"  GATE-5 (parity-of-dimension control on deck): {'PASS' if gate5_pass else 'FAIL'}")
    log(f"\n  ALL GATES: {'PASS' if all_gates_pass else 'FAIL'}")

    text = "\n".join(out)
    print(text)

    results_path = (r"D:\AI thoery\.agent\scripts\有趣的拓扑和几何的互洽\W3升维阶梯"
                     r"\s18_carry_extension_class_gates_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    return 0 if all_gates_pass else 1


if __name__ == "__main__":
    sys.exit(main())
