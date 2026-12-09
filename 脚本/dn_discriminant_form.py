"""Exact recomputation of the discriminant quadratic form q on A_n = D_n*/D_n
for D_n = {x in Z^n : sum x_i even}, n = 3..12.

All arithmetic uses sympy Rational. No floating point comparisons are used
for equality/inequality judgments (float is only ever used, if at all, for
display, never for a comparison feeding a conclusion).
"""

from sympy import Rational, exp, I, pi, simplify, sqrt, expand_complex

def is_in_Dn(vec):
    for c in vec:
        if c.q != 1:
            return False
    s = sum(vec)
    return s % 2 == 0

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def q_of(vec):
    val = dot(vec, vec)
    val = val - 2 * (val // 2)
    while val < 0:
        val += 2
    while val >= 2:
        val -= 2
    return val

def coset_label(vec, reps):
    labels = list(reps.keys())
    for lab in labels:
        r = reps[lab]
        diff = tuple(a - b for a, b in zip(vec, r))
        if is_in_Dn(diff):
            return lab
    return None

def build_reps(n):
    zero = tuple(Rational(0) for _ in range(n))
    v = tuple([Rational(1)] + [Rational(0)] * (n - 1))
    s = tuple(Rational(1, 2) for _ in range(n))
    c = tuple(list(s[:-1]) + [-s[-1]])
    return {"0": zero, "v": v, "s": s, "c": c}

def vec_add(a, b):
    return tuple(x + y for x, y in zip(a, b))

def report_for_n(n, log):
    log.append("")
    log.append("===== n = " + str(n) + " =====")
    reps = build_reps(n)
    labels = ["0", "v", "s", "c"]

    pairwise_count = 0
    for i in range(4):
        for j in range(i + 1, 4):
            diff = tuple(a - b for a, b in zip(reps[labels[i]], reps[labels[j]]))
            pairwise_count += 1
            assert not is_in_Dn(diff), "reps coincide mod D_n at n=" + str(n)
    log.append("pairwise distinctness check: " + str(pairwise_count) + " pairs enumerated, all distinct mod D_n")

    qvals = {lab: q_of(reps[lab]) for lab in labels}
    n_over_4 = Rational(n, 4)
    n_over_4_reduced = n_over_4 - 2 * (n_over_4 // 2)
    assert qvals["s"] == n_over_4_reduced, "n=" + str(n) + ": q(s) arm mismatch"
    assert qvals["c"] == n_over_4_reduced, "n=" + str(n) + ": q(c) arm mismatch"
    assert qvals["v"] == Rational(1), "n=" + str(n) + ": q(v) closed form mismatch"
    log.append("q(v)=" + str(qvals["v"]) + "  q(s)=" + str(qvals["s"]) + "  q(c)=" + str(qvals["c"]) +
                "   (two arms agree: direct dot product == closed form n/4, 1)")

    add_table = {}
    for a in labels:
        for b in labels:
            summed = vec_add(reps[a], reps[b])
            lab = coset_label(summed, reps)
            assert lab is not None, "n=" + str(n) + ": sum " + a + "+" + b + " not recognized"
            add_table[(a, b)] = lab
    log.append("addition table built by vector sum + coset lookup, " + str(len(add_table)) + " entries enumerated (4x4=16)")

    order = {}
    for a in labels:
        if a == "0":
            order[a] = 1
            continue
        cur = a
        k = 1
        while cur != "0":
            cur = add_table[(cur, a)]
            k += 1
            if k > 10:
                break
        order[a] = k
    is_cyclic = 4 in order.values()
    group_struct = "Z/4 (cyclic C4)" if is_cyclic else "Z/2 x Z/2 (Klein four)"
    log.append("element orders: " + str(order) + "  =>  A_n = " + group_struct)

    nonzero_vals = [qvals["v"], qvals["s"], qvals["c"]]
    all_integer = all(v.q == 1 for v in nonzero_vals)
    all_half = all((2 * v).q == 1 for v in nonzero_vals)
    if all_integer:
        granularity = "Z/2 level (全部 q(x) in Z)"
    elif all_half:
        granularity = "Z/4 level (全部 q(x) in (1/2)Z, 至少一个不在 Z)"
    else:
        granularity = "Z/8 level (至少一个 q(x) in (1/4)Z \\ (1/2)Z)"
    log.append("value-domain granularity: " + granularity)

    twoq_is_Z4 = all_half
    log.append("2q is Z/4-valued (2q(x) in Z for all x): " + str(twoq_is_Z4))

    log.append("core judgment: existence of tq: A -> Z/4 with tq(x+y)=tq(x)+tq(y)+2b(x,y) mod 4")
    if not twoq_is_Z4:
        bad = None
        for lab in labels:
            if qvals[lab] != 0 and (2 * qvals[lab]).q != 1:
                bad = lab
                break
        log.append("  FAIL at the necessary-condition stage: any Z/4-valued tq with q(x)=tq(x)/2 mod 2Z "
                    "forces tq(x)/2 in (1/2)Z, i.e. 2q(x) in Z, for ALL x. "
                    "Counterexample: x=" + str(bad) + ", q(" + str(bad) + ")=" + str(qvals[bad]) +
                    ", 2*q(" + str(bad) + ")=" + str(2 * qvals[bad]) + " not in Z. "
                    "=> no Z/4-valued quadratic refinement exists for n=" + str(n) + ".")
        core_judgment = "否 (不存在)"
    else:
        def TQ(lab):
            val = 2 * qvals[lab]
            val = val - 4 * (val // 4)
            while val < 0:
                val += 4
            while val >= 4:
                val -= 4
            return val

        def B(a, b):
            summed_lab = add_table[(a, b)]
            val = qvals[summed_lab] - qvals[a] - qvals[b]
            val = val - 2 * (val // 2)
            while val < 0:
                val += 2
            while val >= 2:
                val -= 2
            assert val.q == 1 and val in (0, 1), "n=" + str(n) + ": b(" + a + "," + b + ")=" + str(val) + " not Z/2-valued"
            return val

        checked = 0
        all_ok = True
        for a in labels:
            for b in labels:
                lhs = TQ(add_table[(a, b)])
                rhs = TQ(a) + TQ(b) + 2 * B(a, b)
                rhs = rhs - 4 * (rhs // 4)
                while rhs < 0:
                    rhs += 4
                while rhs >= 4:
                    rhs -= 4
                checked += 1
                if lhs != rhs:
                    all_ok = False
                    log.append("  cocycle FAILS at (x,y)=(" + a + "," + b + "): lhs=" + str(lhs) + " rhs=" + str(rhs))
        log.append("  cocycle checked exhaustively over " + str(checked) + " (x,y) pairs (4x4=16), all_ok=" + str(all_ok))
        core_judgment = "是 (存在)" if all_ok else "否 (cocycle fails despite 2q integral)"
        log.append("  tq(x)=2*q(x) mod 4 values: " + ", ".join(lab + ":" + str(TQ(lab)) for lab in labels))

    log.append("CORE JUDGMENT n=" + str(n) + ": " + core_judgment)

    sigma = n
    gauss_terms = [exp(I * pi * qvals[lab]) for lab in labels]
    gauss_sum = sum(gauss_terms)
    gauss_sum_simplified = simplify(expand_complex(gauss_sum))

    rhs_milgram = sqrt(4) * exp(2 * pi * I * Rational(sigma, 8))
    rhs_simplified = simplify(expand_complex(rhs_milgram))

    diff = simplify(expand_complex(gauss_sum - rhs_milgram))
    equal = simplify(diff) == 0
    log.append("Milgram: sum_x exp(i*pi*q(x)) = " + str(gauss_sum_simplified))
    log.append("Milgram: sqrt(|A|)*exp(2*pi*i*sigma/8), sigma=n=" + str(sigma) + ": " + str(rhs_simplified))
    log.append("Milgram exact equality (sympy simplify(diff)==0): " + str(equal))

    return {
        "n": n,
        "group": group_struct,
        "qvals": qvals,
        "granularity": granularity,
        "twoq_Z4": twoq_is_Z4,
        "core_judgment": core_judgment,
        "milgram_equal": equal,
    }

def main():
    log = []
    results = []
    for n in range(3, 13):
        results.append(report_for_n(n, log))

    log.append("")
    log.append("")
    log.append("===== SUMMARY TABLE =====")
    header = "| n | A_n | q(v),q(s),q(c) | granularity | 2q in Z/4 | core judgment | Milgram equal |"
    log.append(header)
    log.append("|---|---|---|---|---|---|---|")
    for r in results:
        qs = "1, " + str(r["qvals"]["s"]) + ", " + str(r["qvals"]["c"])
        log.append("| " + str(r["n"]) + " | " + r["group"] + " | " + qs + " | " + r["granularity"] +
                    " | " + str(r["twoq_Z4"]) + " | " + r["core_judgment"] + " | " + str(r["milgram_equal"]) + " |")

    out_path = "D:\\AI thoery\\.agent\\scripts\\有趣的拓扑和几何的互洽\\dn_discriminant_form_results.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("\n".join(log))

if __name__ == "__main__":
    main()
