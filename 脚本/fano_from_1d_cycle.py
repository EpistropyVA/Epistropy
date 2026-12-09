"""
fano_from_1d_cycle.py

WHAT IS COMPUTED
----------------
Three independent constructions of the Fano plane PG(2, F_2) and the checks
that relate them, plus two falsification arms.

  MODEL A (2D algebraic)  points = F_2^3 \ {0}          lines = {a, b, a XOR b}
  MODEL B (1D cyclic)     points = Z/7                  lines = translates of a
                                                        3-element base block B
  BRIDGE                  discrete log in F_8 = F_2[x]/(x^3 + x + 1)

  S1  Fano axioms verified on MODEL A (incidence counts, both uniqueness laws,
      non-degeneracy).
  S2  MODEL B built from the (7,3,1) perfect difference set property alone;
      isomorphism A <-> B exhibited explicitly via the F_8 discrete log.
  S3  Minimality: exhaustive search over all linear spaces (pairwise-balanced,
      lambda = 1) on k = 4,5,6 points, testing whether any satisfies the dual
      axiom plus non-degeneracy.

  FALSIFICATION ARM 1  All C(7,3) = 35 three-element subsets of Z/7 are tested
      for the perfect-difference-set property. If every subset passed, the
      construction would carry no information.
  FALSIFICATION ARM 2  The same base-block construction is run over Z/n for
      n in 3..20. If a projective plane appeared for n != 7 at block size 3,
      the claim "7 is forced" would be false.

  Expectation registered before running: S1, S2, S3 PASS; ARM 1 reports a
  proper subset of the 35 (not all, not zero); ARM 2 reports n = 7 only.
  A FAIL on any line is reported as-is, not suppressed.

SCOPE
-----
Establishes: the incidence structure of the Fano plane is recoverable from a
cyclic order on 7 elements together with one 3-element block, and 7 is the
least order at which a non-degenerate projective plane exists.

Does NOT establish: any claim about which objects the 7 points denote, about
S^0, about probes, or about dimension in the cascade sense. Those are
interpretive layers external to this file.
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


# ---------------------------------------------------------------- MODEL A

def model_a():
    """points = F_2^3 minus zero; lines = closed triples under XOR."""
    points = list(range(1, 8))
    lines = set()
    for a, b in itertools.combinations(points, 2):
        c = a ^ b
        lines.add(frozenset((a, b, c)))
    return points, sorted(lines, key=sorted)


def check_projective_plane(points, lines, label):
    """Returns (ok, list of (test_name, passed, detail))."""
    res = []
    P, L = list(points), [set(l) for l in lines]

    res.append(("point count == 7", len(P) == 7, f"{len(P)}"))
    res.append(("line count == 7", len(L) == 7, f"{len(L)}"))

    sizes = sorted({len(l) for l in L})
    res.append(("every line has 3 points", sizes == [3], f"sizes={sizes}"))

    degs = sorted({sum(1 for l in L if p in l) for p in P})
    res.append(("every point on 3 lines", degs == [3], f"degrees={degs}"))

    bad = [(a, b) for a, b in itertools.combinations(P, 2)
           if sum(1 for l in L if a in l and b in l) != 1]
    res.append(("2 points -> exactly 1 line", not bad, f"violations={len(bad)}"))

    bad2 = [(i, j) for i, j in itertools.combinations(range(len(L)), 2)
            if len(L[i] & L[j]) != 1]
    res.append(("2 lines -> exactly 1 point", not bad2, f"violations={len(bad2)}"))

    quad = any(
        all(not set(q).issuperset(t) for l in L for t in [l] if len(set(q) & l) >= 3)
        for q in itertools.combinations(P, 4)
    )
    # explicit form: exists 4 points, no 3 of them collinear
    quad = False
    for q in itertools.combinations(P, 4):
        if all(len(set(t) & l) < 3 for t in itertools.combinations(q, 3) for l in L
               if set(t).issubset(l)) and \
           all(not set(t).issubset(l) for t in itertools.combinations(q, 3) for l in L):
            quad = True
            break
    res.append(("exists 4 points, no 3 collinear", quad, f"{quad}"))

    ok = all(p for _, p, _ in res)
    emit(f"[{label}]")
    for name, passed, detail in res:
        emit(f"   {'PASS' if passed else 'FAIL'}  {name:<34} {detail}")
    return ok


# ---------------------------------------------------------------- MODEL B

def is_perfect_difference_set(B, n):
    """B subset of Z/n. True iff every nonzero residue occurs exactly once
    as a difference of two distinct elements of B."""
    seen = {}
    for a, b in itertools.permutations(B, 2):
        d = (a - b) % n
        seen[d] = seen.get(d, 0) + 1
    if 0 in seen:
        return False
    return all(seen.get(d, 0) == 1 for d in range(1, n))


def model_b(B, n=7):
    points = list(range(n))
    lines = sorted({frozenset((b + t) % n for b in B) for t in range(n)},
                   key=sorted)
    return points, lines


# ---------------------------------------------------------------- BRIDGE

def f8_powers():
    """x^i in F_2[x]/(x^3+x+1), encoded as 3-bit ints (bit k = coeff of x^k)."""
    p = 1
    out = []
    for _ in range(7):
        out.append(p)
        p <<= 1
        if p & 0b1000:
            p ^= 0b1011          # x^3 = x + 1
    return out


# ---------------------------------------------------------------- MINIMALITY

def linear_spaces(k):
    """Enumerate all partitions of the pair-set of {0..k-1} into 'lines'
    (subsets of size >= 2) such that every pair lies in exactly one line.
    Yields lists of frozensets."""
    pts = list(range(k))
    all_pairs = list(itertools.combinations(pts, 2))

    def rec(remaining, acc):
        if not remaining:
            yield list(acc)
            return
        a, b = remaining[0]
        # every line through (a,b): any superset of {a,b} whose internal pairs
        # are all still unused
        others = [p for p in pts if p not in (a, b)]
        for r in range(0, len(others) + 1):
            for extra in itertools.combinations(others, r):
                line = frozenset((a, b) + extra)
                pairs = set(itertools.combinations(sorted(line), 2))
                if pairs <= set(remaining):
                    yield from rec([p for p in remaining if p not in pairs],
                                   acc + [line])

    yield from rec(all_pairs, [])


def dual_and_nondegenerate(k, lines):
    L = [set(l) for l in lines]
    if len(L) < 2:
        return False
    for i, j in itertools.combinations(range(len(L)), 2):
        if len(L[i] & L[j]) != 1:
            return False
    for q in itertools.combinations(range(k), 4):
        if all(not set(t).issubset(l)
               for t in itertools.combinations(q, 3) for l in L):
            return True
    return False


# ---------------------------------------------------------------- RUN

def main():
    emit("=" * 68)
    emit("fano_from_1d_cycle.py")
    emit("=" * 68)
    emit()

    # ---- S1
    emit("S1 . MODEL A : F_2^3 \\ {0}, lines = XOR-closed triples")
    pa, la = model_a()
    emit(f"   lines: {[sorted(l) for l in la]}")
    ok_a = check_projective_plane(pa, la, "MODEL A axioms")
    emit()

    # ---- S2
    emit("S2 . MODEL B : Z/7 with a 3-element base block, lines = translates")
    B = frozenset({0, 1, 3})
    emit(f"   base block B = {sorted(B)}")
    emit(f"   perfect difference set: {is_perfect_difference_set(B, 7)}")
    pb, lb = model_b(B, 7)
    emit(f"   lines: {[sorted(l) for l in lb]}")
    ok_b = check_projective_plane(pb, lb, "MODEL B axioms")
    emit()

    emit("   BRIDGE : i  |->  x^i  in F_8 = F_2[x]/(x^3+x+1)")
    pw = f8_powers()
    for i, v in enumerate(pw):
        emit(f"      {i} -> {v:03b} = {v}")
    mapped = sorted({frozenset(pw[i] for i in l) for l in lb}, key=sorted)
    iso = mapped == la
    emit(f"   image of MODEL B lines == MODEL A lines : "
         f"{'PASS' if iso else 'FAIL'}")
    if not iso:
        emit(f"      image = {[sorted(l) for l in mapped]}")
    emit()

    # ---- ARM 1
    emit("ARM 1 . all C(7,3)=35 three-subsets of Z/7 tested for the")
    emit("        perfect-difference-set property")
    good = [S for S in itertools.combinations(range(7), 3)
            if is_perfect_difference_set(frozenset(S), 7)]
    emit(f"   passing subsets : {len(good)} / 35")
    emit(f"   {good}")
    arm1 = 0 < len(good) < 35
    emit(f"   discriminating (neither 0 nor 35) : "
         f"{'PASS' if arm1 else 'FAIL'}")
    emit()

    # ---- ARM 2
    emit("ARM 2 . same construction over Z/n, block size 3, n = 3..20")
    hits = []
    for n in range(3, 21):
        found = [S for S in itertools.combinations(range(n), 3)
                 if is_perfect_difference_set(frozenset(S), n)]
        if found:
            hits.append(n)
    emit(f"   n admitting a (n,3,1) perfect difference set : {hits}")
    arm2 = hits == [7]
    emit(f"   unique to n=7 : {'PASS' if arm2 else 'FAIL'}")
    emit()

    # ---- S3
    emit("S3 . minimality : exhaustive linear-space search, k = 4,5,6")
    ok_min = True
    for k in (4, 5, 6):
        cnt = 0
        found = []
        for ls in linear_spaces(k):
            cnt += 1
            if dual_and_nondegenerate(k, ls):
                found.append(ls)
        emit(f"   k={k}: linear spaces enumerated = {cnt}, "
             f"non-degenerate projective planes = {len(found)}")
        if found:
            ok_min = False
            emit(f"      {found}")
    emit(f"   no projective plane below 7 points : "
         f"{'PASS' if ok_min else 'FAIL'}")
    emit()

    # ---- summary
    emit("=" * 68)
    emit("SUMMARY")
    rows = [
        ("S1 MODEL A is the Fano plane", ok_a),
        ("S2 MODEL B is the Fano plane", ok_b),
        ("S2 bridge A <-> B is an isomorphism", iso),
        ("ARM 1 difference-set test discriminates", arm1),
        ("ARM 2 block size 3 forces n = 7", arm2),
        ("S3 7 points is minimal", ok_min),
    ]
    for name, v in rows:
        emit(f"   {'PASS' if v else 'FAIL'}  {name}")
    emit("=" * 68)

    with open(__file__.replace(".py", "_results.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
