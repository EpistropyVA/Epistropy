# -*- coding: utf-8 -*-
"""
division_is_flat_on_rigidity.py

Three measurements, one question
--------------------------------
Question: does adding division to (+, x) produce anything new, measured by
the framework's own ruler (S0-series section 1b.22: rigidity = log2|Aut|)?

Part A -- the word model of "simplified division"
    b^a is realised as the set of length-a words over an alphabet of size b.
    The pop map  X_a -> X_{a-1}  deletes the last letter.
    Measures: fibre size, injectivity, surjectivity, number of sections.
    Claim under test: fibre size = b, so the pop map is invertible iff b = 1,
    and has no section at all iff b = 0. No logarithm is used anywhere.

Part B -- does divisibility add automorphisms? (finite rings Z/n)
    Z/n is a field exactly when n is prime, i.e. exactly when every nonzero
    element is invertible. Brute-force count of unital ring automorphisms.
    Claim under test: |Aut| = 1 for every n, prime or not, so the presence of
    division changes nothing on the ruler.

Part C -- where do automorphisms actually come from? (fields F_{p^k})
    Brute-force count of field automorphisms of F_{p^k} built as
    F_p[x]/(f) for an irreducible f of degree k.
    Claim under test: |Aut| = k = the extension degree = the stack depth.
    Automorphisms scale with stacking, not with divisibility.

Scope
-----
Finite objects only. The infinite claims (Aut(Q,+,x) = Aut(R,+,x) = 1,
Aut(C,+,x) continuous = Z/2, Aut(Q,<) huge) are literature facts and are NOT
computed here; they are listed in the closing note as external, not measured.
"""

from itertools import product as iproduct


# =====================================================================
# Part A -- word model
# =====================================================================

def words(b, a):
    """All length-a words over alphabet {0,...,b-1}."""
    if b == 0:
        return [] if a > 0 else [()]
    return [tuple(w) for w in iproduct(range(b), repeat=a)]


def pop_map_report(b, a):
    src = words(b, a)
    dst = words(b, a - 1)
    images = {}
    for w in src:
        images.setdefault(w[:-1] if a > 0 else (), []).append(w)

    fibre_sizes = sorted({len(v) for v in images.values()}) or [0]
    covered = len(images)
    injective = all(len(v) == 1 for v in images.values()) and len(src) == len(dst)
    surjective = covered == len(dst)

    # number of sections: one free choice of preimage per element of dst
    if surjective and dst:
        sections = 1
        for t in dst:
            sections *= len(images[t])
    elif not dst:
        sections = 1
    else:
        sections = 0

    return {
        "b": b, "a": a,
        "|X_a|": len(src), "|X_{a-1}|": len(dst),
        "fibre sizes": fibre_sizes,
        "injective": injective,
        "surjective": surjective,
        "sections": sections,
    }


def part_a():
    print("=" * 72)
    print("PART A -- pop map on words: the operation that looks like division")
    print("=" * 72)
    print("  b = alphabet size (the base) ; a = word length (the exponent)")
    print("")
    hdr = "%3s %3s %8s %10s %12s %10s %11s %9s"
    print(hdr % ("b", "a", "|X_a|", "|X_{a-1}|", "fibre", "injective",
                 "surjective", "sections"))
    rows = []
    for b in (0, 1, 2, 3, 4):
        for a in (1, 2, 3):
            r = pop_map_report(b, a)
            rows.append(r)
            print(hdr % (r["b"], r["a"], r["|X_a|"], r["|X_{a-1}|"],
                         ",".join(map(str, r["fibre sizes"])),
                         r["injective"], r["surjective"], r["sections"]))
    print("")
    # verdicts
    inj_bases = sorted({r["b"] for r in rows if r["injective"]})
    nosec_bases = sorted({r["b"] for r in rows if r["sections"] == 0})
    fibre_eq_b = all(r["fibre sizes"] == [r["b"]] for r in rows if r["b"] > 0)
    print("  fibre size equals b for every b > 0 tested : %s" % fibre_eq_b)
    print("  bases where the pop map is invertible      : %s" % inj_bases)
    print("  bases where no section exists              : %s" % nosec_bases)
    print("")
    print("  READING: invertibility of the pop map is decided by one integer,")
    print("  the fibre size, which equals the base. No logarithm is involved.")
    print("  b=0 has an empty fibre, hence no section -- this is 0^0.")
    print("")
    return inj_bases, nosec_bases, fibre_eq_b


# =====================================================================
# Part B -- ring automorphisms of Z/n
# =====================================================================

def is_prime(n):
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def aut_Zn(n):
    """Unital ring automorphisms of Z/n. A unital ring map is determined by
    f(1)=1, hence f = id. Verified by brute force over all additive maps
    determined by the image of the generator 1."""
    count = 0
    witnesses = []
    for img in range(n):
        # additive map determined by 1 -> img is f(x) = img*x mod n
        add_ok = all((img * ((x + y) % n)) % n == ((img * x) + (img * y)) % n
                     for x in range(n) for y in range(n))
        mul_ok = all((img * ((x * y) % n)) % n == ((img * x) * (img * y)) % n
                     for x in range(n) for y in range(n))
        unital = (img % n) == (1 % n)
        bijective = len({(img * x) % n for x in range(n)}) == n
        if add_ok and mul_ok and bijective and unital:
            count += 1
            witnesses.append(img)
    return count, witnesses


def units_count(n):
    def gcd(a, b):
        while b:
            a, b = b, a % b
        return a
    return sum(1 for x in range(1, n) if gcd(x, n) == 1)


def part_b():
    print("=" * 72)
    print("PART B -- does divisibility add automorphisms?  (rings Z/n)")
    print("=" * 72)
    print("  Z/n is a field  <=>  n prime  <=>  every nonzero element invertible")
    print("")
    hdr = "%4s %8s %10s %14s %10s"
    print(hdr % ("n", "prime?", "field?", "units (n-1?)", "|Aut|"))
    auts = {}
    for n in range(2, 26):
        c, _ = aut_Zn(n)
        auts[n] = c
        p = is_prime(n)
        u = units_count(n)
        print(hdr % (n, p, p, "%d %s" % (u, "yes" if u == n - 1 else "no"), c))
    print("")
    distinct = sorted(set(auts.values()))
    field_auts = sorted({auts[n] for n in auts if is_prime(n)})
    nonfield_auts = sorted({auts[n] for n in auts if not is_prime(n)})
    print("  |Aut| values over fields (n prime)     : %s" % field_auts)
    print("  |Aut| values over non-fields           : %s" % nonfield_auts)
    print("  all |Aut| values seen                  : %s" % distinct)
    print("")
    print("  READING: the two columns are identical. Turning Z/n into a field")
    print("  -- i.e. switching division on -- moves the ruler by zero.")
    print("")
    return field_auts, nonfield_auts


# =====================================================================
# Part C -- field automorphisms of F_{p^k}
# =====================================================================

def poly_mod(a, f, p):
    """Reduce polynomial a (list, low-to-high) modulo f over F_p."""
    a = a[:]
    df = len(f) - 1
    while len(a) > df:
        c = a[-1] % p
        if c:
            shift = len(a) - len(f)
            for i in range(len(f)):
                a[shift + i] = (a[shift + i] - c * f[i]) % p
        a.pop()
    while len(a) < df:
        a.append(0)
    return [x % p for x in a]


def poly_mul(a, b, f, p):
    res = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            res[i + j] = (res[i + j] + x * y) % p
    return poly_mod(res, f, p)


def poly_add(a, b, p):
    return [(x + y) % p for x, y in zip(a, b)]


def is_irreducible(f, p):
    """f monic, degree k <= 4: irreducible iff no root (k<=3) and, for k=4,
    also no irreducible quadratic factor. Checked by brute-force division."""
    k = len(f) - 1
    if k <= 1:
        return True
    # no roots
    for r in range(p):
        val = 0
        for c in reversed(f):
            val = (val * r + c) % p
        if val == 0:
            return False
    if k <= 3:
        return True
    # k == 4: test all monic quadratics as divisors
    for b0 in range(p):
        for b1 in range(p):
            g = [b0, b1, 1]
            # trial divide f by g
            rem = f[:]
            while len(rem) >= len(g):
                c = rem[-1] % p
                shift = len(rem) - len(g)
                for i in range(len(g)):
                    rem[shift + i] = (rem[shift + i] - c * g[i]) % p
                while rem and rem[-1] % p == 0:
                    rem.pop()
            if not rem:
                return False
    return True


def find_irreducible(p, k):
    for coeffs in iproduct(range(p), repeat=k):
        f = list(coeffs) + [1]
        if is_irreducible(f, p):
            return f
    return None


def aut_Fpk(p, k):
    """Brute-force count of field automorphisms of F_p[x]/(f), deg f = k."""
    f = find_irreducible(p, k)
    if f is None:
        return None, None
    elems = [list(c) for c in iproduct(range(p), repeat=k)]
    one = [1] + [0] * (k - 1)
    gen = [0, 1] + [0] * (k - 2) if k >= 2 else [1]

    def key(v):
        return tuple(v)

    count = 0
    images = []
    for img in elems:
        # an F_p-algebra map is determined by x -> img ; it is an automorphism
        # iff img is a root of f and the induced map is bijective
        val = [0] * k
        power = one[:]
        for c in f:
            term = [(c * t) % p for t in power]
            val = poly_add(val, term, p)
            power = poly_mul(power, img, f, p)
        if any(val):
            continue
        # build the induced map on all elements and test bijectivity
        seen = set()
        ok = True
        for e in elems:
            out = [0] * k
            power = one[:]
            for c in e:
                term = [(c * t) % p for t in power]
                out = poly_add(out, term, p)
                power = poly_mul(power, img, f, p)
            if key(out) in seen:
                ok = False
                break
            seen.add(key(out))
        if ok:
            count += 1
            images.append(tuple(img))
    return count, f


def part_c():
    print("=" * 72)
    print("PART C -- where automorphisms actually come from  (fields F_{p^k})")
    print("=" * 72)
    print("  every F_{p^k} has full division; only the stack depth k varies")
    print("")
    hdr = "%4s %4s %8s %22s %8s %14s"
    print(hdr % ("p", "k", "p^k", "irreducible f", "|Aut|", "|Aut| == k ?"))
    rows = []
    for p, k in ((2, 1), (2, 2), (2, 3), (2, 4),
                 (3, 1), (3, 2), (3, 3),
                 (5, 1), (5, 2)):
        c, f = aut_Fpk(p, k)
        rows.append((p, k, c))
        print(hdr % (p, k, p ** k, str(f), c, c == k))
    print("")
    all_match = all(c == k for _, k, c in rows)
    print("  |Aut(F_{p^k})| == k in every case tested : %s" % all_match)
    print("")
    print("  READING: division is present at every row and constant. The")
    print("  automorphism count tracks k, the number of times the base field")
    print("  was extended -- the stack depth. Overflow comes from stacking.")
    print("")
    return all_match


# =====================================================================

def main():
    print(__doc__)
    inj_bases, nosec_bases, fibre_eq_b = part_a()
    field_auts, nonfield_auts = part_b()
    all_match = part_c()

    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print("A  pop map invertible only for base 1        : %s" % (inj_bases == [1]))
    print("   no section exactly at base 0              : %s" % (nosec_bases == [0]))
    print("   fibre size = base, no logarithm needed    : %s" % fibre_eq_b)
    print("B  |Aut| identical with and without division : %s"
          % (field_auts == nonfield_auts == [1]))
    print("C  |Aut(F_{p^k})| = k = stack depth          : %s" % all_match)
    print("")
    print("Measured conclusion: on the rigidity ruler, switching division on")
    print("is a zero step (B). Every automorphism counted came from stacking")
    print("(C). And the invertibility of the operation that looks like")
    print("division is decided by a fibre cardinality (A), an integer, with")
    print("no logarithm and no continuum anywhere in the statement.")
    print("")
    print("NOT MEASURED HERE -- external, listed for the record only:")
    print("  Aut(Q,+,x) = Aut(R,+,x) = 1 ; Aut(C,+,x) continuous = Z/2 ;")
    print("  Aut(Z,<) = Z (translations) ; Aut(Q,<) is highly transitive.")
    print("  The last pair is the one the algebraic ruler cannot see.")


if __name__ == "__main__":
    main()
