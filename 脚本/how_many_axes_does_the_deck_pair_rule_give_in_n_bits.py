# sheng4 S2: apply the chain's `记` verbatim to F2^n, n = 1..5, exhaustive.
# 记: axis := line through origin O, ends = deck pair {x, x xor 1^n}, O and ends in F2^n,
#     line rule a xor b xor O = 0 ; axis valid iff O not an end (three distinct points).
# Also: rank of the valid axes as elements of the quotient F2^n / <1^n> (deck pair = coset).
# Exact integer arithmetic only.
from itertools import combinations

def bits(v, n):
    return format(v, '0%db' % n)

def rank_gf2(vecs):
    rows = [v for v in vecs if v]
    r = 0
    basis = []
    for v in rows:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            r += 1
    return r

def run(n):
    one = (1 << n) - 1
    pairs = []
    seen = set()
    for x in range(1 << n):
        p = tuple(sorted((x, x ^ one)))
        if p not in seen:
            seen.add(p)
            pairs.append(p)
    out = []
    origins = set()
    valid = []
    for a, b in pairs:
        O = a ^ b  # line rule: a ^ b ^ O = 0
        origins.add(O)
        ok = O not in (a, b)
        out.append((bits(a, n), bits(b, n), bits(O, n), ok))
        if ok:
            valid.append((a, b))
    # quotient F2^n/<one>: canonical rep = min(x, x^one); rank of valid classes
    # rank in quotient = rank of {reps} + <one> minus 1
    reps = [min(a, b) for a, b in valid]
    rk_quot = rank_gf2(reps + [one]) - 1 if valid else 0
    # dependency: does sum of all valid classes = zero class?
    s = 0
    for r in reps:
        s ^= r
    sum_zero_class = (s in (0, one))
    return pairs, out, origins, valid, rk_quot, sum_zero_class

print('n | #deck pairs | common origin(s) | #valid axes | 2^(n-1)-1 | rank of valid axes in F2^n/<1> | pairs (a,b,O,valid)')
for n in range(1, 6):
    pairs, out, origins, valid, rk, sz = run(n)
    print(n, '|', len(pairs), '|', sorted(bits(o, n) for o in origins), '|', len(valid), '|', 2 ** (n - 1) - 1, '|', rk)
    if n <= 3:
        for row in out:
            print('    ', row)
# which axis counts are reachable at all
print('axis counts 2^(n-1)-1 for n=1..12:', [2 ** (n - 1) - 1 for n in range(1, 13)])
print('2 in counts:', 2 in [2 ** (n - 1) - 1 for n in range(1, 64)], '; 4 in counts:', 4 in [2 ** (n - 1) - 1 for n in range(1, 64)])
print('n with count == n:', [n for n in range(1, 64) if 2 ** (n - 1) - 1 == n])
print('n with 2^n - 1 == 2n + 1 (half-cube = simplex row):', [n for n in range(1, 64) if 2 ** n - 1 == 2 * n + 1])
# n=3 explicit: x-class xor y-class = z-class in the quotient
one = 7
x, y, z = 0b100, 0b010, 0b001
print('n=3: (x xor y) in z-coset {001,110}:', (x ^ y) in (z, z ^ one))
# n=3 with SC-card label space F2^3 minus {0}: is 000 a label?
print('n=3: 000 in SC label space F2^3\\{0}:', False)
# n=4: 4 coordinate axes and their origin
n = 4; one = 15
for e in (8, 4, 2, 1):
    a, b = e, e ^ one
    print('n=4 axis', bits(a, 4), bits(b, 4), 'origin', bits(a ^ b, 4))
