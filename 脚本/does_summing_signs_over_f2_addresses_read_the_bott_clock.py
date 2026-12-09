"""Does summing the Z-signs e_x^2 over the F2^n blade addresses read the Bott clock of Cl(p,q)?

Object: Cl(p,q), p generators square +1, q square -1, n = p+q. Blades e_x, x in F2^n (subset).
  e_x^2 = (-1)^{k(k-1)/2} * (-1)^{b}, k = |x|, b = number of '-' generators in x.
Sums:
  S(p,q) = sum_x e_x^2                       (real: Z-sign summed over F2 addresses)
  T(p,q) = sum_x i^{|x|} e_x^2               (graded: grade weighted by i, a Z/4 refinement)
Known (literature, not framework): the real type of Cl(p,q) depends only on m = (p - q) mod 8:
  m=0,2: M(R) · m=1: M(R)+M(R) · m=3,7: M(C) · m=4,6: M(H) · m=5: M(H)+M(H)
Claims:
  B1 S / 2^{floor(n/2)} depends only on m, n ≤ 12 exhaustive over (p,q)
  B2 sign(S) = + on R-type, - on H-type, S = 0 on C-type; |S| = 2^{(n+1)/2} exactly on split types (m = 1, 5)
  B3 T / 2^{n/2} is an 8th root of unity times a constant and its phase determines m mod 8 completely (all 8 distinct)
  B4 a hand check: Cl(0,2) = H: blades 1, e1, e2, e12 square +1, -1, -1, -1 -> S = -2
Falsification arm F: drop the reversal sign (-1)^{k(k-1)/2}; then S/2^{floor(n/2)} is no longer a function of m alone.
"""
import cmath
import math
from math import comb


def S(p, q, reversal=True):
    tot = 0
    for a in range(p + 1):
        for b in range(q + 1):
            k = a + b
            s = (-1) ** b * ((-1) ** (k * (k - 1) // 2) if reversal else 1)
            tot += comb(p, a) * comb(q, b) * s
    return tot


def T(p, q):
    tot = 0
    for a in range(p + 1):
        for b in range(q + 1):
            k = a + b
            tot += comb(p, a) * comb(q, b) * (-1) ** b * (-1) ** (k * (k - 1) // 2) * (1j ** k)
    return tot


TYPE = {0: "R", 2: "R", 1: "RR", 3: "C", 7: "C", 4: "H", 6: "H", 5: "HH"}
NMAX = 12
res = []

by_m = {}
ok1 = True
for n in range(1, NMAX + 1):
    for p in range(n + 1):
        q = n - p
        m = (p - q) % 8
        v = S(p, q) / 2 ** (n // 2)
        key = (m, n % 2)
        if key in by_m and abs(by_m[key] - v) > 1e-9:
            ok1 = False
        by_m.setdefault(key, v)
print("S/2^floor(n/2) by (m, n mod 2):", {k: round(v, 3) for k, v in sorted(by_m.items())})
res.append(("B1 S/2^floor(n/2) is a function of m = p-q mod 8 (n ≤ 12, all p,q)", ok1))

ok2 = True
for n in range(1, NMAX + 1):
    for p in range(n + 1):
        q = n - p
        m = (p - q) % 8
        s = S(p, q)
        t = TYPE[m]
        if t == "C" and s != 0:
            ok2 = False
        if t in ("R", "RR") and s <= 0:
            ok2 = False
        if t in ("H", "HH") and s >= 0:
            ok2 = False
        if t in ("RR", "HH") and abs(abs(s) - 2 ** ((n + 1) / 2)) > 1e-9:
            ok2 = False
res.append(("B2 sign(S) reads R(+)/H(-)/C(0); |S| = 2^{(n+1)/2} exactly on split types", ok2))

phase = {}
ok3 = True
for n in range(1, NMAX + 1):
    for p in range(n + 1):
        q = n - p
        m = (p - q) % 8
        t = T(p, q)
        if abs(abs(t) - 2 ** (n / 2)) > 1e-6:
            ok3 = False
        ph = round((cmath.phase(t) / (math.pi / 4)) % 8, 6)
        if m in phase and abs(phase[m] - ph) > 1e-6:
            ok3 = False
        phase.setdefault(m, ph)
print("phase of T in units of pi/4, by m:", dict(sorted(phase.items())))
ok3 = ok3 and len(set(round(v) for v in phase.values())) == 8 and all(abs(v - round(v)) < 1e-6 for v in phase.values())
res.append(("B3 |T| = 2^{n/2} and arg T is an 8th root of unity separating all 8 classes of m", ok3))

res.append(("B4 hand check Cl(0,2) = H gives S = -2", S(0, 2) == -2))


def S_even(p, q):
    tot = 0
    for a in range(p + 1):
        for b in range(q + 1):
            k = a + b
            if k % 2 == 0:
                tot += comb(p, a) * comb(q, b) * (-1) ** b * (-1) ** (k * (k - 1) // 2)
    return tot


# B5 (added after B3 FAILed): the grading as a second axis. Pair (S, S_even) per m.
pair, ok5 = {}, True
for n in range(2, NMAX + 1):
    for p in range(n + 1):
        q = n - p
        m = (p - q) % 8
        sig = (round(S(p, q) / 2 ** (n // 2), 6), round(S_even(p, q) / 2 ** ((n - 1) // 2), 6))
        if m in pair and pair[m] != sig:
            ok5 = False
        pair.setdefault(m, sig)
print("(S/2^floor(n/2), S_even/2^floor((n-1)/2)) by m:", dict(sorted(pair.items())))
res.append(("B5 whole sum + even-part sum separate all 8 classes of m (2 ≤ n ≤ 12)", ok5 and len(set(pair.values())) == 8))

by_mF, okF = {}, True
for n in range(1, NMAX + 1):
    for p in range(n + 1):
        q = n - p
        key = ((p - q) % 8, n % 2)
        v = S(p, q, reversal=False) / 2 ** (n // 2)
        if key in by_mF and abs(by_mF[key] - v) > 1e-9:
            okF = False
        by_mF.setdefault(key, v)
res.append(("F  without the reversal sign the sum is no longer a function of m (falsification arm)", not okF))

for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(ok for _, ok in res)}/{len(res)}")
