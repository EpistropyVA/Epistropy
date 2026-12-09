"""does_every_rational_cos_squared_have_an_integer_direction_pair.py

Question: is every rational q = cos^2(angle) in [0, 1] realized by some pair of nonzero integer vectors u, v in Z^3?
(the claim「任意有理 c² 皆有整数方向实现」on the boundary-tomography card「面对角与轴两条线」)

Obstruction tested against the search:
  Lagrange: |u|^2 |v|^2 = (u.v)^2 + |u x v|^2.  For reduced q = m/n (0 < m < n) with cos^2 = q this gives
  |u x v|^2 = ((n - m)/m) (u.v)^2, and (u.v)^2 = m0 * m * f^2 forces |u x v|^2 = m0 (n - m) f^2, m0 = squarefree part of m.
  u x v is an integer vector, so m0 (n - m) f^2 must be a sum of three squares; by Legendre's three-square theorem
  (literature) that fails exactly when it has the form 4^a (8b + 7), and multiplying by f^2 never leaves that form.
  ==> NECESSARY condition for realizability: m0 (n - m) is not of the form 4^a (8b + 7).
  Sufficiency is NOT claimed; the box search below only reports how far the condition is from sufficient.

Search space: every ordered pair (u, v) of nonzero vectors with coordinates in [-B, B], B = 6, u and v taken with
  first nonzero coordinate > 0 (cos^2 is sign-blind); every q = m/n in lowest terms with n <= 16, plus q = 0 and 1.
Scope: exact Fraction arithmetic; realization only inside the box, so "not found in the box" is not a proof of
  unrealizability -- the proof for the obstructed q is the obstruction itself.
Pre-registered FAIL cells:
  (1) q = 1/8 realized in the box -> the obstruction argument is wrong.
  (2) any obstructed q (n <= 16) realized in the box -> the obstruction argument is wrong.
Reported, not gated: non-obstructed q (n <= 16) not realized in the box = sufficiency gap at this B;
  the six values on the card (1/2, 1/3, 8/9, 3/4, 9/13, 6/13) and their status.

Run: python does_every_rational_cos_squared_have_an_integer_direction_pair.py
  -> writes does_every_rational_cos_squared_have_an_integer_direction_pair_results.txt next to this file;
     first line = verdict.
"""
from fractions import Fraction
from itertools import product
from pathlib import Path

B = 6
NMAX = 16


def squarefree_part(m):
    r, p = 1, 2
    while p * p <= m:
        e = 0
        while m % p == 0:
            m //= p
            e += 1
        if e % 2:
            r *= p
        p += 1
    return r * m


def three_square_obstructed(N):
    """True iff N > 0 has the form 4^a (8b + 7) (Legendre: then N is not a sum of three squares)."""
    while N % 4 == 0:
        N //= 4
    return N % 8 == 7


def obstructed(q):
    m, n = q.numerator, q.denominator
    if m == 0 or m == n:
        return False
    return three_square_obstructed(squarefree_part(m) * (n - m))


def main():
    vecs = [v for v in product(range(-B, B + 1), repeat=3) if v != (0, 0, 0)]
    first_pos = [v for v in vecs if next(c for c in v if c != 0) > 0]
    realized = set()
    for u in first_pos:
        nu = sum(c * c for c in u)
        for v in first_pos:
            d = sum(a * b for a, b in zip(u, v))
            realized.add(Fraction(d * d, nu * sum(c * c for c in v)))

    targets = sorted({Fraction(m, n) for n in range(1, NMAX + 1) for m in range(0, n + 1)})
    obs = [q for q in targets if obstructed(q)]
    gaps = [q for q in targets if q not in realized]
    obs_realized = [q for q in obs if q in realized]
    gap_not_obs = [q for q in gaps if not obstructed(q)]
    one_eighth_realized = Fraction(1, 8) in realized
    card = [Fraction(1, 2), Fraction(1, 3), Fraction(8, 9), Fraction(3, 4), Fraction(9, 13), Fraction(6, 13)]

    fail = one_eighth_realized or bool(obs_realized)
    verdict = ("VERDICT: FAIL -- an obstructed q is realized" if fail else
               f"VERDICT: PASS -- universal claim false: 1/8 unrealized (prereg cell); obstructed set "
               f"{len(obs)}/{len(obs)} unrealized; box gaps {len(gaps)} = obstructed {len(obs)} + unobstructed {len(gap_not_obs)}")
    lines = [
        verdict,
        f"scope: q = m/n reduced, n <= {NMAX}, q in [0,1]: {len(targets)} values; pairs u, v in [-{B},{B}]^3 \\ 0, "
        f"first nonzero coord > 0: {len(first_pos)} vectors, {len(first_pos)**2} ordered pairs; exact Fractions",
        "necessary condition (Lagrange + Legendre three-square, literature): realizable => m0(n-m) not in 4^a(8b+7), "
        "m0 = squarefree part of m",
        f"prereg cell (1) q = 1/8 realized in box: {one_eighth_realized}",
        f"prereg cell (2) obstructed q realized in box: {[str(q) for q in obs_realized]}",
        f"obstructed q (n <= {NMAX}), {len(obs)}: {[str(q) for q in obs]}",
        f"not realized in box (n <= {NMAX}), {len(gaps)}: {[str(q) for q in gaps]}",
        f"not realized but not obstructed (sufficiency gap at B = {B}): {[str(q) for q in gap_not_obs]}",
        "card values: " + " · ".join(f"{q}: realized {q in realized}, obstructed {obstructed(q)}" for q in card),
    ]
    out = Path(__file__).with_name(Path(__file__).stem + "_results.txt")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
