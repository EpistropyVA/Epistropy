"""Of the 14 affine planes of AG(3,2) (cube vertices), which are real planes in R^3?

Predictions (pre-registered):
  Q1  exactly 12 are coplanar in R^3 (6 faces + 6 diagonal rectangles); the 2 regular tetrahedra are not
      ⟹ "solid" alone selects the tetrahedra; regularity comes with it (no separate isotropy requirement).
  Q2  an F2-plane {x : a·x ≡ c mod 2} is a real plane  <=>  some sign lift s ∈ {±1}^3 on supp(a) makes
      s·x constant on the 4 points. Tetrahedra fail: the lift needs pairwise-opposite signs on 3 coordinates
      (odd cycle) ⟹ parity takes two real levels (sum 0 and 2 = a carry).
FAIL cells: coplanar count != 12 ; a tetrahedron with a valid sign lift ; a coplanar plane without one.
"""
from itertools import combinations, product

V = list(product((0, 1), repeat=3))
add = lambda a, b: tuple((x + y) % 2 for x, y in zip(a, b))
planes = {frozenset((a, b, c, add(add(a, b), c))) for a, b, c in combinations(V, 3)}
planes = [p for p in planes if len(p) == 4]


def det3(u, v, w):
    return (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0]))


def coplanar(p):
    p = list(p)
    o = p[0]
    d = [tuple(x - y for x, y in zip(q, o)) for q in p[1:]]
    return det3(*d) == 0


def regular(p):
    return len({sum((x - y) ** 2 for x, y in zip(a, b)) for a, b in combinations(p, 2)}) == 1


def sign_lift(p):
    # find nonzero a in F2^3 with a·x constant mod 2 on p (the defining functional), then try sign lifts on supp(a)
    for a in V:
        if not any(a):
            continue
        if len({sum(ai * xi for ai, xi in zip(a, x)) % 2 for x in p}) != 1:
            continue
        supp = [i for i in range(3) if a[i]]
        for signs in product((1, -1), repeat=len(supp)):
            if len({sum(s * x[i] for s, i in zip(signs, supp)) for x in p}) == 1:
                return True
        return False


rows = [(coplanar(p), regular(p), sign_lift(p)) for p in planes]
n_cop = sum(r[0] for r in rows)
print("planes:", len(planes), " coplanar in R^3:", n_cop, " regular tetrahedra:", sum(r[1] for r in rows))
gates = [
    ("Q1 exactly 12 coplanar", n_cop == 12),
    ("Q1 non-coplanar <=> regular tetrahedron", all((not c) == t for c, t, _ in rows)),
    ("Q2 coplanar <=> sign lift exists (14/14)", all(c == s for c, _, s in rows)),
]
for g, ok in gates:
    print(("PASS " if ok else "FAIL ") + g)
print(f"TOTAL {sum(ok for _, ok in gates)}/{len(gates)}")
