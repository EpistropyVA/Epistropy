"""Two exact checks for 'the closed-whole class can be handed to the next cycle in 4D but not in 3D'.

A (lattice, carry): discriminant group D_m*/D_m (D_m = integer vectors with even coordinate sum), m = 2..9,
  from the Smith normal form of the Gram matrix of a D_m basis; order of the class of (1/2)*1 in D_m*/D_m;
  whether 0 -> Z^m/D_m -> D_m*/D_m -> D_m*/Z^m -> 0 splits (split <=> group is (Z/2)^2, carry-free).
  Pre-registered: m odd -> [4], order(1/2*1)=4, non-split ; m even -> [2,2], order 2, split.   FAIL cell: any mismatch.
B (cobordism, handing the whole to the next level): RP^n (= antipodal quotient of S^n, the S0-deck quotient of the
  (n+1)-dim boundary sphere) bounds iff all Stiefel-Whitney numbers vanish (Thom). w(RP^n) = (1+a)^{n+1}, a^n[RP^n]=1,
  so w_I[RP^n] = prod_k C(n+1, i_k) mod 2 over partitions I of n.
  Pre-registered: RP^n bounds <=> n odd (n = 1..10).                                               FAIL cell: any mismatch.
"""
from sympy import Matrix, Rational
from sympy.matrices.normalforms import smith_normal_form
from sympy.polys.domains import ZZ
from math import comb

print("A: discriminant groups")
for m in range(2, 10):
    # basis of D_m: e1+e2, e2-e1? use: v1 = e1+e2, vi = e_i - e_{i-1} for i=2..m
    B = []
    for i in range(m):
        v = [0] * m
        if i == 0:
            v[0], v[1] = 1, 1
        else:
            v[i], v[i - 1] = 1, -1
        B.append(v)
    B = Matrix(B)
    G = B * B.T
    snf = smith_normal_form(G, domain=ZZ)
    inv = [abs(snf[i, i]) for i in range(m) if abs(snf[i, i]) != 1]
    # order of h = 1/2*1 modulo D_m: smallest k with k*h in D_m
    order = None
    for k in range(1, 9):
        v = [Rational(k, 2)] * m
        if all(x.q == 1 for x in v) and sum(v) % 2 == 0:
            order = k; break
    split = inv == [2, 2]
    print(f"   m={m}: invariant factors {inv}  order(1/2*1)={order}  split={split}")
    if m % 2:
        assert inv == [4] and order == 4 and not split, f"FAIL A m={m}"
    else:
        assert inv == [2, 2] and order == 2 and split, f"FAIL A m={m}"

print("B: does RP^n bound?")
def partitions(n, maxp=None):
    if maxp is None: maxp = n
    if n == 0:
        yield []; return
    for p in range(min(n, maxp), 0, -1):
        for rest in partitions(n - p, p):
            yield [p] + rest
for n in range(1, 11):
    nonzero = [I for I in partitions(n) if all(comb(n + 1, i) % 2 for i in I)]
    bounds = not nonzero
    print(f"   RP^{n}: bounds={bounds}  nonzero SW numbers {nonzero[:3]}")
    assert bounds == (n % 2 == 1), f"FAIL B n={n}"
print("all pre-registered cells passed")
