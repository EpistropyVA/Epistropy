"""Where do today's horizontal results sit on the equivariant page E_2^{p,q} = H^p(G; H_q(X))?

Horizontal axis p: group cochains of G = GL(3,2), coboundary built from g - id.
Vertical axis q: cellular homology. X = mod-2 3-torus, H_1(X; F2) = F2^3 = addresses / translations.
So the q = 1 column is H^p(GL(3,2); F2^3). Computed here by brute force, for the natural module
(v -> Av) and the dual module (v -> A^{-T} v):
  H^0 = fixed vectors
  H^1 = Z^1 / B^1, Z^1 = crossed homomorphisms f(gh) = f(g) + g.f(h), B^1 = {g -> g.m - m}
Z^1 is enumerated by assigning values to two generators (8 x 8 = 64 candidates) and propagating
along the Cayley graph; a candidate survives iff propagation is consistent.
Pre-registered: H^0 = 0 and |H^1| = 2 for both modules; |Z^1| = 16 matches the registry's 16
complements (同名登记 §25.2: 8 point-fixing + 8 transitive). |B^1| = 8.
Not computed here: H^2. Its nonvanishing is carried by the framework's two 1344 groups (split
AGL(3,2) vs non-split signed octonion automorphisms, Fano机制 ⟦锚:1344不裂⟧); |H^2| = 2 is a
literature value, not recomputed. Whether T in the non-split group is the natural or the dual
module is not decided here (the abstract groups do not depend on it: transpose-inverse swaps them).
FAIL cells: H^0 != 0; |H^1| != 2; |Z^1| != 16.
"""
import itertools

V = list(itertools.product((0, 1), repeat=3))


def mv(M, v):
    return tuple(sum(M[r][c] * v[c] for c in range(3)) % 2 for r in range(3))


def mm(A, B):
    return tuple(tuple(sum(A[r][k] * B[k][c] for k in range(3)) % 2 for c in range(3)) for r in range(3))


def add(u, v):
    return tuple((a + b) % 2 for a, b in zip(u, v))


I3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
GL = [M for M in itertools.product(V, repeat=3) if len({mv(M, v) for v in V}) == 8]


def inverse(M):
    return next(N for N in GL if mm(M, N) == I3)


def transpose(M):
    return tuple(tuple(M[c][r] for c in range(3)) for r in range(3))


def closure(gens):
    seen, frontier = {I3}, [I3]
    while frontier:
        nf = []
        for x in frontier:
            for g in gens:
                y = mm(g, x)
                if y not in seen:
                    seen.add(y)
                    nf.append(y)
        frontier = nf
    return seen


gens = next((a, b) for a in GL for b in GL if len(closure((a, b))) == 168)
print(f"|GL(3,2)| = {len(GL)} · generators found")


def analyse(name, act):
    H0 = [v for v in V if all(act(g, v) == v for g in GL)]
    Z1 = []
    for fa, fb in itertools.product(V, repeat=2):
        f = {I3: (0, 0, 0)}
        frontier, ok = [I3], True
        while frontier and ok:
            nf = []
            for x in frontier:
                for g, fg in zip(gens, (fa, fb)):
                    y = mm(g, x)                       # f(g x) = f(g) + g.f(x)
                    val = add(fg, act(g, f[x]))
                    if y in f:
                        if f[y] != val:
                            ok = False
                            break
                    else:
                        f[y] = val
                        nf.append(y)
                if not ok:
                    break
            frontier = nf
        if ok:
            ok = all(f[mm(g, h)] == add(f[g], act(g, f[h])) for g in GL for h in GL)
        if ok:
            Z1.append(tuple(f[g] for g in GL))
    B1 = {tuple(add(act(g, m), m) for g in GL) for m in V}
    h1 = len(Z1) // len(B1)
    print(f"-- {name} module --  H^0: {len(H0) - 1} nonzero fixed vectors · |Z^1| = {len(Z1)} · "
          f"|B^1| = {len(B1)} · |H^1| = {h1}")
    return len(H0) == 1 and len(Z1) == 16 and len(B1) == 8 and h1 == 2


ok_nat = analyse("natural", lambda g, v: mv(g, v))
ok_dual = analyse("dual", lambda g, v: mv(transpose(inverse(g)), v))
print(f"VERDICT: {'PASS' if ok_nat and ok_dual else 'FAIL'}")
