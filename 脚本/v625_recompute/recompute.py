"""v625 recompute arm: claims 1-9, recomputed from the mathematical statements only."""
import itertools, random, sys
from math import gcd, prod
from linalg import (snf_diag, sizes_mod_k, coker_mod_k, rank_mod_p, kernel_mod_p,
                    rref_mod_p, matmul, transpose)

out = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)

# ---------- 0. self-test of SNF against sympy (sympy used only as a cross-check oracle) ----------
from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form
random.seed(1)
bad = 0
for _ in range(300):
    m, n = random.randint(1, 5), random.randint(1, 5)
    A = [[random.randint(-6, 6) for _ in range(n)] for _ in range(m)]
    mine = snf_diag(A)
    S = smith_normal_form(Matrix(A), domain=ZZ)
    ref = [abs(S[i, i]) for i in range(min(m, n))]
    if sorted(mine, key=lambda x: (x == 0, x)) != sorted(ref, key=lambda x: (x == 0, x)):
        bad += 1
say("## 0 SNF self-test vs sympy: 300 random matrices, mismatches =", bad)

def perm_matrix(g):
    n = len(g)
    P = [[0] * n for _ in range(n)]
    for x in range(n):
        P[g[x]][x] = 1  # e_x -> e_{g(x)}
    return P

def I(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]

def sub(A, B):
    return [[a - b for a, b in zip(r, s)] for r, s in zip(A, B)]

def add(A, B):
    return [[a + b for a, b in zip(r, s)] for r, s in zip(A, B)]

def is_zero_mod(A, k):
    return all(x % k == 0 for r in A for x in r) if k else all(x == 0 for r in A for x in r)

def cycles(g):
    seen, cs = set(), []
    for x in range(len(g)):
        if x not in seen:
            c, y = [], x
            while y not in seen:
                seen.add(y); c.append(y); y = g[y]
            cs.append(c)
    return cs

def transitive(g):
    return len(cycles(g)) == 1

# ---------- 1 ----------
say("\n## 1 N = g - id, n=1..6, R in {Z, F2, F3, F5, Z/4}")
rings = [("Z", 0), ("F2", 2), ("F3", 3), ("F5", 5), ("Z/4", 4)]
total = 0
hits = {name: [] for name, _ in rings}
for n in range(1, 7):
    for g in itertools.permutations(range(n)):
        total += 1
        N = sub(perm_matrix(g), I(n))
        N2 = matmul(N, N)
        for name, k in rings:
            if not is_zero_mod(N, k) and is_zero_mod(N2, k):
                hits[name].append(g)
say("bijections:", total)
for name, _ in rings:
    say(f"  R={name}: #(N!=0, N^2=0) = {len(hits[name])}")
# closed-form prediction: N^2=0 & N!=0  <=> g non-identity involution and 2=0 in R
pred = [g for n in range(1, 7) for g in itertools.permutations(range(n))
        if any(g[x] != x for x in range(n)) and all(g[g[x]] == x for x in range(n))]
say("  closed form (non-id involutions, only where 2=0):", len(pred), " equal to F2 hit set:", set(pred) == set(hits["F2"]))
# ker = im over F2 via rank (rank-nullity): |ker|=|im| <=> n - rk = rk
kerim = []
for g in hits["F2"]:
    n = len(g)
    N = sub(perm_matrix(g), I(n))
    rk = rank_mod_p(N, 2)
    # also via SNF sizes over Z/2 as second route
    kz, iz = sizes_mod_k(N, 2)
    assert (n - rk == rk) == (kz == iz)
    if n - rk == rk:
        kerim.append(g)
by_n = {}
for g in kerim:
    by_n[len(g)] = by_n.get(len(g), 0) + 1
fpf = [g for g in hits["F2"] if all(g[x] != x for x in range(len(g)))]
say("  ker=im over F2:", len(kerim), "by n:", by_n, " == fixed-point-free set:", set(kerim) == set(fpf))
say("  ... and transitive:", [g for g in kerim if transitive(g)])

# ---------- 2 ----------
say("\n## 2 n-cycles, (N, T=1+g+..+g^{n-1}) exact at both positions")
res2 = {}
for n in range(2, 6):
    ncyc = [g for g in itertools.permutations(range(n)) if transitive(g)]
    for name, k in [("F2", 2), ("F3", 3), ("F5", 5), ("Z/4", 4)]:
        ok = 0
        for g in ncyc:
            P = perm_matrix(g)
            N = sub(P, I(n))
            T = I(n)
            Pk = I(n)
            for _ in range(n - 1):
                Pk = matmul(Pk, P)
                T = add(T, Pk)
            assert is_zero_mod(matmul(N, T), k) and is_zero_mod(matmul(T, N), k)
            kN, iN = sizes_mod_k(N, k)
            kT, iT = sizes_mod_k(T, k)
            if kN == iT and kT == iN:  # inclusions im T<=ker N, im N<=ker T hold since NT=TN=0
                ok += 1
        res2[(n, name)] = (ok, len(ncyc))
for key, v in res2.items():
    say(f"  n={key[0]} R={key[1]}: exact for {v[0]}/{v[1]} n-cycles")

# ---------- 3 ----------
say("\n## 3 independence examples")
def ker_in_im_field(N, p):
    K = kernel_mod_p(N, p)
    if not K:
        return True
    rI = rank_mod_p(transpose(N), p)  # rank of column space
    cols = transpose(N) + K           # rows = columns of N plus kernel vectors
    return rank_mod_p(cols, p) == rI
for label, g, p in [("3-cycle/F3", (1, 2, 0), 3), ("4-cycle/F2", (1, 2, 3, 0), 2)]:
    N = sub(perm_matrix(g), I(len(g)))
    N2 = matmul(N, N)
    say(f"  {label}: ker<=im {ker_in_im_field(N, p)}, N^2!=0 {not is_zero_mod(N2, p)}, dim ker {len(kernel_mod_p(N,p))}, rank {rank_mod_p(N,p)}")
g = (1, 0, 3, 2)
N = sub(perm_matrix(g), I(4))
say(f"  (12)(34)/F2: N^2=0 {is_zero_mod(matmul(N,N),2)}, dim ker {len(kernel_mod_p(N,2))}, rank {rank_mod_p(N,2)}, ker<=im {ker_in_im_field(N,2)}, transitive {transitive(g)}")
say(f"  single point: N = {sub(perm_matrix((0,)), I(1))}")

# ---------- 4 ----------
say("\n## 4 two points over F2: Nh + hN = id, solved as a linear system in 4 unknowns")
S = [[0, 1], [1, 0]]
N = add(S, I(2))  # over F2, sigma - id = sigma + id
# unknown h = [[a,b],[c,d]] -> vector (a,b,c,d); build 4x4 coefficient matrix L with L vec(h) = vec(Nh+hN)
L = []
for i in range(2):
    for j in range(2):
        row = []
        for (p_, q_) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            E = [[int((r, s) == (p_, q_)) for s in range(2)] for r in range(2)]
            V = add(matmul(N, E), matmul(E, N))
            row.append(V[i][j] % 2)
        L.append(row)
rhs = [1, 0, 0, 1]
rkL = rank_mod_p(L, 2)
rkAug = rank_mod_p([r + [b] for r, b in zip(L, rhs)], 2)
say(f"  rank L = {rkL}, rank [L|b] = {rkAug}  => #solutions = {2**(4-rkL) if rkL==rkAug else 0}")
# particular solution + kernel
M, piv = rref_mod_p([r + [b] for r, b in zip(L, rhs)], 2)
part = [0] * 4
for row, c in enumerate(piv):
    part[c] = M[row][4]
K = kernel_mod_p(L, 2)
sols = []
for coeffs in itertools.product(range(2), repeat=len(K)):
    v = part[:]
    for cf, kv in zip(coeffs, K):
        v = [(a + cf * b) % 2 for a, b in zip(v, kv)]
    sols.append([[v[0], v[1]], [v[2], v[3]]])
for h in sols:
    lhs = [[x % 2 for x in r] for r in add(h, matmul(matmul(S, h), S))]
    nil = is_zero_mod(matmul(h, h), 2)
    det = (h[0][0] * h[1][1] - h[0][1] * h[1][0]) % 2
    comm = is_zero_mod(sub(matmul(h, S), matmul(S, h)), 2)
    say(f"  h={h}: h+s h s = {lhs} (==sigma {lhs==S}), h^2=0 {nil}, det {det}, commutes {comm}")

# ---------- 5 ----------
say("\n## 5 finite unital rings, r!=0, r^2=0, ker=im for L_r and R_r")
# Structure argument (see report): additive Z/n => R = Z/n; additive (Z/p)^2 => R = F_p[y]/(y^2 - b y - a).
# Numerics: (i) Z/n, n=1..7,9 directly; (ii) all F_p[y]/(y^2-by-a); (iii) cross-check (ii) by enumerating
# ALL bilinear structure constants on (Z/p)^2 (p=2,3) with associativity + two-sided unit, not assuming commutativity.
def analyse(elems, add_, mul, zero, one):
    sols = []
    for r in elems:
        if r == zero or mul(r, r) != zero:
            continue
        kerL = {x for x in elems if mul(r, x) == zero}
        imL = {mul(r, x) for x in elems}
        kerR = {x for x in elems if mul(x, r) == zero}
        imR = {mul(x, r) for x in elems}
        if kerL == imL and kerR == imR:
            u = add_(one, r); o = 1; z = u
            while z != one:
                z = mul(z, u); o += 1
            sols.append((r, o))
    units = sum(1 for x in elems if any(mul(x, y) == one and mul(y, x) == one for y in elems))
    idem = sum(1 for x in elems if mul(x, x) == x)
    nilp = 0
    for x in elems:
        z = x
        for _ in range(len(elems)):
            z = mul(z, x)
        if z == zero:
            nilp += 1
    return sols, (units, idem, nilp)

for n in [1, 2, 3, 4, 5, 6, 7, 9]:
    el = list(range(n))
    sols, inv = analyse(el, lambda a, b: (a + b) % n, lambda a, b: (a * b) % n, 0, 1 % n)
    if sols:
        say(f"  Z/{n}: solutions (r, ord(1+r)) = {sols}; (units, idempotents, nilpotents) = {inv}")
    else:
        say(f"  Z/{n}: no solution")

# cross-check: every bilinear multiplication on cyclic Z/n is x*y = c*x*y (c = 1*1 in generator terms)
for n in [1, 2, 3, 4, 5, 6, 7, 9]:
    el = list(range(n)); summary = set()
    for c in range(n):
        mu = lambda a, b, c=c: (c * a * b) % n
        ones = [e for e in el if all(mu(e, x) == x and mu(x, e) == x for x in el)]
        if not ones:
            continue
        sols, inv = analyse(el, lambda a, b: (a + b) % n, mu, 0, ones[0])
        summary.add((c, len(sols), inv, tuple(sorted(set(o for _, o in sols)))))
    say(f"  brute force cyclic Z/{n}: unital structures (c, #sols, inv, ord(1+r)) = {sorted(summary)}")

def poly_ring(p, a, b):
    el = [(x, y) for x in range(p) for y in range(p)]  # x + y*Y
    def ad(u, v): return ((u[0] + v[0]) % p, (u[1] + v[1]) % p)
    def mu(u, v):
        c0 = u[0] * v[0]; c1 = u[0] * v[1] + u[1] * v[0]; c2 = u[1] * v[1]
        return ((c0 + c2 * a) % p, (c1 + c2 * b) % p)
    return el, ad, mu, (0, 0), (1 % p, 0)

for p in [2, 3]:
    for a in range(p):
        for b in range(p):
            el, ad, mu, z, o = poly_ring(p, a, b)
            sols, inv = analyse(el, ad, mu, z, o)
            disc = (b * b + 4 * a) % p
            # type of y^2 - b y - a
            roots = [t for t in range(p) if (t * t - b * t - a) % p == 0]
            typ = "double root" if len(roots) == 1 else ("split" if len(roots) == 2 else "irreducible")
            line = f"  F{p}[y]/(y^2-{b}y-{a}) [{typ}]: inv={inv}, sols={sols}"
            if sols:
                # explicit isomorphism to F_p[x]/(x^2): x -> r for any solution r; check bijective ring hom
                r = sols[0][0]
                el0, ad0, mu0, z0, o0 = poly_ring(p, 0, 0)
                def phi(u, r=r, ad=ad, mu=mu, o=o):
                    s = (0, 0)
                    for _ in range(u[0]): s = ad(s, o)
                    for _ in range(u[1]): s = ad(s, r)
                    return s
                img = {phi(u) for u in el0}
                hom = all(phi(ad0(u, v)) == ad(phi(u), phi(v)) and phi(mu0(u, v)) == mu(phi(u), phi(v))
                          for u in el0 for v in el0) and phi(o0) == o
                line += f"; iso F{p}[x]/(x^2)->this via x->{r}: {hom and len(img)==len(el)}"
            say(line)

# brute force over all structure constants (non-commutative allowed)
for p in [2, 3]:
    el = [(x, y) for x in range(p) for y in range(p)]
    basis = [(1, 0), (0, 1)]
    found = []
    nrings = 0
    for consts in itertools.product(el, repeat=4):  # e_i e_j = consts[2i+j]
        C = {(i, j): consts[2 * i + j] for i in range(2) for j in range(2)}
        def mu(u, v, C=C):
            s0 = s1 = 0
            for i in range(2):
                for j in range(2):
                    c = u[i] * v[j]
                    s0 += c * C[(i, j)][0]; s1 += c * C[(i, j)][1]
            return (s0 % p, s1 % p)
        # associativity on basis suffices (bilinear)
        if any(mu(mu(x, y), z) != mu(x, mu(y, z)) for x in basis for y in basis for z in basis):
            continue
        ones = [e for e in el if all(mu(e, x) == x and mu(x, e) == x for x in basis)]
        if not ones:
            continue
        nrings += 1
        one = ones[0]
        ad = lambda u, v: ((u[0] + v[0]) % p, (u[1] + v[1]) % p)
        sols, inv = analyse(el, ad, mu, (0, 0), one)
        commutative = all(mu(x, y) == mu(y, x) for x in basis for y in basis)
        if sols:
            # isomorphic to F_p[x]/(x^2)?  pick r with r^2=0, r not in F_p*1; check {1, r} basis -> hom
            r = sols[0][0]
            det = (one[0] * r[1] - one[1] * r[0]) % p
            iso = det != 0  # {1,r} basis with r^2=0 => R = F_p[r] with r^2 = 0 => F_p[x]/(x^2)
            found.append((consts, commutative, inv, tuple(o for _, o in sols), iso))
    say(f"  brute force (Z/{p})^2: unital associative structures = {nrings}; with a solution = {len(found)}; "
        f"all commutative: {all(f[1] for f in found)}; invariants: {sorted(set(f[2] for f in found))}; "
        f"ord(1+r): {sorted(set(o for f in found for o in f[3]))}; all iso to F{p}[x]/(x^2): {all(f[4] for f in found)}")

# ---------- 6 ----------
say("\n## 6 twisted circle, m vertices/edges, holonomy s on edge j")
def boundary(m, j, s):
    D = [[0] * m for _ in range(m)]  # D[vertex][edge]
    for i in range(m):
        t = s if i == j else 1
        D[(i + 1) % m][i] += t
        D[i][i] -= 1
    return D
table6 = {}
for m in range(1, 5):
    for j in range(m):
        for s in (1, -1):
            D = boundary(m, j, s)
            dz = snf_diag(D)
            # over Z: H0 = coker, H1 = ker (rank = m - #nonzero)
            H0Z = sorted([x for x in dz if x != 1])
            H1Z = m - sum(1 for x in dz if x != 0)
            for k in (2, 3, 4, 5, 8, 9):
                kerk, imk = sizes_mod_k(D, k)
                H0 = k ** m // imk
                H1 = kerk
                table6.setdefault((s, k), set()).add((H0, H1))
            table6.setdefault((s, "Z"), set()).add((tuple(H0Z), H1Z))
for key in sorted(table6, key=lambda t: (t[0], str(t[1]))):
    say(f"  s={key[0]:+d} R={'Z/'+str(key[1]) if key[1]!='Z' else 'Z'}: (|H0|,|H1|) over all m,j = {table6[key]}"
        + ("" if key[1] == "Z" else f"; predicted {(key[1],key[1]) if key[0]==1 else (gcd(2,key[1]),gcd(2,key[1]))}"))
say("  (Z rows: H0 listed as nontrivial invariant factors (0 = free Z summand), H1 as free rank)")

# ---------- 7 ----------
say("\n## 7 R[S^0] = im(s+1) (+) im(s-1)  <=>  2 unit, R=Z/k")
for k in (2, 3, 4, 5, 8, 9):
    # im(s+1) = {(t,t)}, im(s-1) = {(t,-t)} -- param maps are injective; joint map (t,u)->(t+u,t-u)
    J = [[1, 1], [1, -1]]
    kerJ, imJ = sizes_mod_k(J, k)
    # intersection: (t,t)=(u,-u) <=> kernel of (t,u)->(t-u, t+u) ... equals kerJ (same matrix up to sign)
    # direct check of intersection size via SNF of the 4x2 stacked condition is the same object; also brute small check
    A = {((t) % k, (t) % k) for t in range(k)}
    B = {((t) % k, (-t) % k) for t in range(k)}
    # (images computed by the definition sigma+-1 applied to all of R^2, as a sanity check)
    A2 = {((x + y) % k, (x + y) % k) for x in range(k) for y in range(k)}
    B2 = {((y - x) % k, (x - y) % k) for x in range(k) for y in range(k)}
    assert A == A2 and B == B2
    inter = len(A & B)
    summ = len({((a[0] + b[0]) % k, (a[1] + b[1]) % k) for a in A for b in B})
    say(f"  k={k}: SNF |ker J|={kerJ}, |im J|={imJ} | sets: |im+ cap im-|={inter}, |im+ + im-|={summ} of {k*k}; "
        f"direct sum={inter==1 and summ==k*k}; 2 unit={gcd(2,k)==1}")

# ---------- 8 ----------
say("\n## 8 Tate cohomology of C2, H^0 = M^G/NM, H^-1 = ker N / (s-1)M")
for k in range(2, 13):
    # trivial module R: s=1, N = 2, s-1 = 0
    H0 = sizes_mod_k([[0]], k)[0] // sizes_mod_k([[2]], k)[1]
    Hm1 = sizes_mod_k([[2]], k)[0] // sizes_mod_k([[0]], k)[1]
    # free module R[C2]
    Sg = [[0, 1], [1, 0]]
    Np = add(Sg, I(2)); Nm = sub(Sg, I(2))
    F0 = sizes_mod_k(Nm, k)[0] // sizes_mod_k(Np, k)[1]
    Fm1 = sizes_mod_k(Np, k)[0] // sizes_mod_k(Nm, k)[1]
    say(f"  k={k}: trivial |H^0|={H0} (|R/2R|={gcd(2,k)}), |H^-1|={Hm1}; H^0=0 <=> 2 unit: {(H0==1)==(gcd(2,k)==1)} | free: |H^0|={F0}, |H^-1|={Fm1}")

# ---------- 9 ----------
say("\n## 9 O_h on the four body diagonals")
def det3(M):
    return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
def sgn(perm):
    s = 1
    for c in cycles(perm):
        if len(c) % 2 == 0:
            s = -s
    return s
G = []
for pm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        M = [[0] * 3 for _ in range(3)]
        for i in range(3):
            M[i][pm[i]] = signs[i]
        G.append(M)
say("  |O_h| =", len(G))
def apply(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) for i in range(3))
def run(D, label):
    uniform = 0; relok = 0; info = []
    for M in G:
        pi, eps = [], []
        for v in D:
            w = apply(M, v)
            for t, u in enumerate(D):
                if w == u: pi.append(t); eps.append(1); break
                if w == tuple(-x for x in u): pi.append(t); eps.append(-1); break
        uni = len(set(eps)) == 1
        uniform += uni
        if uni and det3(M) == eps[0] * sgn(pi):
            relok += 1
        info.append((M, tuple(pi), tuple(eps)))
    say(f"  [{label}] eps uniform on all 4 diagonals: {uniform}/48; det = eps*sgn(pi): {relok}/48")
    return info
tet = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
info = run(tet, "tetrahedron directions")
run([tuple(-x for x in v) for v in tet], "the other tetrahedron -T")
run([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (1, 1, -1)], "NON-tetrahedron directions (control)")
# octants = sign vectors; stabiliser of {v,-v}
for v in tet:
    mv = tuple(-x for x in v)
    stab = [M for M in G if {apply(M, v), apply(M, mv)} == {v, mv}]
    swap_eps = []
    for M in stab:
        _, pi, eps = next(t for t in info if t[0] is M)
        swap = apply(M, v) == mv
        swap_eps.append(swap == (eps[0] == -1))
    say(f"  octant pair {{{v},{mv}}}: |stab| = {len(stab)}, (exchange <=> eps=-1) holds for {sum(swap_eps)}/{len(stab)}")

with open("results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
