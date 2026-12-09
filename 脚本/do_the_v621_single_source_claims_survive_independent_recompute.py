# Independent recompute of 8 claims (v621). No import of original scripts.
import sympy as sp
from sympy import sqrt, I, cos, sin, pi, acos, log, cosh, simplify, nsimplify, Rational, isprime, legendre_symbol

out = []
def rep(tag, ok, detail=""):
    out.append(f"[{'PASS' if ok else 'FAIL'}] {tag} :: {detail}")

# ---------- O = Z[d], d^2 = -2 ; element (a,b) = a + b d ----------
def mul(x, y):
    a, b = x; c, e = y
    return (a*c - 2*b*e, a*e + b*c)
def sub(x, y): return (x[0]-y[0], x[1]-y[1])
def sigma(x): return (x[0], -x[1])
def dval(x):
    """d-adic valuation; (a+bd)/d = b - (a/2) d ; divisible iff a even"""
    if x == (0, 0): return 10**9
    v = 0
    while x[0] % 2 == 0:
        a, b = x
        x = (b, -a//2)
        v += 1
    return v
def dpow(j):
    r = (1, 0)
    for _ in range(j): r = mul(r, (0, 1))
    return r

R = range(-12, 13)
elems = [(a, b) for a in R for b in R]
# claim 1a: sigma identity on O/d^k  <=> min_x v(sigma(x)-x) >= k
minv = min(dval(sub(sigma(x), x)) for x in elems if sub(sigma(x), x) != (0, 0))
ks_identity = [k for k in range(0, 9) if all(dval(sub(sigma(x), x)) >= k for x in elems)]
rep("1a sigma=id on O/d^k iff k<=3", ks_identity == [0, 1, 2, 3], f"k in 0..8 with identity: {ks_identity}; min v(sigma x - x)={minv}")
# claim 1b: (sigma-1)(d^j O) subset d^{j+2} O, j=0..5 ; induced zero on d^jO/d^{j+1}O
res1b = []
for j in range(6):
    dj = dpow(j)
    vals = [dval(sub(sigma(mul(dj, y)), mul(dj, y))) for y in elems if sub(sigma(mul(dj, y)), mul(dj, y)) != (0, 0)]
    res1b.append((j, min(vals)))
ok1b = all(m >= j+2 for j, m in res1b)
rep("1b (sigma-1) d^jO -> d^{j+2}O, j=0..5", ok1b, f"(j, min valuation of image) = {res1b}  [image exact level: j even -> j+3, j odd -> j+2]")
rep("1c induced zero on d^jO/d^{j+1}O", ok1b, "follows: image in d^{j+2} subset d^{j+1}")
# well-definedness: sigma preserves d^k O
rep("1d sigma preserves d^kO", all(dval(sigma(mul(dpow(k), y))) >= k for k in range(7) for y in elems), "")

# ---------- claim 2: mod 2 ----------
pi_ = (1, 1)
def mod2(x): return (x[0] % 2, x[1] % 2)
pi2 = mul(pi_, pi_)
rep("2a pi^2 == 1 mod 2", mod2(pi2) == (1, 0), f"pi^2 = {pi2}")
# basis {1, pi}: 1*pi = pi ; pi*pi = pi^2 == 1
rep("2b mult by pi swaps {1,pi} mod 2", mod2(mul((1, 0), pi_)) == mod2(pi_) and mod2(mul(pi_, pi_)) == (1, 0), "")
rep("2c sigma = id on O/2", all(mod2(sigma(x)) == mod2(x) for x in elems), "")

# ---------- claim 3 ----------
f = lambda t: (1 + t)/(1 - t)
r2 = 3 + 2*sqrt(2)
A3 = Rational(1, 3) - I*2*sqrt(2)/3
thA = acos(Rational(1, 3))
z = lambda e: sp.simplify(sp.nsimplify(sp.expand(sp.radsimp(e))))
c3a = sp.simplify(sp.radsimp(f(1/sqrt(2)) - r2)) == 0
c3b1 = sp.simplify(sp.radsimp(f(I/sqrt(2)) - 1/A3)) == 0
c3b2 = sp.simplify(sp.expand_complex(sp.exp(I*thA)) - sp.radsimp(1/A3)) == 0
c3c = sp.simplify(sp.radsimp(f(I*sqrt(2)) + A3)) == 0
c3d = sp.simplify(1/cos(thA) + sp.tan(thA) - r2) == 0
c3e = sp.simplify(cos(thA)*sp.cosh(log(r2)).rewrite(sp.exp) - 1) == 0
sols = []
for d in range(1, 201):
    for dp in range(1, 201):
        if dp + 1 != 0 and (dp - 1)*d == (dp + 1):  # 1/d = (d'-1)/(d'+1)
            sols.append((d, dp))
rep("3a r2 = f(1/sqrt2)", c3a, sp.radsimp(f(1/sqrt(2))))
rep("3b f(i/sqrt2) = 1/A3 = e^{i thA}", c3b1 and c3b2, f"f(i/sqrt2)={sp.radsimp(f(I/sqrt(2)))}")
rep("3c f(i sqrt2) = -A3", c3c, sp.radsimp(f(I*sqrt(2))))
rep("3d sec+tan = r2", c3d, "")
rep("3e cos*cosh(log r2)=1", c3e, f"cosh(log r2)={sp.simplify(sp.cosh(log(r2)).rewrite(sp.exp))}")
rep("3f solutions (d,d') <=200", sols == [(2, 3), (3, 2)], f"{sols}")

# ---------- claim 4: Fp2 = Fp(s), s^2 = -2 ----------
def fmul(x, y, p):
    a, b = x; c, e = y
    return ((a*c - 2*b*e) % p, (a*e + b*c) % p)
def fpow(x, n, p):
    r = (1, 0)
    while n:
        if n & 1: r = fmul(r, x, p)
        x = fmul(x, x, p); n >>= 1
    return r
def order_in_norm1(x, p):
    n = p + 1
    fac = sp.factorint(n)
    o = n
    for q in fac:
        while o % q == 0 and fpow(x, o // q, p) == (1, 0):
            o //= q
    return o
def u_of(p):
    i3 = pow(3, -1, p)
    return ((-1*i3) % p, (2*i3) % p)        # u = (-1 + 2s)/3
def A3_of(p):
    i3 = pow(3, -1, p)
    return ((1*i3) % p, (-2*i3) % p)        # A3 = (1 - 2s)/3
def norm(x, p): return (x[0]*x[0] + 2*x[1]*x[1]) % p

mers = [3, 5, 7, 13, 17, 19, 31, 61]
for k in mers:
    p = 2**k - 1
    inert = isprime(p) and legendre_symbol(-2 % p, p) == -1
    u = u_of(p); a3 = A3_of(p)
    nu, na = norm(u, p), norm(a3, p)
    ou, oa = order_in_norm1(u, p), order_in_norm1(a3, p)
    # cube root of A3 in norm-one group: map x->x^3 bijective iff gcd(3,p+1)=1
    g = sp.gcd(3, p + 1)
    e = pow(3, -1, p + 1)
    A = fpow(a3, e, p)
    okA = fpow(A, 3, p) == a3 and norm(A, p) == 1
    oA = order_in_norm1(A, p)
    uniq = (g == 1)
    brute = ""
    if p <= 8191:
        # brute: enumerate norm-one group as powers of a3 (generator) and count cube roots
        cnt = 0; x = (1, 0)
        for _ in range(p + 1):
            if fpow(x, 3, p) == a3: cnt += 1
            x = fmul(x, a3, p)
        brute = f" brute#cuberoots={cnt}"
        uniq = uniq and cnt == 1
    ok = inert and nu == 1 and na == 1 and ou == p + 1 and oa == p + 1 and okA and uniq and oA == p + 1
    extra = ""
    if p == 7:
        extra = f" ; p=7 ord(A3)={oa} primitive8th={oa == 8}"
    rep(f"4 Mersenne k={k} p={p}", ok, f"inert={inert} N(u)={nu} ord(u)={ou} ord(A3)={oa} gcd(3,p+1)={g} A^3==A3:{okA} ord(A)={oA}{brute}{extra}")

# contrast
rows = []
mset = {2**k - 1 for k in range(2, 12)}
for p in sp.primerange(5, 400):
    if p % 8 not in (5, 7) or p in mset: continue
    u = u_of(p)
    half = fpow(u, (p + 1)//2, p)
    halfv = 1 if half == (1, 0) else (-1 if half == (p - 1, 0) else None)
    leg = legendre_symbol(3, p)
    o = order_in_norm1(u, p)
    gen = (o == p + 1)
    rows.append((p, p % 8, halfv, leg, halfv == leg, gen, (gen == (leg == -1)), o))
nA = len(rows)
nhalf = sum(r[4] for r in rows)
niff = sum(r[6] for r in rows)
ngen = sum(r[5] for r in rows)
nleg_m1 = sum(1 for r in rows if r[3] == -1)
rep("4c contrast u^{(p+1)/2}=(3/p)", nhalf == nA, f"{nhalf}/{nA}")
rep("4d contrast gen <=> (3/p)=-1 all", niff == nA, f"{niff}/{nA} hold; #gen={ngen} #(3/p)=-1:{nleg_m1}")
out.append("   contrast rows (p, p%8, u^{(p+1)/2}, (3/p), eq, gen, iff, ord u):")
for r in rows:
    out.append("   " + str(r))
fails = [r for r in rows if not r[6]]
out.append(f"   iff-failures: {[(r[0], r[7], r[0]+1) for r in fails]}")

# ---------- claim 5 ----------
N = 200
def reps(d, N):
    import itertools
    m = int(N**0.5) + 1
    vals = set()
    for t in itertools.product(range(0, m + 1), repeat=d):
        s = sum(x*x for x in t)
        if s <= N: vals.add(s)
    return vals
for d, (cnt, first) in {1: (186, 2), 2: (121, 3), 3: (32, 7), 4: (0, None)}.items():
    miss = [n for n in range(1, N + 1) if n not in reps(d, N)]
    ok = len(miss) == cnt and (miss[0] if miss else None) == first
    det = f"#miss={len(miss)} first={miss[0] if miss else None}"
    if d == 3:
        form = sorted(n for n in range(1, N + 1) if any(n == 4**a*(8*b + 7) for a in range(5) for b in range(30)))
        ok = ok and form == miss
        det += f" miss==4^a(8b+7): {form == miss}"
    rep(f"5 d={d}", ok, det)
def forms(fs, M):
    vals = set()
    for a in range(-20, 21):
        for b in range(-20, 21):
            for F in fs:
                v = F(a, b)
                if 0 < v <= M: vals.add(v)
    return vals
F1 = lambda a, b: a*a + b*b
F2 = lambda a, b: a*a + 2*b*b
F3 = lambda a, b: a*a + a*b + b*b
F3b = lambda a, b: 2*(a*a + a*b + b*b)
miss3 = [n for n in range(1, 61) if n not in forms([F1, F2, F3], 60)]
rep("5e three forms miss <=60", miss3 == [14, 15, 23, 30, 35, 42, 46, 47, 55, 56, 60], f"{miss3}")
miss3b = [n for n in range(1, 61) if n not in forms([F1, F2, F3b], 60)]
out.append(f"   5f with 2(a^2+ab+b^2): miss <=60 = {miss3b} (count {len(miss3b)})")

# ---------- claim 6 ----------
def splits(D, p):  # x^2 - D mod p has 2 distinct roots
    return sum(1 for x in range(p) if (x*x - D) % p == 0) == 2
for name, D, cls, smallest in [("Q(sqrt-2)", -2, {1, 3}, 3), ("Q(i)", -1, {1, 5}, 5), ("Q(sqrt2)", 2, {1, 7}, 7)]:
    ps = [p for p in sp.primerange(3, 2000) if splits(D, p)]
    ok = ps[0] == smallest and all((p % 8 in cls) == splits(D, p) for p in sp.primerange(3, 2000))
    rep(f"6 {name}", ok, f"smallest split={ps[0]} (odd p<2000; p=2 ramified: {not splits(D,2)})")

# ---------- claim 7 ----------
def F(n, j): return (cos(2*pi/n) + cos(pi/j)**2)/sin(pi/j)**2
hits = []
for j in range(2, 51):
    v = sp.N(Rational(1, j) + F(3, j), 50)
    if abs(v) < sp.Float("1e-40"):
        hits.append(j)
exact = [sp.simplify(Rational(1, j) + F(3, j)) == 0 for j in (2, 3)]
rep("7 1/j=-F(3,j) j in 2..50", hits == [2, 3] and all(exact), f"hits={hits} exact check j=2,3: {exact}")

# ---------- claim 8 ----------
rep("8 N(3+sqrt2)=7 ; 3^2=2 mod 7", (3*3 - 2*1*1) == 7 and (9 % 7) == 2, "N(a+b sqrt2)=a^2-2b^2")

with open(__file__.replace("recompute.py", "recompute_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print("\n".join(out))
