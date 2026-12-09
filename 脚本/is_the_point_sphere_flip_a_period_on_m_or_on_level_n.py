# one-off: test "point<->sphere period" on two candidates
# A (2-side): step = m (one more S0-join); object = diameter space RP^{m-1} over Z[1/2]
#   rank vector via cellular chain d_k = 1 + (-1)^k on RP^n (standard), n = m-1
# B (7-side): step = N (modular level); object = X(N) = H*/Gamma(N); genus formula
from fractions import Fraction as F
from math import gcd

def rp_rational_betti(n):
    # cells e_0..e_n, d_k: C_k -> C_{k-1} is multiplication by 1+(-1)^k (0 or 2); over Z[1/2] 2 is a unit
    rk = []
    for k in range(n + 1):
        dk = 0 if k == 0 else (1 + (-1) ** k)           # outgoing
        dk1 = (1 + (-1) ** (k + 1)) if k < n else 0      # incoming from C_{k+1}
        ker = 1 if dk == 0 else 0
        im = 1 if dk1 != 0 else 0
        rk.append(ker - im)
    return rk

print("A: diameter space RP^{m-1} over Z[1/2]")
for m in range(2, 10):
    b = rp_rational_betti(m - 1)
    shape = "sphere" if b[-1] == 1 and m - 1 > 0 else "point"
    print(f"  m={m}: betti={b} -> {shape}")

def primes_of(n):
    ps, p = [], 2
    while p * p <= n:
        if n % p == 0:
            ps.append(p)
            while n % p == 0:
                n //= p
        p += 1
    if n > 1:
        ps.append(n)
    return ps

def psl2_order(N):  # |PSL(2, Z/N)| = index mu_N of Gamma(N)/{+-1} in PSL(2,Z), N>=3; N=2 -> 6
    if N == 1: return 1
    if N == 2: return 6
    mu = F(N ** 3, 2)
    for p in primes_of(N):
        mu *= (1 - F(1, p * p))
    return int(mu)

def genus_X(N):
    if N <= 2: return 0
    mu = psl2_order(N)
    g = 1 + F(mu * (N - 6), 12 * N)
    assert g.denominator == 1
    return int(g)

print("A over Z/2^k: |H_j(RP^{m-1}; Z/2^k)| per degree (which coefficients see the period?)")
def rp_mod_sizes(n, M):
    out = []
    for j in range(n + 1):
        c_out = 0 if j == 0 else (1 + (-1) ** j)
        c_in = (1 + (-1) ** (j + 1)) if j < n else 0
        ker = gcd(c_out, M)            # |ker(x c) on Z/M|  (gcd(0,M)=M)
        im = M // gcd(c_in, M)         # |im(x c) on Z/M|
        out.append(ker // im)
    return out
for M in (2, 4, 8, 16):
    row = []
    for m in range(2, 8):
        s = rp_mod_sizes(m - 1, M)
        row.append(f"m{m}:{s}")
    print(f"  Z/{M}: " + "  ".join(row))

print("B: modular curve X(N)")
for N in range(1, 14):
    g = genus_X(N)
    shape = "sphere" if g == 0 else ("torus" if g == 1 else f"genus {g}")
    print(f"  N={N}: |PSL(2,Z/N)|={psl2_order(N)} genus={g} -> {shape}")

def gl_order(m, q=2):
    o = 1
    for i in range(m):
        o *= (q ** m - q ** i)
    return o

print("bridge: N = 2^m - 1 = |P^{m-1}(F2)|; compare |GL(m,2)| with |PSL(2,N)| (N prime)")
for m in range(2, 8):
    N = 2 ** m - 1
    prime = primes_of(N) == [N]
    print(f"  m={m}: N={N} prime={prime} |GL(m,2)|={gl_order(m)} |PSL(2,N)|={psl2_order(N) if prime else '-'} equal={prime and gl_order(m) == psl2_order(N)}")
