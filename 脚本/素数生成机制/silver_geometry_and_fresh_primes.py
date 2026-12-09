"""Two pre-registered arms. One-off; output consumed in-session.
P3 (arithmetic, fresh primes 67..113): on the body diagonal (j,j,j) at level L (f<=2), extra==4 occurs
   iff ord(z0) | L or ord(-z0) | L, z0 = 3+2sqrt2.  Tested both directions on every L<=60 with f<=2, p not| L.
P4 (geometry): flat-band projector kernel along the body diagonal, ratio ||P(n+1,n+1,n+1)||/||P(n,n,n)|| -> 17-12sqrt2 = 0.029437.
"""
import os, sys, math
import numpy as np
D = r"D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/素数生成机制"
sys.path.insert(0, D); os.chdir(D)
import jordan_chains_and_primitive_zero_tower as J
W = J.W

def order_in(p, a, b):  # order of a + b*sqrt2
    if pow(2, (p - 1) // 2, p) == 1:
        s = next(x for x in range(p) if x * x % p == 2)
        z = (a + b * s) % p; m, x = 1, z
        while x != 1:
            x = x * z % p; m += 1
        return m
    mul = lambda u, v: ((u[0]*v[0] + 2*u[1]*v[1]) % p, (u[0]*v[1] + u[1]*v[0]) % p)
    z = (a % p, b % p); x = z; m = 1
    while x != (1, 0):
        x = mul(x, z); m += 1
    return m

print("P3:")
tot = viol = 0
for p in [67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113]:
    m1, m2 = order_in(p, 3, 2), order_in(p, -3, -2)
    bad = []
    for L in range(3, 61):
        if L % p == 0:
            continue
        f = J.ordmod(p, L)
        if f > 2:
            continue
        pred = (L % m1 == 0) or (L % m2 == 0)
        ctx = W.Ctx(p); h = W.hroot(ctx, p, L, f)
        ns = np.array([(j, j, j) for j in range(L)], dtype=np.int64)
        ex = [t[-1] - 6 for t in J.seq_types(J.Bmats(ctx, L, h, ns, f), f, p, ctx.invp)]
        got = max(ex) == 4
        tot += 1
        if pred != got:
            bad.append((L, pred, max(ex)))
    viol += len(bad)
    print(f"  p={p:<4} ord(z0)={m1:<4} ord(-z0)={m2:<4} violations={bad}")
print(f"P3 {'HELD' if viol == 0 else 'FAIL'}: {viol} violations in {tot} (p,L) cells")

print("P4:")
sys.path.insert(0, r"D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/角亏格与边界微扰")
import bcc_image_method_test as B
T = B.build_T_matrices()
target = 17 - 12 * math.sqrt(2)
for Nk in (32, 48):
    need = [(n, n, n) for n in range(0, 5)]
    P, dev = B.bulk_flat_projector_kernel(T, Nk, need)
    norms = [np.linalg.norm(P[r], 'fro') for r in need]
    ratios = [norms[i + 1] / norms[i] for i in range(1, 4)]
    print(f"  Nk={Nk}: ||P(n,n,n)|| n=0..4 = {[f'{v:.6e}' for v in norms]}")
    print(f"          ratios n=1->2,2->3,3->4 = {[f'{r:.6f}' for r in ratios]}   target {target:.6f}")
