"""Pre-registered test. Claim: the deepest body-diagonal zero of G(-3,.) mod p sits at k = (a,a,a) with
e^{ik_x} = z0 := (1+sqrt2)^2 = 3+2 sqrt2 reduced mod p; so its order m = ord(z0) in F_p* (2 QR) or in the norm-1 torus of F_{p^2} (2 non-QR).
P1: for p in {5,7,11,13,17,19,23}, m equals the observed deepest-diagonal order (3|6, 3, 12, 7|14, 8, 20, 11).
P2: for p in {29..61}, at L = m the diagonal points (j,j,j) carry a zero with extra >= 2. Any p with max extra 0 there = FAIL.
Also reports, for p in P2, the max extra over ALL diagonal points at L=m (control: non-primitive j).
One-off; output consumed in-session."""
import os, sys
import numpy as np
D = r"D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/素数生成机制"
sys.path.insert(0, D); os.chdir(D)
import jordan_chains_and_primitive_zero_tower as J
W = J.W

def order_z0(p):
    # arithmetic in F_p[s]/(s^2-2)  (a field iff 2 non-QR; if 2 is QR we still get the right order of 3+2s via a root)
    if pow(2, (p - 1) // 2, p) == 1:
        s = next(x for x in range(p) if x * x % p == 2)
        z = (3 + 2 * s) % p; m, x = 1, z
        while x != 1:
            x = x * z % p; m += 1
        return m, 1
    def mul(u, v):
        return ((u[0] * v[0] + 2 * u[1] * v[1]) % p, (u[0] * v[1] + u[1] * v[0]) % p)
    z = (3, 2); x = z; m = 1
    while x != (1, 0):
        x = mul(x, z); m += 1
    return m, 2

observed = {5: "3|6", 7: "3", 11: "12", 13: "7|14", 17: "8", 19: "20", 23: "11"}
print("P1:")
for p, obs in observed.items():
    m, f = order_z0(p)
    ok = str(m) in obs.split("|")
    print(f"  p={p:<3} ord(3+2sqrt2)={m:<3} (in F_p^{f})  observed {obs:<5} -> {'MATCH' if ok else 'MISS'}")

print("P2:")
for p in [29, 31, 37, 41, 43, 47, 53, 59, 61]:
    m, _ = order_z0(p)
    f = J.ordmod(p, m) if m > 1 else 1
    ctx = W.Ctx(p)
    h = W.hroot(ctx, p, m, f)
    ns = np.array([(j, j, j) for j in range(m)], dtype=np.int64)
    types = J.seq_types(J.Bmats(ctx, m, h, ns, f), f, p, ctx.invp)
    extras = [t[-1] - 6 for t in types]
    lit = [(j, e) for j, e in enumerate(extras) if e > 0]
    mx = max(extras)
    print(f"  p={p:<3} m={m:<3} f={f}  diagonal lit (j:extra) = {lit}   max extra {mx} -> {'HELD' if mx >= 2 else 'FAIL'}")

print("CONTROL (pre-registered: levels L with f<=2, L not divisible by m or 2m -> no extra-4 on the diagonal):")
def divs(n): return [d for d in range(3, n + 1) if n % d == 0]
bad = 0
for p in [29, 31, 37, 41, 43, 47, 53, 59, 61]:
    m, _ = order_z0(p)
    cands = sorted(set(divs(p - 1) + divs(p + 1)))
    Ls = [L for L in cands if L % m != 0 and L <= 62][:4]
    row = []
    for L in Ls:
        f = J.ordmod(p, L); ctx = W.Ctx(p); h = W.hroot(ctx, p, L, f)
        ns = np.array([(j, j, j) for j in range(L)], dtype=np.int64)
        ex = [t[-1] - 6 for t in J.seq_types(J.Bmats(ctx, L, h, ns, f), f, p, ctx.invp)]
        row.append(f"L={L}:max{max(ex)}")
        bad += max(ex) >= 4
    print(f"  p={p:<3} m={m:<3} " + "  ".join(row))
print("CONTROL", "FAIL (extra-4 found off-prediction)" if bad else "HELD", f"[{bad} offending levels]")
