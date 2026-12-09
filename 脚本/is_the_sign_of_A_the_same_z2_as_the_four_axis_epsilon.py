# -*- coding: utf-8 -*-
"""
Question: is the Z2 "sign of A" (A <-> A^{-1}, W^2 anchor A的符号是手征位) the same Z2 as the
four-axis epsilon (W^3 anchor 定向即核翻转)?

Method: enumerate O_h (48 signed permutation matrices). For each g compute
  det3, sgn(pi), eps (four body diagonals t1..t4 = one regular tetrahedron),
  and the A-side action: apply g to a polygonal chiral knot (trefoil) in R^3, compute the
  normalized Kauffman bracket f = (-A^3)^{-w} <K> from a generic projection, and read
  whether f(gK)(A) == f(K)(A) (A-sign kept) or == f(K)(A^{-1}) (A-sign flipped).
Also: rotation-sense bit: g R(e_z, +pi/2) g^-1 == R(g e_z, s*pi/2), read s.
Arms:
  G1  A-action == det3 on 48/48                      (pre-registered PASS)
  G2  A-action == eps on 48/48                        (pre-registered FAIL: expect 24/48)
  G3  A-action == eps on G (sgn pi = +, 24 elems)    (pre-registered PASS 24/24)
  G4  rotation-sense bit == det3 48/48               (pre-registered PASS)
  G5  counterexamples listed: eps=-,det=+ (C4 about coord axis) and eps=+,det=- (diagonal mirror)
  F1  amphichiral control (figure-eight): A-action trivial 48/48, so it cannot read det
      (pre-registered: 'A-action == det' FAILS for figure-eight, i.e. 24/48)
  F2  convention arm: flip sign of t2 -> eps not uniform on four axes (expect 12/48 uniform),
      A-action column unchanged (48/48 identical)
Invariance gate: G1 = 48/48 implies f(gK) matched f0 or f0(A^-1) for every g (no "neither").
A first run with the opposite writhe sign failed this gate (8/48 neither, trefoil f non-Jones);
the writhe sign was corrected to match the PD smoothing convention.
"""
import itertools, math
import numpy as np

# ---------- O_h ----------
def oh():
    els = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3), dtype=int)
            for i in range(3):
                M[i, p[i]] = s[i]
            els.append(M)
    return els

def signed_perm_on(axes, g):
    """return (pi, eps list) with g t_i = eps_i t_pi(i), or None"""
    pi, eps = [], []
    for t in axes:
        gt = g @ t
        found = False
        for j, u in enumerate(axes):
            if np.array_equal(gt, u):
                pi.append(j); eps.append(1); found = True; break
            if np.array_equal(gt, -u):
                pi.append(j); eps.append(-1); found = True; break
        assert found
    return pi, eps

def perm_sign(p):
    s, seen = 1, [False] * len(p)
    for i in range(len(p)):
        if not seen[i]:
            j, L = i, 0
            while not seen[j]:
                seen[j] = True; j = p[j]; L += 1
            if L % 2 == 0: s = -s
    return s

TET = [np.array(v) for v in [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]]
TET_FLIP = [TET[0], -TET[1], TET[2], TET[3]]

# ---------- Laurent polynomials in A: dict exp->int ----------
def padd(a, b):
    r = dict(a)
    for k, v in b.items():
        r[k] = r.get(k, 0) + v
        if r[k] == 0: del r[k]
    return r

def pmul(a, b):
    r = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            r[k1 + k2] = r.get(k1 + k2, 0) + v1 * v2
    return {k: v for k, v in r.items() if v}

def ppow(a, n):
    r = {0: 1}
    for _ in range(n): r = pmul(r, a)
    return r

def pinv_A(a):
    return {-k: v for k, v in a.items()}

D = {2: -1, -2: -1}  # -A^2 - A^-2

# ---------- knot diagram -> bracket ----------
ROT = None
def generic_rot():
    rng = np.random.default_rng(12345)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0: Q[:, 0] = -Q[:, 0]
    return Q  # proper rotation: projection does not itself mirror

def seg_intersect(p1, p2, q1, q2):
    d1, d2 = p2 - p1, q2 - q1
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-14: return None
    w = q1 - p1
    s = (w[0] * d2[1] - w[1] * d2[0]) / den
    t = (w[0] * d1[1] - w[1] * d1[0]) / den
    if 0 < s < 1 and 0 < t < 1: return s, t
    return None

def bracket_normalized(P3):
    """P3: closed polygon (N,3). returns f = (-A^3)^{-w} <K>"""
    P = (ROT @ P3.T).T
    N = len(P)
    xy, z = P[:, :2], P[:, 2]
    events = []  # (param along curve, crossing id, role)
    crossings = []
    for i in range(N):
        for j in range(i + 2, N):
            if i == 0 and j == N - 1: continue
            r = seg_intersect(xy[i], xy[(i + 1) % N], xy[j], xy[(j + 1) % N])
            if r is None: continue
            s, t = r
            zi = z[i] + s * (z[(i + 1) % N] - z[i])
            zj = z[j] + t * (z[(j + 1) % N] - z[j])
            di = xy[(i + 1) % N] - xy[i]; dj = xy[(j + 1) % N] - xy[j]
            if zi > zj: over, under, do, du, po, pu = i + s, j + t, di, dj, i + s, j + t
            else: over, under, do, du, po, pu = j + t, i + s, dj, di, j + t, i + s
            cid = len(crossings)
            crossings.append({'do': do, 'du': du})
            events.append((po, cid, 'o'))
            events.append((pu, cid, 'u'))
    events.sort()
    m = len(events)
    # edge k runs from event k to event k+1 (mod m)
    ends = {}
    for k, (_, cid, role) in enumerate(events):
        out_edge = k
        in_edge = (k - 1) % m
        ends[(cid, role)] = (in_edge, out_edge)
    w = 0
    pd = []
    for cid, c in enumerate(crossings):
        du, do = c['du'], c['do']
        ui, uo = ends[(cid, 'u')]
        oi, oo = ends[(cid, 'o')]
        # directions from crossing point of the four half-edges
        half = [(ui, -du), (uo, du), (oi, -do), (oo, do)]  # keyed by role: edge ids may repeat (kinks)
        order = sorted(range(4), key=lambda r: math.atan2(half[r][1][1], half[r][1][0]))
        k0 = order.index(0)
        a, b, cc, d = [half[order[(k0 + r) % 4]][0] for r in range(4)]  # ccw from incoming under
        pd.append((a, b, cc, d))
        # writhe: right-handed crossing (+1) iff over-out comes ccw right after under-in? in PD X[a,b,c,d],
        # positive crossing iff d is over-out ... standard: b - d = 1 (mod) -> negative; here use geometry:
        cr = du[0] * do[1] - du[1] * do[0]  # under x over
        w += -1 if cr > 0 else 1
    nC = len(pd)
    total = {}
    for state in range(1 << nC):
        parent = list(range(m))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        def uni(x, y):
            parent[find(x)] = find(y)
        na = 0
        for k, (a, b, cc, d) in enumerate(pd):
            if (state >> k) & 1 == 0:  # A-smoothing: (a,b)(c,d)
                uni(a, b); uni(cc, d); na += 1
            else:                       # B-smoothing: (a,d)(b,c)
                uni(a, d); uni(b, cc)
        loops = len({find(x) for x in range(m)})
        term = pmul({na - (nC - na): 1}, ppow(D, loops - 1))
        total = padd(total, term)
    # (-A^3)^{-w}
    coef = (-1) ** (abs(w) % 2)
    f = pmul({-3 * w: coef}, total)
    return f, nC, w

def knot(kind, n=72):
    ts = np.linspace(0, 2 * math.pi, n, endpoint=False)
    if kind == 'trefoil':
        P = [((2 + math.cos(3 * t)) * math.cos(2 * t), (2 + math.cos(3 * t)) * math.sin(2 * t), math.sin(3 * t)) for t in ts]
    else:  # figure-eight (Lissajous-type standard param)
        P = [((2 + math.cos(2 * t)) * math.cos(3 * t), (2 + math.cos(2 * t)) * math.sin(3 * t), math.sin(4 * t)) for t in ts]
    return np.array(P)

def A_action(K, f0):
    """for each g return +1 if f(gK)==f0, -1 if ==f0(A^-1), 0 if neither"""
    out = []
    for g in OH:
        f, _, _ = bracket_normalized((g @ K.T).T)
        if f == f0 and f == pinv_A(f0): out.append(0)  # undetermined (amphichiral)
        elif f == f0: out.append(1)
        elif f == pinv_A(f0): out.append(-1)
        else: out.append(None)
    return out

def rot(n, th):
    n = n / np.linalg.norm(n)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K

if __name__ == '__main__':
    ROT = generic_rot()
    OH = oh()
    lines = []
    P = lambda s: lines.append(s)
    rows = []
    for g in OH:
        d = int(round(np.linalg.det(g)))
        pi, eps = signed_perm_on(TET, g)
        assert len(set(eps)) == 1
        e = eps[0]; sp = perm_sign(pi)
        pi2, eps2 = signed_perm_on(TET_FLIP, g)
        uni2 = len(set(eps2)) == 1
        # rotation-sense bit
        R = rot(np.array([0., 0., 1.]), math.pi / 2)
        C = g @ R @ g.T
        ax = g @ np.array([0., 0., 1.])
        s = 1 if np.allclose(C, rot(ax, math.pi / 2)) else (-1 if np.allclose(C, rot(ax, -math.pi / 2)) else None)
        rows.append(dict(g=g, det=d, eps=e, sgnpi=sp, uni2=uni2, rs=s))
    T = knot('trefoil'); f0, nc, w0 = bracket_normalized(T)
    F8 = knot('fig8'); h0, nc8, w8 = bracket_normalized(F8)
    aT = A_action(T, f0)
    aF = A_action(F8, h0)
    for r, a, b in zip(rows, aT, aF): r['AT'] = a; r['AF'] = b

    G1 = sum(r['AT'] == r['det'] for r in rows)
    G2 = sum(r['AT'] == r['eps'] for r in rows)
    Gsub = [r for r in rows if r['sgnpi'] == 1]
    G3 = sum(r['AT'] == r['eps'] for r in Gsub)
    G4 = sum(r['rs'] == r['det'] for r in rows)
    chk = sum(r['det'] == r['eps'] * r['sgnpi'] for r in rows)
    F1 = sum(r['AF'] == r['det'] for r in rows)
    F1triv = sum(r['AF'] == 0 for r in rows)
    F2 = sum(r['uni2'] for r in rows)

    P('## 1. Readings')
    P(f'trefoil diagram: crossings={nc}, writhe={w0}, f(A)={dict(sorted(f0.items()))}; chiral (f != f(A^-1)): {f0 != pinv_A(f0)}')
    P(f'figure-eight diagram: crossings={nc8}, writhe={w8}, f(A)={dict(sorted(h0.items()))}; amphichiral (f == f(A^-1)): {h0 == pinv_A(h0)}')
    P(f'check det3 = eps*sgn(pi): {chk}/48')
    P(f'G1 A-sign action (trefoil) == det3 : {G1}/48   pre-reg PASS -> {"PASS" if G1 == 48 else "FAIL"}')
    P(f'G2 A-sign action (trefoil) == eps  : {G2}/48   pre-reg FAIL(24/48) -> {"FAIL as predicted" if G2 == 24 else "UNEXPECTED"}')
    P(f'G3 on G (sgn pi=+, |G|={len(Gsub)}) A == eps : {G3}/{len(Gsub)}   pre-reg PASS -> {"PASS" if G3 == len(Gsub) else "FAIL"}')
    P(f'G4 rotation-sense bit (g R(z,+90) g^-1 = R(gz, s*90)) s == det3 : {G4}/48 -> {"PASS" if G4 == 48 else "FAIL"}')
    P(f'F1 figure-eight: A-action trivial {F1triv}/48 ; "A-action == det" {F1}/48 (pre-reg FAIL) -> {"FAIL as predicted" if F1 != 48 else "UNEXPECTED"}')
    P(f'F2 t2 flipped: eps uniform on four axes {F2}/48 (expect 12); A-action column independent of axis reps by construction')
    # character table of O_h abelianization
    P('')
    P('## 2. det / eps / sgn(pi) joint distribution (count) ; kernels')
    from collections import Counter
    cnt = Counter((r['det'], r['eps'], r['sgnpi']) for r in rows)
    for k in sorted(cnt): P(f'  (det,eps,sgnpi)={k}: {cnt[k]}')
    P('  ker det = O (rotations), ker eps = T_d (tetrahedron stabilizer), ker sgnpi = T_h = G')
    P('')
    P('## 3. Counterexamples (one-sided flips)')
    def show(cond, label):
        for r in rows:
            if cond(r):
                P(f'  {label}: g={r["g"].tolist()} det={r["det"]} eps={r["eps"]} sgnpi={r["sgnpi"]} A-action={r["AT"]}')
                return
    show(lambda r: r['eps'] == -1 and r['det'] == 1 and r['g'][2, 2] == 1, 'eps flips, A-sign kept (C4 about z)')
    show(lambda r: r['eps'] == 1 and r['det'] == -1 and r['g'][2, 2] == 1, 'A-sign flips, eps kept (diagonal mirror x<->y)')
    with open(__file__.replace('.py', '_results.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
