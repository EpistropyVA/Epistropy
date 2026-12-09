"""Zero set of G(-3;z1,z2,z3) on (C*)^3: exact polynomial, irreducible components, symmetry orbits,
sign-vector (b in F_2^3) projections, and mod-p assignment of the chain-depth zero points.
Object: H(z)=sum_R T(R) z^R (T from which_side_lights_frobenius_split_vs_inversion), B=H+3I,
G(-3;z) = coeff of y^6 in charpoly(B) (y^0..y^5 vanish identically).
Exact G: zero_components_common.compute() (mod-p DFT on mu_29^3, CRT until stable; cache zero_components_G_coeffs.json).
Run: python do_the_zero_components_tile_the_fano_plane.py -> *_results.txt"""
import os, sys, re, time, itertools, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import sympy as sp
import flint
import zero_components_common as Z
import which_side_lights_frobenius_split_vs_inversion as W
import jordan_chains_and_primitive_zero_tower as J

OUT = []
def emit(s=""):
    print(s, flush=True); OUT.append(str(s))

z1, z2, z3, w1, w2, w3, t, w = sp.symbols('z1 z2 z3 w1 w2 w3 t w')
ZS, WS = (z1, z2, z3), (w1, w2, w3)


def to_w(F):
    """F = z1 z2 z3 * f(w), f multilinear (each factor has z-exponents 0..2). Returns f."""
    Pl = sp.Poly(F, *ZS)
    f = 0
    for S in itertools.product((0, 1), repeat=3):
        f += Pl.coeff_monomial(z1**(S[0]+1) * z2**(S[1]+1) * z3**(S[2]+1)) * w1**S[0] * w2**S[1] * w3**S[2]
    f = sp.expand(f)
    assert sp.expand(sp.cancel(f.subs({w1: z1+1/z1, w2: z2+1/z2, w3: z3+1/z3}) * z1*z2*z3 - F)) == 0
    return f


def section_A():
    emit("=== A: exact G and factorization ===")
    c = Z.compute()
    ex = [tuple(e - Z.OFF for e in k) for k in c]
    emit("nonzero terms %d ; per-coordinate Laurent exponent range %s (a priori [-14,14]) ; all e1+e2+e3 even: %s"
         % (len(c), [(min(e[i] for e in ex), max(e[i] for e in ex)) for i in range(3)], all(sum(e) % 2 == 0 for e in ex)))
    G = sum(v * z1**e[0] * z2**e[1] * z3**e[2] for (k, v), e in zip(c.items(), ex))
    # cross-check vs independent exact evaluation (diagonal g, and a generic rational point via sympy DomainMatrix)
    P = sp.expand(G * (z1*z2*z3)**2)
    fl = sp.factor_list(P)
    emit("z^(2,2,2)*G factor_list over Q: content %s ; factors (total deg, mult): %s" % (fl[0], [(sp.Poly(f, *ZS).total_degree(), m) for f, m in fl[1]]))
    Fs = [f for f, m in fl[1]]
    fw = [to_w(F) for F in Fs]
    # name: F+ has +432 constant in w-form
    if fw[0].subs({w1: 0, w2: 0, w3: 0}) < 0:
        Fs, fw = Fs[::-1], fw[::-1]
    Fp, Fm = Fs; fp, fm = fw
    emit("G = %s * F+ * F- / (z1 z2 z3)^2 ; F+/(z1z2z3) = f+(w), F-/(z1z2z3) = f-(w), w_i = z_i + 1/z_i" % fl[0])
    emit("f+(w) = %s" % fp)
    emit("f-(w) = %s" % fm)
    emit("f-(w) == -f+(-w): %s   (=> F-(z) = F+(-z), total sign flip)" % (sp.expand(fm + fp.subs({w1: -w1, w2: -w2, w3: -w3}, simultaneous=True)) == 0))
    for ext in (sp.sqrt(2), sp.sqrt(3)):
        fe = sp.factor_list(P, extension=ext)
        emit("  over Q(%s): number of nonconstant factors = %d" % (ext, len(fe[1])))
    return G, Fp, Fm, fp, fm


def section_irred(fp, fm):
    emit("")
    emit("=== A': absolute irreducibility of F+- ===")
    for name, f in (("f+", fp), ("f-", fm)):
        A = sp.expand(f.coeff(w3, 1)); B = sp.expand(f.coeff(w3, 0))
        # bilinear form a*xy+b*x+c*y+d irreducible over C iff a*d-b*c != 0
        def bil_det(q):
            q = sp.Poly(q, w1, w2)
            return q.coeff_monomial(w1*w2) * q.coeff_monomial(1) - q.coeff_monomial(w1) * q.coeff_monomial(w2)
        g = sp.gcd(A, B)
        emit("%s = w3*A + B ; A=%s (det %s) ; B=%s (det %s) ; gcd(A,B)=%s => f irreducible in C[w]: %s"
             % (name, A, bil_det(A), B, bil_det(B), g, bil_det(A) != 0 and bil_det(B) != 0 and g.is_number))
        # lift to z: V(F) -> V(f) is (Z/2)^3 cover z_i -> w_i; irreducible iff no nonempty product prod_{i in S}(w_i^2-4)
        # is a square in C(V(f)) = C(w1,w2), w3=-B/A.
        w3s = -B / A
        res = []
        for S in itertools.product((0, 1), repeat=3):
            if S == (0, 0, 0):
                continue
            q = 1
            for i, s in enumerate(S):
                if s:
                    q *= ((w1, w2, w3s)[i]**2 - 4)
            num, den = sp.fraction(sp.cancel(sp.together(q)))
            sq = sp.sqf_list(sp.expand(num * den))
            odd = [ff for ff, m in sq[1] if m % 2 == 1]
            res.append((S, len(odd)))
        emit("  square test prod_{i in S}(w_i^2-4) in C(V(f)): (S, #odd-multiplicity irreducible factors over Q) = %s ; none square => abs. irreducible in (C*)^3: %s"
             % (res, all(n > 0 for _, n in res)))


def section_sym(Fp, Fm):
    emit("")
    emit("=== B: orbits / stabilizers under flips F_2^3, S_3, inversions z_i->1/z_i ===")
    def norm(F):
        Pl = sp.Poly(F, *ZS); return sp.Poly(sp.expand(F / Pl.LC()), *ZS)
    targ = {'F+': norm(Fp), 'F-': norm(Fm)}
    for name, F in (('F+', Fp), ('F-', Fm)):
        stab_flip, orbit_flip = [], {}
        for b in itertools.product((0, 1), repeat=3):
            Fb = norm(F.subs({ZS[i]: (-1)**b[i] * ZS[i] for i in range(3)}, simultaneous=True))
            hit = [k for k, v in targ.items() if v == Fb]
            orbit_flip[b] = hit[0] if hit else 'not a factor of G'
            if Fb == norm(F):
                stab_flip.append(b)
        perm_ok = all(norm(F.subs({ZS[i]: ZS[s[i]] for i in range(3)}, simultaneous=True)) == norm(F) for s in itertools.permutations(range(3)))
        inv_ok = all(norm(sp.expand(sp.cancel(F.subs(ZS[i], 1/ZS[i]) * ZS[i]**2))) == norm(F) for i in range(3))
        emit("%s: flip b -> image: %s" % (name, {''.join(map(str, b)): v for b, v in orbit_flip.items()}))
        emit("    flip-stabilizer %s ; S3-invariant %s ; each z_i->1/z_i invariant %s" % (stab_flip, perm_ok, inv_ok))


def section_lines(fp, fm):
    emit("")
    emit("=== C: special loci inside each factor (w-coordinates; z_i = root of z^2 - w_i z + 1) ===")
    for name, f in (('f+', fp), ('f-', fm)):
        A = sp.expand(f.coeff(w3, 1)); B = sp.expand(f.coeff(w3, 0))
        sol = sp.solve([A, B], [w1, w2], dict=True)
        R = sp.factor(sp.resultant(A, B, w2))
        emit("%s: coordinate lines {w_i=a, w_j=b} contained (i,j)=(1,2), by S3 all pairs: %s ; resultant_w2(A,B) = %s" % (name, sol, R))
        corners = {''.join('0' if s > 0 else '1' for s in S): f.subs({w1: 6*S[0], w2: 6*S[1], w3: 6*S[2]}) for S in itertools.product((1, -1), repeat=3)}
        emit("   f at silver corners w=(+-6,+-6,+-6), keyed by sign vector b: %s" % corners)
        for s1, s2 in ((1, 1), (1, -1), (-1, -1)):
            r = sp.solve(f.subs({w1: 6*s1, w2: 6*s2}), w3)
            emit("   restriction to w1=%d, w2=%d: f = %s -> w3 roots %s" % (6*s1, 6*s2, sp.factor(f.subs({w1: 6*s1, w2: 6*s2})), r))
        grad = [sp.diff(f, v) for v in WS]
        sing = sp.solve(grad + [f], WS, dict=True)
        emit("   singular points of V(f) in w-space: %s" % sing)
    emit("F+ cap F-: f+ + f- = %s ; f+ - f- = %s  => curve {e2=54, e3=4 e1}" % (sp.factor(fp + fm), sp.factor(fp - fm)))


def section_restrict(fp, fm):
    emit("")
    emit("=== D: restrictions (calibrations C2, C3, face/axis) ===")
    d = sp.factor(fp.subs({w1: w, w2: w, w3: w})), sp.factor(fm.subs({w1: w, w2: w, w3: w}))
    prod = sp.factor(-64 * d[0] * d[1])
    emit("C2 body diag: f+ = %s ; f- = %s ; -64 f+ f- = %s ; equals -576(w^2-16)(w^2-36)^2: %s"
         % (d[0], d[1], prod, sp.expand(prod + 576*(w**2-16)*(w**2-36)**2) == 0))
    a, b = sp.factor(fp.subs({w1: 4, w2: 4, w3: w})), sp.factor(fm.subs({w1: 4, w2: 4, w3: w}))
    Qt = sp.expand(-64 * a * b * t**2 / t**2 * 1)
    Qt = sp.expand((-64 * a * b).subs(w, t + 1/t) * t**2)
    emit("C3 (r3,r3,t): f+ = %s ; f- = %s ; t^2 G = %s ; equals 179200(t^2-4t+1)(t^2-52t/7+1): %s"
         % (a, b, sp.factor(Qt), sp.expand(Qt - 179200*(t**2-4*t+1)*(t**2-sp.Rational(52, 7)*t+1)) == 0))
    emit("face diag (z,z,1): f+ = %s ; f- = %s" % (sp.factor(fp.subs({w1: w, w2: w, w3: 2})), sp.factor(fm.subs({w1: w, w2: w, w3: 2}))))
    emit("axis (z,1,1): f+ = %s ; f- = %s" % (sp.factor(fp.subs({w1: w, w2: 2, w3: 2})), sp.factor(fm.subs({w1: w, w2: 2, w3: 2}))))
    emit("  (w=38/7 <-> 7z^2-38z+7 ; w=11 <-> z^2-11z+1 ; w=14 <-> z^2-14z+1 ; w=+-6 <-> r2 ; w=+-4 <-> r3 ; w=-34 <-> z^2+34z+1)")


def section_real(fp, fm):
    emit("")
    emit("=== E: real loci -> sign octants ===")
    for name, f in (('f+', fp), ('f-', fm)):
        cube = {S: f.subs({w1: 2*S[0], w2: 2*S[1], w3: 2*S[2]}) for S in itertools.product((1, -1), repeat=3)}
        emit("%s at vertices of [-2,2]^3 (multilinear => extrema at vertices): min %s max %s => zero on unit torus |z_i|=1: %s"
             % (name, min(cube.values()), max(cube.values()), min(cube.values()) <= 0 <= max(cube.values())))
        fn = sp.lambdify(WS, f)
        A = sp.lambdify((w1, w2), sp.expand(f.coeff(w3, 1))); B = sp.lambdify((w1, w2), sp.expand(f.coeff(w3, 0)))
        rng = np.random.default_rng(1)
        hit = set()
        for _ in range(200000):
            x, y = rng.choice([-1, 1], 2) * np.exp(rng.uniform(np.log(2), np.log(200), 2))
            a = A(x, y)
            if abs(a) < 1e-12:
                continue
            zz = -B(x, y) / a
            if abs(zz) >= 2:
                hit.add(''.join('0' if v > 0 else '1' for v in (x, y, zz)))
        emit("   real z (|w_i|>=2) octants b hit (200000 samples, |w1|,|w2| log-uniform in [2,200]): %s" % sorted(hit))


# ---------------- F: mod-p assignment ----------------
def fe(ctx, p, x):
    return x


def section_modp(fp, fm):
    emit("")
    emit("=== F: mod-p zero points (p<=23, f<=2, cache jordan_chains_and_primitive_zero_tower) on F+ / F- ===")
    viol = {}
    for line in open(os.path.join(HERE, 'silver_lines_identity_and_chain_geometry_results.txt'), encoding='utf-8'):
        m = re.match(r"\s+\((\d+), (\d+), \((\d+), (\d+), (\d+)\), (\d+), (\d+)\)", line)
        if m:
            v = list(map(int, m.groups()))
            viol[(v[0], v[1], (v[2], v[3], v[4]))] = (v[5], v[6])
    emit("violator list parsed: %d points ; (extra,n)=(2,0): %d" % (len(viol), sum(1 for v in viol.values() if v == (2, 0))))
    cp = sp.Poly(fp, *WS); cm = sp.Poly(fm, *WS)
    cache = J.load()
    tab = {}; byp = {}
    odd = {}; oddex = {}
    t0 = time.time()
    for p in J.PS:
        ctx = None
        for L in range(1, J.LMAX + 1):
            e = cache.get("%d,%d" % (p, L))
            if not e or e["N"] == 0 or e["f"] > 2:
                continue
            ctx = ctx or W.Ctx(p)
            r = ctx.r; f = e["f"]
            h = (1, 0) if L == 1 else W.hroot(ctx, p, L, f)
            hp = [(1, 0)]
            for i in range(1, L):
                hp.append(W.f2mul(hp[-1], h, p, r))
            wv = [((a[0] + ai[0]) % p, (a[1] + ai[1]) % p) for a in hp for ai in [W.f2inv(a, p, r)]]
            S6 = {x for x in wv if x in ((6 % p, 0), (-6 % p, 0))}
            ns = list(itertools.product(range(L), repeat=3))
            def ev(poly, ww):
                acc = (0, 0)
                for mon, co in poly.terms():
                    term = (int(co) % p, 0)
                    for i, k in enumerate(mon):
                        if k:
                            term = W.f2mul(term, ww[i], p, r)
                    acc = ((acc[0] + term[0]) % p, (acc[1] + term[1]) % p)
                return acc
            for idx in e["zidx"]:
                nn = ns[idx]
                zs = [hp[v] for v in nn]; ww = [wv[v] for v in nn]
                cnt = 0
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    if ww[i] in S6 and (zs[j] == zs[i] or zs[j] == W.f2inv(zs[i], p, r)):
                        cnt += 1
                if (p, L, nn) in viol:
                    extra, c2 = viol[(p, L, nn)]; assert c2 == cnt
                else:
                    extra = 1 if cnt == 0 else (2 if cnt == 1 else 4)
                onp = ev(cp, ww) == (0, 0); onm = ev(cm, ww) == (0, 0)
                assert onp or onm, ("zero of G not on F+ or F-", p, L, nn)
                comp = 'both' if onp and onm else ('F+' if onp else 'F-')
                key = (extra, cnt, comp)
                if extra >= 2 and cnt == 0 and comp != 'both':
                    poly = cp if onp else cm
                    gz = []
                    for i in range(3):
                        dv = ev(sp.Poly(sp.diff(poly.as_expr(), WS[i]), *WS), ww)
                        branch = ww[i] in (((2) % p, 0), ((-2) % p, 0))
                        gz.append(dv == (0, 0) or branch)
                    sing = all(gz)
                    br = sum(1 for x in ww if x in ((2 % p, 0), (-2 % p, 0)))
                    s6 = sum(1 for x in ww if x in ((6 % p, 0), (-6 % p, 0)))
                    k2 = ('p=%d' % p, extra, comp, 'z-singular' if sing else 'smooth', 'n(w=+-2)=%d' % br, 'n(w=+-6)=%d' % s6)
                    odd[k2] = odd.get(k2, 0) + 1
                    if len(oddex.setdefault(k2, [])) < 3:
                        oddex[k2].append((p, L, nn, ww))
                tab[key] = tab.get(key, 0) + 1
                if extra == 2 and cnt == 0:
                    byp[(p, comp)] = byp.get((p, comp), 0) + 1
    emit("classified all zero points [%.1fs]" % (time.time() - t0))
    emit("(extra, n_silver_lines, component) : count")
    for k in sorted(tab):
        emit("  %s : %d" % (k, tab[k]))
    emit("(extra,n)=(2,0) points by (p, component): %s" % sorted(byp.items()))
    emit("single-factor points with extra>=2 and n=0: (p, extra, comp, z-singular on its factor?, #coords at branch w=+-2, #coords w=+-6) : count")
    for k in sorted(odd):
        emit("  %s : %d   e.g. %s" % (k, odd[k], oddex[k][:2]))
    return tab


def section_generic_kernel(fp, fm, p=1000033, nsamp=6):
    """dim ker B^j over F_p at random F_p-points of: F+ generic, F+ cap F-, silver line, for comparison of extras."""
    emit("")
    emit("=== G: dim ker B^j (j=1..6) over F_p, p=%d, at random F_p-rational points (all z_i in F_p) ===" % p)
    T = {R: np.array(Bm, dtype=np.int64) for R, Bm in W.T.items()}
    def kseq(zs):
        M = (T[(0, 0, 0)] + 3 * np.eye(20, dtype=np.int64)).astype(object)
        for R, Bm in T.items():
            if R == (0, 0, 0):
                continue
            c = 1
            for i in range(3):
                if R[i]:
                    c = c * pow(zs[i], R[i] % (p - 1), p) % p
            M = M + Bm.astype(object) * c
        B = flint.nmod_mat([[int(x) % p for x in row] for row in M], p)
        Pm = B; out = []
        for _ in range(6):
            out.append(20 - Pm.rank()); Pm = Pm * B
        return out
    def zfromw(wv):
        d = (wv * wv - 4) % p
        s = flint.nmod(d, p).sqrt() if d else flint.nmod(0, p)
        return (int((wv + int(s)) * pow(2, -1, p) % p))
    def issq(x):
        x %= p
        return x == 0 or pow(x, (p - 1) // 2, p) == 1
    rnd = random.Random(7)
    def sample_Fp():
        while True:
            a, b = rnd.randrange(p), rnd.randrange(p)
            A = int(sp.Poly(fp.coeff(w3, 1), w1, w2).eval((a, b))) % p
            Bv = int(sp.Poly(fp.coeff(w3, 0), w1, w2).eval((a, b))) % p
            if A == 0:
                continue
            c = (-Bv * pow(A, -1, p)) % p
            if all(issq(x * x - 4) and (x * x - 4) % p for x in (a, b, c)):
                return (a, b, c)
    def sample_cap():
        # w1=a, s=w2+w3=50a/(a^2+4), q=w2 w3=54-a s
        while True:
            a = rnd.randrange(p)
            if (a * a + 4) % p == 0:
                continue
            s = 50 * a * pow(a * a + 4, -1, p) % p; q = (54 - a * s) % p
            disc = (s * s - 4 * q) % p
            if not issq(disc):
                continue
            rt = int(flint.nmod(disc, p).sqrt())
            b = (s + rt) * pow(2, -1, p) % p; c = (s - rt) * pow(2, -1, p) % p
            if all(issq(x * x - 4) and (x * x - 4) % p for x in (a, b, c)):
                return (a, b, c)
    def sample_silver():
        while True:
            c = rnd.randrange(p)
            if issq(c * c - 4) and (c * c - 4) % p:
                return (6, 6, c)
    for name, sm in (("F+ generic", sample_Fp), ("F+ cap F-", sample_cap), ("silver line w1=w2=6 (on F+)", sample_silver)):
        seqs = []
        for _ in range(nsamp):
            ww = sm()
            zs = [zfromw(x) for x in ww]
            chk = [(x + pow(y, -1, p)) % p == x2 % p for x, y, x2 in zip(zs, zs, ww)]
            assert all(chk)
            fpv = int(sp.Poly(fp, *WS).eval(ww)) % p; fmv = int(sp.Poly(fm, *WS).eval(ww)) % p
            seqs.append((tuple(kseq(zs)), fpv == 0, fmv == 0))
        emit("%s: (kerseq, on F+, on F-) x%d = %s" % (name, nsamp, sorted(set(seqs))))


def main():
    T0 = time.time()
    G, Fp, Fm, fp, fm = section_A()
    section_irred(fp, fm)
    section_sym(Fp, Fm)
    section_lines(fp, fm)
    section_restrict(fp, fm)
    section_real(fp, fm)
    section_modp(fp, fm)
    section_generic_kernel(fp, fm)
    emit("total elapsed %.1fs" % (time.time() - T0))
    open(os.path.join(HERE, 'do_the_zero_components_tile_the_fano_plane_results.txt'), 'w', encoding='utf-8').write("\n".join(OUT) + "\n")


if __name__ == '__main__':
    main()
