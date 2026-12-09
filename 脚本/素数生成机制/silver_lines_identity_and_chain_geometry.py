"""Silver-line identity G(-3; r2,r2,t)=0 (exact over Q(sqrt2)), isolated d=3 member (Q(sqrt3)), hand examples,
and P9 (chain extra vs number of silver lines through a mod-p zero point).
Object: H(z1,z2,z3)=sum_R T(R) z1^R1 z2^R2 z3^R3 (7 nonzero T(R), R in {-1,0,1}^3), B=H+3I, G(-3;z)=coeff y^6 of charpoly(B) in y.
Usage: python this.py -> writes silver_lines_identity_and_chain_geometry_results.txt (P9 part reads jordan_chains_and_primitive_zero_tower_cache.json)."""
import os, sys, time, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import sympy as sp
from sympy import QQ, sqrt, Rational
from sympy.polys.matrices import DomainMatrix
import which_side_lights_frobenius_split_vs_inversion as W
import jordan_chains_and_primitive_zero_tower as J

OUT = []


def emit(s=""):
    print(s, flush=True)
    OUT.append(s)


TB = {R: DomainMatrix.from_Matrix(sp.Matrix(20, 20, lambda i, j: int(B[i, j]))) for R, B in W.T.items()}
tt = sp.symbols('t')


def zp(K, z, k):
    return z ** k if k >= 0 else (K.one / z) ** (-k)


def Hm(K, z1, z2, z3):
    M = DomainMatrix.zeros((20, 20), K)
    for R, B in TB.items():
        c = zp(K, z1, R[0]) * zp(K, z2, R[1]) * zp(K, z3, R[2])
        M = M + B.convert_to(K) * c
    return M


def Bm(K, z1, z2, z3):
    return Hm(K, z1, z2, z3) + DomainMatrix.eye(20, K) * K.from_sympy(sp.Integer(3))


def Gm3(K, z1, z2, z3):
    """G(-3;z) as element of K; asserts y^0..y^5 coeffs vanish (flatness)."""
    cp = Bm(K, z1, z2, z3).charpoly()[::-1]
    assert all(K.is_zero(c) for c in cp[:6]), "flatness violated"
    return cp[6]


def kerseq(K, z1, z2, z3, jmax=6):
    B = Bm(K, z1, z2, z3)
    P = B
    out = []
    for _ in range(jmax):
        out.append(20 - P.rank())
        P = P * B
    return out


def parts(K, c):
    """(a,b) with c = a + b*sqrt(d)."""
    e = sp.expand(K.to_sympy(c))
    s = [x for x in e.atoms(sp.Pow) if x.exp == Rational(1, 2)]
    if not s:
        return Rational(e), Rational(0)
    r = s[0]
    b = e.coeff(r)
    a = sp.expand(e - b * r)
    return Rational(a), Rational(b)


def interp(pts, vs, off):
    return sp.Poly(sp.polys.polyfuncs.interpolate([(a, v * a ** off) for a, v in zip(pts, vs)], tt), tt, domain='QQ')


def main():
    T0 = time.time()
    K2 = QQ.algebraic_field(sqrt(2))
    K3 = QQ.algebraic_field(sqrt(3))
    r2 = K2.from_sympy(3 + 2 * sqrt(2))
    r3 = K3.from_sympy(2 + sqrt(3))
    two2 = K2.from_sympy(sp.Integer(2))
    two3 = K3.from_sympy(sp.Integer(2))
    # ---------- A1 ----------
    emit("=== A1: silver identity G(-3; z1,z2,t) == 0 over Q(sqrt2) ===")
    t1 = time.time()
    DAP = 14  # a priori: G has degree 14 in entries of H (charpoly 20 - 6 factored), R3 in {-1,0,1} -> t-exponents in [-14,14]
    pts = [Rational(k, 1) if k % 3 else Rational(k, 7) for k in range(2, 2 + 2 * DAP + 1 + 4)]
    vals = [parts(K2, Gm3(K2, r2, two2, K2.from_sympy(t))) for t in pts]
    Pa = interp(pts[:2 * DAP + 1], [v[0] for v in vals[:2 * DAP + 1]], DAP)
    Pb = interp(pts[:2 * DAP + 1], [v[1] for v in vals[:2 * DAP + 1]], DAP)
    chk = all(Pa.eval(a) == v[0] * a ** DAP and Pb.eval(a) == v[1] * a ** DAP for a, v in zip(pts[2 * DAP + 1:], vals[2 * DAP + 1:]))
    nzi = sorted({i for P in (Pa, Pb) for i, c in enumerate(P.all_coeffs()[::-1]) if c != 0})
    Dem = max(abs(i - DAP) for i in nzi)
    emit("generic slice (r2,2,t) [G nonzero]: fit %d pts + %d check pts (all match: %s); Laurent t-exponents of G in [%d, %d] -> D_emp = %d (a priori D = %d)"
         % (2 * DAP + 1, 4, chk, min(nzi) - DAP, max(nzi) - DAP, Dem, DAP))
    D = DAP
    NV = 2 * D + 1 + 3
    vpts = []
    k = 1
    while len(vpts) < NV:
        vpts.append(Rational(k, 1) if k % 4 else Rational(-k, 5))
        k += 1
    assert len(set(vpts)) == NV
    fam = [("(r2,r2,t)", r2, r2), ("(r2,1/r2,t)", r2, K2.one / r2), ("(-r2,-r2,t)", -r2, -r2)]
    a1ok = True
    for name, a, b in fam:
        t1 = time.time()
        allz = True
        for t in vpts:
            g = Gm3(K2, a, b, K2.from_sympy(t))
            if not K2.is_zero(g):
                allz = False
                emit("  NONZERO at t=%s: %s" % (t, K2.to_sympy(g)))
                break
        emit("family %s: G=0 at %d distinct rational t (Laurent window [-%d,%d] has %d unknown coeffs; also >= D_emp+2 = %d): %s [%.1fs]"
             % (name, len(vpts), D, D, 2 * D + 1, Dem + 2, "ALL ZERO" if allz else "FAIL", time.time() - t1))
        a1ok &= allz
    gctl = Gm3(K2, r2, two2, K2.from_sympy(sp.Integer(3)))
    emit("control G(-3; r2,2,3) = %s (nonzero: %s)" % (K2.to_sympy(gctl), not K2.is_zero(gctl)))
    emit("A1 %s" % ("PASS" if a1ok else "FAIL"))
    # ---------- A2 ----------
    emit("")
    emit("=== A2: G(-3; r3,r3,t) over Q(sqrt3), exact interpolation ===")
    t1 = time.time()
    DD = 14
    pts3 = [Rational(k, 1) if k % 3 else Rational(k, 7) for k in range(2, 2 + 2 * DD + 1 + 6)]
    v3 = [parts(K3, Gm3(K3, r3, r3, K3.from_sympy(t))) for t in pts3]
    nfit = 2 * DD + 1
    Pa3 = interp(pts3[:nfit], [v[0] for v in v3[:nfit]], DD)
    Pb3 = interp(pts3[:nfit], [v[1] for v in v3[:nfit]], DD)
    chk3 = all(Pa3.eval(a) == v[0] * a ** DD and Pb3.eval(a) == v[1] * a ** DD for a, v in zip(pts3[nfit:], v3[nfit:]))
    emit("fit %d pts, %d extra check pts all match: %s" % (nfit, len(pts3) - nfit, chk3))
    expr = sp.expand(Pa3.as_expr() + sqrt(3) * Pb3.as_expr())
    zero = expr == 0
    emit("identically zero: %s" % zero)
    if not zero:
        cs = sp.Poly(Pa3.as_expr(), tt).all_coeffs()[::-1]
        cb = sp.Poly(Pb3.as_expr(), tt).all_coeffs()[::-1]
        n = max(len(cs), len(cb))
        cs += [0] * (n - len(cs))
        cb += [0] * (n - len(cb))
        low = next(i for i in range(n) if cs[i] != 0 or cb[i] != 0)
        hi = max(i for i in range(n) if cs[i] != 0 or cb[i] != 0)
        emit("G(t) = Q(t) / t^%d ; Laurent window of G: [%d, %d]" % (DD - low, low - DD, hi - DD))
        Q = sp.expand(sp.cancel(expr / tt ** low))
        emit("Q(t) = %s" % (Q,))
        fl = sp.factor_list(Q, extension=sqrt(3))
        emit("factor_list over Q(sqrt3): %s" % (fl,))
        for name, tv in [("r3", 2 + sqrt(3)), ("1/r3", 2 - sqrt(3)), ("-r3", -(2 + sqrt(3))), ("-1/r3", -(2 - sqrt(3)))]:
            val = sp.simplify(sp.expand(Q.subs(tt, tv)))
            mult = 0
            if val == 0:
                mult = next(m for m in range(1, 30) if sp.simplify(sp.expand(sp.diff(Q, tt, m).subs(tt, tv))) != 0)
            emit("  t=%s: Q = %s, root multiplicity %d" % (name, val, mult))
    emit("[A2 %.1fs]" % (time.time() - t1))
    # ---------- hand examples ----------
    emit("")
    emit("=== hand examples: dim ker B^j, j=1..6 ===")
    ex = [("(r2,r2,2)", K2, (r2, r2, two2), 8), ("(r2,2,2)", K2, (r2, two2, two2), 6),
          ("(r3,r3,r3)", K3, (r3, r3, r3), 7), ("(r3,r3,2)", K3, (r3, r3, two3), 6)]
    for name, K, zz, want in ex:
        ks = kerseq(K, *zz)
        emit("%s: dim ker B^j = %s ; dim ker B^3 = %d (expect %d) %s" % (name, ks, ks[2], want, "PASS" if ks[2] == want else "FAIL"))
    emit("[A+hand elapsed %.1fs]" % (time.time() - T0))
    # ---------- B: P9 ----------
    emit("")
    emit("=== B: P9 ===")
    t1 = time.time()
    cache = J.load()
    ctxs = {}
    table = {}
    viol = []
    total = 0
    ncell = 0
    for p in J.PS:
        for L in range(1, J.LMAX + 1):
            e = cache.get("%d,%d" % (p, L))
            if not e or e["N"] == 0 or e["f"] > 2:
                continue
            ncell += 1
            ctx = ctxs.setdefault(p, W.Ctx(p))
            r = ctx.r
            f = e["f"]
            h = (1, 0) if L == 1 else W.hroot(ctx, p, L, f)
            hp = [(1, 0)]
            for i in range(1, L):
                hp.append(W.f2mul(hp[-1], h, p, r))
            S = set()
            for a in range(p):
                for b in range(p):
                    x = (a, b)
                    x2 = W.f2mul(x, x, p, r)
                    for c in (6, -6):
                        if ((x2[0] - c * x[0] + 1) % p, (x2[1] - c * x[1]) % p) == (0, 0):
                            S.add(x)
            ns = np.array(list(itertools.product(range(L), repeat=3)), dtype=np.int64)
            zi = e["zidx"]
            ex_all = []
            for s in range(0, len(zi), 300):
                sel = zi[s:s + 300]
                Bg = J.Bmats(ctx, L, h, ns[sel], f)
                ex_all += [t[-1] - 6 for t in J.seq_types(Bg, f, p, ctx.invp)]
            # sanity: recomputed extras reproduce cached chain counts
            rc = {}
            for x in ex_all:
                rc[x] = rc.get(x, 0) + 1
            cc = {}
            for kk, v in e["chains"].items():
                x = int(kk.split(",")[-1]) - 6
                cc[x] = cc.get(x, 0) + v
            assert rc == cc, ("extra mismatch vs cache", p, L, rc, cc)
            for idx, extra in zip(zi, ex_all):
                nn = [int(v) for v in ns[idx]]
                zs = [hp[v] for v in nn]
                cnt = 0
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    if zs[i] in S and (zs[j] == zs[i] or zs[j] == W.f2inv(zs[i], p, r)):
                        cnt += 1
                table[(extra, cnt)] = table.get((extra, cnt), 0) + 1
                total += 1
                ok = (cnt == 0 and extra <= 1) or (cnt == 1 and extra == 2) or (cnt >= 2 and extra == 4)
                if not ok:
                    viol.append((p, L, tuple(nn), extra, cnt))
            print("cell", p, L, "done", flush=True)
    emit("cells with N>0 (f<=2) processed: %d ; total zero points %d ; recomputed extras match cached chain counts in every cell ; [%.1fs]" % (ncell, total, time.time() - t1))
    exs = sorted({k[0] for k in table})
    nsv = [0, 1, 2, 3]
    emit("contingency extra (rows) x n (cols):")
    emit("extra | " + " | ".join("n=%d" % n for n in nsv) + " | total")
    for x in exs:
        emit("%5d | " % x + " | ".join("%6d" % table.get((x, n), 0) for n in nsv) + " | %d" % sum(table.get((x, n), 0) for n in nsv))
    emit("col tot | " + " | ".join("%6d" % sum(table.get((x, n), 0) for x in exs) for n in nsv))
    emit("P9 %s (violations %d / %d zero points)" % ("HELD" if not viol else "FAIL", len(viol), total))
    vt = {}
    for v in viol:
        vt[(v[3], v[4])] = vt.get((v[3], v[4]), 0) + 1
    emit("violations by (extra,n): %s" % (sorted(vt.items()),))
    emit("violating points (p, L, coord idx (n1,n2,n3), extra, n):")
    for v in viol:
        emit("  %s" % (v,))
    emit("total elapsed %.1fs" % (time.time() - T0))
    open(os.path.join(HERE, "silver_lines_identity_and_chain_geometry_results.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
