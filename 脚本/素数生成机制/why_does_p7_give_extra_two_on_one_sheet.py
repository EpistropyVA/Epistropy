"""Why do the p=7 zero points of G(-3;z) carry extra 2 on a single sheet (F+ or F-) off the silver lines?
Object: B(z) = H(z)+3I (20x20, T from which_side_lights_frobenius_split_vs_inversion), det(yI-B) = y^6 (G_6 + G_7 y + G_8 y^2 + ...),
G_6 = G(-3;z) = -64 F+ F- /(z1z2z3)^2.  G_k exact over Z: why_does_p7_give_extra_two_on_one_sheet_coeffs.py (cache json).
All G_k (k=6,7,8) are inversion-invariant Laurent polys with exponents in [-2,2] -> polynomials g_k(w), w_i = z_i+1/z_i.
Algebra used: stable dim ker B^j = algebraic multiplicity of eigenvalue 0 = 6 + ord_y  =>  extra>=2 <=> G_6=G_7=0 ; extra>=3 <=> also G_8=0.
Zero points: p in {5,7,11,13,17,19,23}, L<=24, f=ord_L(p)<=2, cache jordan_chains_and_primitive_zero_tower (same 20858 points as
silver_lines_identity_and_chain_geometry / do_the_zero_components_tile_the_fano_plane section F); kernel sequences recomputed here.

PRE-REGISTRATION (written before the run):
  P1  every p=7 zero point of G has extra >= 2.   FAIL cell: any p=7 point with extra = 1.
  P2  the p=7 single-sheet, silver-count-0, extra-2 points number 984 and all satisfy G_7 = 0 identically-by-content
      (i.e. p | content of G_7 restricted to its sheet), none is a singular point of its sheet mod 7.
      FAIL cell: count != 984, or a point with grad f = 0 mod 7.
  P3  "984 points all on the singular set of F- mod 7" (the instruction's example claim) -> expected FAIL (sing set mod 7 = one point).
FALSIFICATION ARM: the criterion "single sheet, n_silver = 0, and p | content(G_7|sheet)" applied at p = 5,11,13,17,19,23 must give 0 points,
  and the observed count of single-sheet n_silver=0 extra>=2 points at those p must be 0.  FAIL cell: any nonzero count.
Run: python why_does_p7_give_extra_two_on_one_sheet.py -> why_does_p7_give_extra_two_on_one_sheet_results.txt
"""
import os, sys, itertools, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import sympy as sp
import flint
import why_does_p7_give_extra_two_on_one_sheet_coeffs as C
import which_side_lights_frobenius_split_vs_inversion as W
import jordan_chains_and_primitive_zero_tower as J

OUT = []
def emit(s=""):
    print(s, flush=True); OUT.append(str(s))

z1, z2, z3, w1, w2, w3, w = sp.symbols('z1 z2 z3 w1 w2 w3 w')
ZS, WS = (z1, z2, z3), (w1, w2, w3)
PS = [5, 7, 11, 13, 17, 19, 23]


def to_w(d):
    P = sp.expand(sum(v * z1**(e[0]-12) * z2**(e[1]-12) * z3**(e[2]-12) for e, v in d.items()))
    Pl = sp.Poly(P, *ZS); res = 0
    for S in itertools.product((0, 1, 2), repeat=3):
        co = Pl.coeff_monomial(z1**(S[0]+2) * z2**(S[1]+2) * z3**(S[2]+2))
        term = co
        for i, s in enumerate(S):
            term *= {0: 1, 1: WS[i], 2: WS[i]**2 - 2}[s]
        res += term
    res = sp.expand(res)
    assert sp.expand(sp.cancel(res.subs({w1: z1+1/z1, w2: z2+1/z2, w3: z3+1/z3}) * (z1*z2*z3)**2) - P) == 0
    return res


def section_0():
    emit("=== 0: calibration (hand computation) ===")
    fp = 3*w1*w2*w3 - 8*(w1*w2+w1*w3+w2*w3) - 12*(w1+w2+w3) + 432
    d = sp.Poly(sp.expand(fp.subs({w1: w, w2: w, w3: w})), w).all_coeffs()
    hand = sp.Poly(sp.expand(3*(w-6)**2*(w+4)), w).all_coeffs()
    emit("f+(w,w,w) coeffs %s ; 3(w-6)^2(w+4) coeffs %s ; expected [3,-24,-36,432]" % (d, hand))
    assert d == hand == [3, -24, -36, 432], "CALIBRATION FAIL"
    emit("PASS")
    return fp


def section_A(fp):
    emit("")
    emit("=== A: exact G_6, G_7, G_8 in w-coordinates ===")
    c = C.load()
    g = {k: to_w(c[k]) for k in (6, 7, 8)}
    fm = sp.expand(-fp.subs({w1: -w1, w2: -w2, w3: -w3}, simultaneous=True))
    assert sp.expand(g[6] + 64*fp*fm) == 0
    emit("G_6 = -64 f+ f-  : True")
    for k in (7, 8):
        emit("G_%d = %s" % (k, sp.factor(g[k])))
        emit("   G_%d(-w) == G_%d(w): %s" % (k, k, sp.expand(g[k] - g[k].subs({w1: -w1, w2: -w2, w3: -w3}, simultaneous=True)) == 0))
    A = sp.expand(fp.coeff(w3, 1)); B = sp.expand(fp.coeff(w3, 0))
    N7 = sp.expand(sp.cancel(A**2 * g[7].subs(w3, -B/A)))
    N8 = sp.expand(sp.cancel(A**2 * g[8].subs(w3, -B/A)))
    K = sp.expand(sp.cancel(A * fm.subs(w3, -B/A)))
    emit("restriction to F+ (w3 = -B/A, A = %s, B = %s):" % (A, B))
    emit("   A^2 G_7|F+ = %s" % sp.factor(N7))
    emit("   A   f- |F+ = %s   (projection of F+ cap F-)" % sp.factor(K))
    c7 = sp.Poly(N7, w1, w2).content(); c8 = sp.Poly(N8, w1, w2).content()
    emit("   content(A^2 G_7|F+) = %s = %s ; content(A^2 G_8|F+) = %s = %s" % (c7, sp.factorint(c7), c8, sp.factorint(c8)))
    P6 = sp.expand((w1-6)*(w2-6)*(w3-6))
    Q, R = sp.div(sp.Poly(sp.expand(g[7]/96*30 + 7*P6*fm), *WS), sp.Poly(fp, *WS))
    emit("IDENTITY  30*(G_7/96) + 7*(w1-6)(w2-6)(w3-6)*f-  =  Q*f+ ,  remainder = %s ; Q in Z[w]: %s" % (R.as_expr(), all(x.is_integer for x in Q.coeffs())))
    emit("   Q = %s" % Q.as_expr())
    emit("   => on F+ :  G_7 = -(96*7/30) (w1-6)(w2-6)(w3-6) f-   (mirror: on F- : G_7 = -(96*7/30) (w1+6)(w2+6)(w3+6) f+)")
    Qm, Rm = sp.div(sp.Poly(sp.expand(g[7]/96*30 + 7*sp.expand((w1+6)*(w2+6)*(w3+6))*fp), *WS), sp.Poly(fm, *WS))
    emit("   mirror remainder = %s" % Rm.as_expr())
    emit("   on (w3-6) over F+: B+6A = %s" % sp.factor(B + 6*A))
    return g, fm, A, B, N7, N8, K


def mp(expr, p, names=('w1', 'w2', 'w3')):
    ctx = flint.nmod_mpoly_ctx.get(names, modulus=p)
    gens = [sp.Symbol(n) for n in names]
    d = {m: int(cf) % p for m, cf in sp.Poly(expr, *gens).terms()}
    return ctx.from_dict({m: v for m, v in d.items() if v}), ctx


def section_B(fp, fm, A, B, N7, N8, K):
    emit("")
    emit("=== B: sheets mod p — factorization, gcd(A,B) (w-space abs. irreducibility), singular set, restricted G_7 / G_8 ===")
    emit("cols: p | f+ mod p factors over F_p | deg gcd(A,B) | sing ideal of V(f+) (lex Groebner) | A^2 G_7|F+ mod p | A^2 G_8|F+ mod p factors")
    for p in PS:
        F, _ = mp(fp, p)
        fac = F.factor()
        a, _ = mp(A, p); b, _ = mp(B, p)
        gd = a.gcd(b)
        Gb = sp.groebner([fp, sp.diff(fp, w1), sp.diff(fp, w2), sp.diff(fp, w3)], *WS, modulus=p, order='lex').exprs
        n7, _ = mp(N7, p, ('w1', 'w2')); n8, _ = mp(N8, p, ('w1', 'w2'))
        s7 = '0 (identically)' if n7.is_zero() else str(n7.factor()[1].__len__()) + ' factors ' + str([(str(q), m) for q, m in n7.factor()[1]])
        s8 = '0' if n8.is_zero() else str([(str(q), m) for q, m in n8.factor()[1]])
        emit("p=%2d | %s | %d | %s | %s | %s" % (p, [(str(q), m) for q, m in fac[1]], gd.total_degree() if not gd.is_zero() else -1, Gb, s7, s8))


# ------------- points -------------
def f2ev(poly_terms, ww, p, r):
    acc = (0, 0)
    for mon, co in poly_terms:
        term = (int(co) % p, 0)
        for i, k in enumerate(mon):
            for _ in range(k):
                term = W.f2mul(term, ww[i], p, r)
        acc = ((acc[0] + term[0]) % p, (acc[1] + term[1]) % p)
    return acc


def section_C(fp, fm, g, A):
    emit("")
    emit("=== C: all zero points p<=23 (L<=24, f<=2): kernel sequences recomputed, sheet, silver count n, G_7/G_8 values ===")
    cache = J.load()
    polys = {'f+': fp, 'f-': fm, 'G7': g[7], 'G8': g[8]}
    for i in range(3):
        polys['df+/dw%d' % (i+1)] = sp.diff(fp, WS[i]); polys['df-/dw%d' % (i+1)] = sp.diff(fm, WS[i])
    terms = {k: sp.Poly(v, *WS).terms() for k, v in polys.items()}
    Aw = {}
    for (i, j) in ((0, 1), (0, 2), (1, 2)):
        Aw[(i, j)] = sp.Poly(A.subs({w1: WS[i], w2: WS[j]}, simultaneous=True), *WS).terms()
    rows = []
    t0 = time.time()
    for p in PS:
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
            S6 = {(6 % p, 0), (-6 % p, 0)}
            ns_all = list(itertools.product(range(L), repeat=3))
            sel = np.array([ns_all[i] for i in e["zidx"]], dtype=np.int64)
            seqs = []
            for s in range(0, len(sel), 300):
                seqs += J.seq_types(J.Bmats(ctx, L, h, sel[s:s+300], f), f, p, ctx.invp)
            for nn, sq in zip(sel, seqs):
                nn = tuple(int(x) for x in nn)
                zs = [hp[v] for v in nn]; ww = [wv[v] for v in nn]
                cnt = 0
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    if ww[i] in S6 and (zs[j] == zs[i] or zs[j] == W.f2inv(zs[i], p, r)):
                        cnt += 1
                v = {k: f2ev(t, ww, p, r) == (0, 0) for k, t in terms.items()}
                onp, onm = v['f+'], v['f-']
                assert onp or onm
                comp = 'both' if onp and onm else ('F+' if onp else 'F-')
                sgn = '+' if onp and not onm else '-'
                sing = all(v['df%s/dw%d' % (sgn, i+1)] for i in range(3)) if comp != 'both' else None
                extra = sq[-1] - 6
                # special lines: A(w_i,w_j)=0 for some pair (fiber of the sheet over (w_i,w_j) degenerate), face diag, (+-4,+-4) lines
                Az = any(f2ev(Aw[ij], ww, p, r) == (0, 0) for ij in Aw) if comp == 'F+' else \
                     any(f2ev(Aw[ij], [((-x[0]) % p, (-x[1]) % p) for x in ww], p, r) == (0, 0) for ij in Aw)
                face = any(ww[i] == ww[j] and ww[k] == (2 % p, 0) for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)))
                r3l = any(ww[i] == ww[j] and ww[i] in ((4 % p, 0), (-4 % p, 0)) for i, j in ((0, 1), (0, 2), (1, 2)))
                rows.append(dict(p=p, L=L, n=nn, ww=ww, seq=sq, extra=extra, comp=comp, cnt=cnt, G7=v['G7'], G8=v['G8'],
                                 sing=sing, Az=Az, face=face, r3l=r3l))
    emit("points: %d  [%.1fs]" % (len(rows), time.time() - t0))
    # consistency of algebra: extra>=2 <=> G7=0 ; extra>=3 <=> G7=G8=0
    bad2 = sum(1 for x in rows if (x['extra'] >= 2) != x['G7'])
    bad3 = sum(1 for x in rows if (x['extra'] >= 3) != (x['G7'] and x['G8']))
    emit("check extra>=2 <=> G_7=0 : violations %d / %d ; extra>=3 <=> G_7=G_8=0 : violations %d" % (bad2, len(rows), bad3))
    emit("")
    emit("per p: #points, #extra=1, and single-sheet n=0 extra>=2 counts by extra")
    for p in PS:
        R = [x for x in rows if x['p'] == p]
        ss = [x for x in R if x['comp'] != 'both' and x['cnt'] == 0 and x['extra'] >= 2]
        dist = {}
        for x in ss:
            dist[x['extra']] = dist.get(x['extra'], 0) + 1
        emit("  p=%2d  N=%5d  extra=1: %5d  single-sheet n=0 extra>=2: %4d %s" % (p, len(R), sum(1 for x in R if x['extra'] == 1), len(ss), dict(sorted(dist.items()))))
    return rows


def section_D(rows):
    emit("")
    emit("=== D: p=7 contingency (all p=7 zero points) ===")
    R = [x for x in rows if x['p'] == 7]
    tab = {}
    for x in R:
        k = (x['comp'], x['cnt'], x['extra'], x['seq'][:3])
        tab[k] = tab.get(k, 0) + 1
    emit("(sheet, n_silver, extra, dim ker B^1..3) : count")
    for k in sorted(tab, key=str):
        emit("  %s : %d" % (k, tab[k]))
    S = [x for x in R if x['comp'] != 'both' and x['cnt'] == 0 and x['extra'] == 2]
    emit("")
    emit("the extra-2 single-sheet n=0 set at p=7: %d points (F+ %d, F- %d)" % (len(S), sum(x['comp'] == 'F+' for x in S), sum(x['comp'] == 'F-' for x in S)))
    emit("  singular on its sheet mod 7: %d ; on A(w_i,w_j)=0 [w3-root at infinity] : %d ; on face diag (w,w,2): %d ; on (+-4,+-4,t) lines: %d"
         % (sum(bool(x['sing']) for x in S), sum(x['Az'] for x in S), sum(x['face'] for x in S), sum(x['r3l'] for x in S)))
    seqd = {}
    for x in S:
        seqd[x['seq']] = seqd.get(x['seq'], 0) + 1
    emit("  kernel sequences: %s" % seqd)
    E3 = [x for x in R if x['comp'] != 'both' and x['cnt'] == 0 and x['extra'] == 3]
    emit("p=7 extra-3 single-sheet n=0: %d ; all have G_8=0: %s" % (len(E3), all(x['G8'] for x in E3)))
    # comparison: kernel sequence of extra-2 'both' points at other p
    for p in (5, 11, 13, 19, 23):
        d = {}
        for x in rows:
            if x['p'] == p and x['extra'] == 2 and x['cnt'] == 0:
                d[(x['comp'], x['seq'])] = d.get((x['comp'], x['seq']), 0) + 1
        emit("  p=%d extra-2 n=0: (sheet, kernel seq) %s" % (p, d))
    return S


def section_E(rows, S):
    emit("")
    emit("=== E: pre-registration and falsification arm ===")
    R7 = [x for x in rows if x['p'] == 7]
    p1 = sum(1 for x in R7 if x['extra'] == 1)
    emit("P1 every p=7 zero point has extra>=2 : #extra=1 at p=7 = %d -> %s" % (p1, 'PASS' if p1 == 0 else 'FAIL'))
    p2 = len(S) == 984 and all(x['G7'] for x in S) and not any(x['sing'] for x in S)
    emit("P2 984 points, all G_7=0, none singular on its sheet : count %d, singular %d -> %s" % (len(S), sum(bool(x['sing']) for x in S), 'PASS' if p2 else 'FAIL'))
    p3 = all(x['sing'] for x in S)
    emit("P3 (expected FAIL) all 984 on singular set of their sheet mod 7 : %s" % ('PASS' if p3 else 'FAIL (as expected)'))
    emit("ARM criterion 'single sheet & n=0 & p | content(A^2 G_7|sheet)=2^4*7*...' at p in {5,11,13,17,19,23}:")
    for p in (5, 11, 13, 17, 19, 23):
        crit = 0 if 112 % p else sum(1 for x in rows if x['p'] == p and x['comp'] != 'both' and x['cnt'] == 0)
        obs = sum(1 for x in rows if x['p'] == p and x['comp'] != 'both' and x['cnt'] == 0 and x['extra'] >= 2)
        emit("   p=%2d criterion predicts %d ; observed single-sheet n=0 extra>=2 = %d -> %s" % (p, crit, obs, 'PASS' if crit == obs == 0 else 'FAIL'))


def main():
    T0 = time.time()
    fp = section_0()
    g, fm, A, B, N7, N8, K = section_A(fp)
    section_B(fp, fm, A, B, N7, N8, K)
    rows = section_C(fp, fm, g, A)
    S = section_D(rows)
    section_E(rows, S)
    emit("total elapsed %.1fs" % (time.time() - T0))
    open(os.path.join(HERE, 'why_does_p7_give_extra_two_on_one_sheet_results.txt'), 'w', encoding='utf-8').write("\n".join(OUT) + "\n")


if __name__ == '__main__':
    main()
