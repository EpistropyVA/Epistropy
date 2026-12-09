"""g(z)=G(-3;z,z,z) on the body diagonal: exact interpolation, factorization over Q,
per-factor kernel sequences dim ker (H(z0)+3I)^j, mod-7 cross-check.
Run: python diagonal_polynomial_factorization.py  -> writes *_results.txt (cache: *_cache.json)."""
import sys, io, json, os, time, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
from sympy import Rational, QQ, Poly, symbols, sqrt
from sympy.polys.matrices import DomainMatrix
import prime_generation_L_scan as P

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'diagonal_polynomial_factorization_cache.json')
UPSTREAM = os.path.join(HERE, 'jordan_chains_and_primitive_zero_tower_cache.json')
T = P.build_transfer_blocks_L3()
A = {}; Adm = {}; CACHE_ACTIVE = [CACHE]


def set_line(e):
    """A[k] = sum_{R.e = k} T(R), integer 20x20. e=(1,1,1) body diag; (1,1,0),(1,0,1) face diag; (1,0,0) axis."""
    global A, Adm
    A = {}
    for R, blk in T.items():
        m = sp.Matrix(20, 20, lambda i, j: int(round(blk[i, j])))
        k = sum(a * b for a, b in zip(R, e))
        A[k] = A.get(k, sp.zeros(20, 20)) + m
    Adm = {k: DomainMatrix.from_Matrix(m).convert_to(QQ) for k, m in A.items()}
    CACHE_ACTIVE[0] = CACHE if tuple(e) == (1, 1, 1) else CACHE.replace('_cache', '_cache_line%d%d%d' % tuple(e))
    return max(abs(k) for k in A)


set_line((1, 1, 1))
I20 = DomainMatrix.eye(20, QQ)
z, w = symbols('z w')


def g_at(zv):
    """G(-3;zv) = coeff of y^6 in charpoly(B), B=H(zv)+3I; asserts y^0..y^5 coeffs vanish
    (i.e. (x+3)^6 divides exactly, remainder 0)."""
    M = DomainMatrix.zeros((20, 20), QQ)
    q = QQ(zv.p, zv.q)
    for s, d in Adm.items():
        M = M + d * (q ** s)
    cp = (M + I20 * QQ(3)).charpoly()[::-1]
    assert all(c == 0 for c in cp[:6]), ('remainder nonzero', zv)
    return Rational(int(cp[6].numerator), int(cp[6].denominator))

def stage1(NPTS=110):
    cache = json.load(open(CACHE_ACTIVE[0])) if os.path.exists(CACHE_ACTIVE[0]) else {}
    pts = [Rational(k, 1) if k % 3 else Rational(k, 7) for k in range(2, 2 + NPTS)]
    for zv in pts:
        if str(zv) not in cache:
            cache[str(zv)] = str(g_at(zv))
    json.dump(cache, open(CACHE_ACTIVE[0], "w"))
    return sorted(((Rational(k), Rational(v)) for k, v in cache.items()), key=lambda t: t[0])


def stage2(pts, emit, OFF=42):
    """Laurent exponents of g lie in [-42,42] a priori => f=z^42 g polynomial deg<=84; fit on 90 pts, check on rest."""
    nf = 2 * OFF + 2; fit, chk = pts[:nf], pts[nf:]
    Pl = Poly(sp.polys.polyfuncs.interpolate([(a, b * a ** OFF) for a, b in fit], z), z, domain='QQ')
    ok = [Pl.eval(a) == b * a ** OFF for a, b in chk]
    emit("interp: fit pts %d, check pts %d, all match: %s, deg of z^OFF*g = %d" % (nf, len(chk), all(ok), Pl.degree()))
    co = Pl.all_coeffs()[::-1]
    low = next(i for i, c in enumerate(co) if c != 0)
    Q = Poly(sp.cancel(Pl.as_expr() / z ** low), z, domain='QQ')
    emit("g(z) = Qt(z) / z^%d   (z^%d cancelled)" % (OFF - low, low))
    return Q


def wform(p):
    p = Poly(p, z); d = p.degree(); c = p.all_coeffs()
    rec, anti = c == c[::-1], c == [-x for x in c[::-1]]
    if not (rec or anti): return d, 'no', None
    kind = 'yes' if rec else 'anti'
    if d % 2: return d, kind, None
    h = d // 2; res = 0; rem = p.as_expr()
    for k in range(h, -1, -1):
        co = Poly(rem, z).coeff_monomial(z ** (h + k))
        res += co * w ** k
        rem = sp.expand(rem - co * z ** h * (z + 1 / z) ** k)
    return d, kind, sp.factor(res)


def ker_seq(zval, J=5):
    """exact dim ker B^j, j=1..J, B=H(zval)+3I over Q(zval)."""
    K = QQ.algebraic_field(zval) if not sp.sympify(zval).is_Rational else QQ
    zk = K.from_sympy(sp.sympify(zval))
    M = DomainMatrix.zeros((20, 20), K)
    for s, d in A.items():
        M = M + DomainMatrix.from_Matrix(d).convert_to(K) * (zk ** s if s >= 0 else (K.one / zk) ** (-s))
    B = M + DomainMatrix.eye(20, K) * K.from_sympy(sp.Integer(3))
    Pm = B; res = []
    for _ in range(J):
        res.append(20 - Pm.rank()); Pm = Pm * B
    return res


def quad_root(fac):
    a, b, c = Poly(fac, z).all_coeffs()
    return sp.simplify((-b + sqrt(b * b - 4 * a * c)) / (2 * a))


def line_factor(e, emit):
    mx = set_line(e); OFF = 14 * mx
    emit("=== line e=%s (H(z)=sum_R T(R) z^(R.e)), OFF=%d ===" % (e, OFF))
    Q = stage2(stage1(2 * OFF + 2 + 20), emit, OFF)
    emit("Qt degree %d ; coeffs high->low: %s" % (Q.degree(), Q.all_coeffs()))
    emit("leading %s ; trailing %s ; Qt(1)=%s" % (Q.LC(), Q.all_coeffs()[-1], Q.eval(1)))
    fl = sp.factor_list(Q.as_expr())
    emit("factor_list: %s" % (fl,))
    emit("--- factor table: factor | mult | deg | reciprocal | w-form | root | dim ker B^j j=1..5 ---")
    for fac, m in fl[1]:
        d, rec, wf = wform(fac)
        r = quad_root(fac) if d == 2 else sp.CRootOf(Poly(fac, z), 0)
        try:
            ks = ker_seq(r)
        except Exception as ex:
            ks = 'ERR %r' % (ex,)
        emit("%s | %d | %d | %s | %s | %s | %s" % (fac, m, d, rec, wf, r, ks))
    return Q, fl


def mode_lines():
    out = []
    def emit(s): print(s); out.append(s)
    res = {}
    for name, e in [('a', (1, 1, 0)), ('c', (1, 0, 1)), ('b', (1, 0, 0))]:
        emit("## " + name); t = time.time()
        res[name] = line_factor(e, emit); emit("elapsed %.1fs" % (time.time() - t))
    def hasw(fl, c): return any(Poly(f, z) in (Poly(z**2 - c*z + 1, z), Poly(z**2 + c*z + 1, z)) for f, m in fl[1])
    (Qa, fa), (Qc, fc), (Qb, fb) = res['a'], res['c'], res['b']
    P6 = hasw(fa, 6) and not hasw(fa, 4); P7 = not hasw(fb, 6) and not hasw(fb, 4)
    same = Qa == Qc
    g1 = [Qa.eval(1), Qc.eval(1), Qb.eval(1)]
    head = "P6 %s | P7 %s | control(c)==(a) %s | Qt(1) a,c,b = %s, body=7077888 (Qt(1)=Laurent g(1)) -> agree: %s" % (
        "PASS" if P6 else "FAIL", "PASS" if P7 else "FAIL", "PASS" if same else "FAIL", g1, len(set(g1 + [7077888])) == 1)
    print(head)
    with open(os.path.join(HERE, 'diagonal_polynomial_factorization_results.txt'), 'a', encoding='utf-8') as f:
        f.write("\n=== ROUND 2: symmetry lines (x=-3) ===\n" + head + "\n" + "\n".join(out) + "\n")


def main():
    t0 = time.time(); out = []
    def emit(s): print(s); out.append(s)
    pts = stage1()
    Q = stage2(pts, emit)
    emit("Qt degree %d ; coeffs high->low: %s" % (Q.degree(), Q.all_coeffs()))
    emit("leading %s ; trailing %s" % (Q.LC(), Q.all_coeffs()[-1]))
    fl = sp.factor_list(Q.as_expr())
    emit("factor_list: %s" % (fl,))
    emit("--- factor table: factor | mult | deg | reciprocal | w-form | root | dim ker B^j j=1..5 ---")
    for fac, m in fl[1]:
        d, rec, wf = wform(fac); r = quad_root(fac)
        emit("%s | %d | %d | %s | %s | %s | %s" % (fac, m, d, rec, wf, r, ker_seq(r)))
    emit("--- calibration points ---")
    for name, zz in [("3+2sqrt2", 3 + 2 * sqrt(2)), ("-(3+2sqrt2)", -(3 + 2 * sqrt(2))), ("2", sp.Integer(2)),
                     ("1+sqrt2", 1 + sqrt(2)), ("1", sp.Integer(1))]:
        emit("z=%s : %s ; Qt(z)=%s" % (name, ker_seq(zz), sp.simplify(Q.as_expr().subs(z, zz))))
    Q7 = Poly(Q.as_expr(), z, modulus=7)
    r3 = [a for a in (1, 2, 4) if Q7.eval(a) % 7 == 0]
    emit("mod 7: Qt = %s ; roots in mu3={1,2,4}: %s (count %d)" % (Q7.as_expr(), r3, len(r3)))
    zi = set(json.load(open(UPSTREAM))['7,3']['zidx'])
    ns = list(itertools.product(range(3), repeat=3))
    diag = [ns.index((n, n, n)) for n in range(3)]
    dz = [i for i in diag if i in zi]
    emit("upstream 7,3: diagonal idx %s, in zidx %s (count %d) -> %s" % (
        diag, dz, len(dz), "CONSISTENT" if len(dz) == len(r3) else "INCONSISTENT"))
    emit("elapsed %.1fs" % (time.time() - t0))
    open(os.path.join(HERE, 'diagonal_polynomial_factorization_results.txt'), 'w', encoding='utf-8').write("\n".join(out) + "\n")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'lines':
        mode_lines()
    else:
        main()
