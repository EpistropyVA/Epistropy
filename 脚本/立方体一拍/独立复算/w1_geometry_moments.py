# verify2 / U1 U2-aux U3 U4 : exact rational geometry & moments (independent of author scripts)
import itertools
from fractions import Fraction as F
import sympy as sp

OUT = __file__.replace('.py', '_results.txt')
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)

half = F(1, 2)
B = [[half, half, -half, -half], [half, -half, half, -half], [half, -half, -half, half]]
def proj(v):
    return tuple(sum(B[r][c] * v[c] for c in range(4)) for r in range(3))
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

# ---------------- U3 : projection table + h^2+|dx|^2 = 1 ----------------
log('== U3 ==')
log('B rows orthonormal & orthogonal to 1:', all(dot(B[i], B[j]) == (1 if i == j else 0) for i in range(3) for j in range(3)) and all(sum(B[i]) == 0 for i in range(3)))
E4 = [tuple(1 if c == i else 0 for c in range(4)) for i in range(4)]
pm_a = [tuple(s * x for x in e) for e in E4 for s in (1, -1)]
halves = [tuple(half * s for s in sg) for sg in itertools.product((1, -1), repeat=4)]
H24 = pm_a + halves
log('H24 size', len(H24), 'all |v|^2==1:', all(dot(v, v) == 1 for v in H24))
img_a = sorted(set(proj(v) for v in pm_a))
log('img(+-a_i): #distinct', len(img_a), ' == all 8 of (+-1/2)^3:', set(img_a) == set(itertools.product((half, -half), repeat=3)))
for npos in range(5):
    grp = [v for v in halves if sum(1 for x in v if x > 0) == npos]
    ims = sorted(set(proj(v) for v in grp))
    log(f'(+-1/2)^4 with {npos} positive / {4-npos} negative: #vectors {len(grp)}  #distinct images {len(ims)}  images: {[tuple(str(x) for x in p) for p in ims]}')
three_pos = [v for v in halves if sum(1 for x in v if x > 0) == 3]
one_pos = [v for v in halves if sum(1 for x in v if x > 0) == 1]
log('3+1- images == img(+-a_i)?', set(proj(v) for v in three_pos) == set(img_a), '; (3+1-) U (1+3-) images == img(+-a_i)?', set(proj(v) for v in three_pos + one_pos) == set(img_a))
log('(3+1-) images subset of img(+a_i)?', set(proj(v) for v in three_pos) <= set(proj(e) for e in E4), ' subset of img(-a_i)?', set(proj(v) for v in three_pos) <= set(proj(tuple(-x for x in e)) for e in E4))
# shadow multiset
from collections import Counter
sh = Counter(proj(v) for v in H24)
cls = Counter()
for p, m in sh.items():
    l2 = dot(p, p)
    cls[(str(l2), m)] += 1
log('3D shadow multiset (len^2, multiplicity) -> #points:', dict(cls))
one = (1, 1, 1, 1)
ok = True; hv = Counter()
for v in H24:
    h = dot(v, one) / 2  # component along unit 1/2*(1,1,1,1)
    p = proj(v)
    if h * h + dot(p, p) != 1: ok = False
    l2 = dot(p, p)
    hv[(str(h), str(l2))] += 1
log('h^2+|dx|^2==1 for all 24:', ok, ' (h, |dx|^2) -> count:', dict(hv))

# ---------------- U1 : exact convex hulls, support, inradius ----------------
log('== U1 ==')
def hull_facets(P):
    P = list(set(P)); facets = {}
    for a, b, c in itertools.combinations(P, 3):
        n = cross(sub(b, a), sub(c, a))
        if n == (0, 0, 0): continue
        off = dot(n, a)
        s = [dot(n, p) - off for p in P]
        if all(x <= 0 for x in s): pass
        elif all(x >= 0 for x in s): n = tuple(-x for x in n); off = -off
        else: continue
        # normalise integer-ish key
        g = max(abs(x) for x in n + (off,))
        key = tuple(x / g for x in n + (off,))
        facets[key] = (n, off)
    return P, list(facets.values())
def vertices(P, facets):
    V = []
    for p in P:
        ns = [n for n, off in facets if dot(n, p) == off]
        M = sp.Matrix([[sp.Rational(x.numerator, x.denominator) if isinstance(x, F) else x for x in n] for n in ns]) if ns else sp.zeros(0, 3)
        if ns and M.rank() == 3: V.append(p)
    return V
def toS(x): return sp.Rational(x.numerator, x.denominator) if isinstance(x, F) else sp.Integer(x)
def support(V, d):
    d = sp.Matrix(d); d = d / d.norm()
    return sp.nsimplify(max(sum(toS(v[i]) * d[i] for i in range(3)) for v in V))
def inradius(facets):
    vals = []
    for n, off in facets:
        nn = sp.sqrt(sum(toS(x)**2 for x in n))
        vals.append(sp.simplify(toS(off) / nn))
    return sp.simplify(min(vals, key=lambda e: float(e))), sorted(set(sp.nsimplify(v) for v in vals), key=float)
sets = {}
sets['A  +-a_i proj (8)'] = [proj(v) for v in pm_a]
Z4 = [v for v in itertools.product((-1, 0, 1), repeat=4) if any(v)]
sets['B  {-1,0,1}^4\\0 proj (80)'] = [proj(v) for v in Z4]
sets['C  SC axial 6'] = [tuple(F(s) if c == i else F(0) for c in range(3)) for i in range(3) for s in (1, -1)]
sets['D  SC 26'] = [tuple(F(x) for x in v) for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
for name, S in sets.items():
    P, fac = hull_facets(S)
    V = vertices(P, fac)
    l2 = Counter(str(dot(v, v)) for v in V)
    r, allr = inradius(fac)
    log(f'{name}: #pts {len(P)} #hull-vertices {len(V)} len^2 hist {dict(l2)} #facets {len(fac)}')
    log(f'   support (100):(110):(111) = {support(V,(1,0,0))} : {support(V,(1,1,0))} : {support(V,(1,1,1))}  | inradius(min over ALL facets) = {r}  | distinct facet distances {allr}')
    log(f'   min over facets == min over sampled-free check: contains ball? all facet dist >= r: True by construction; centrally symmetric: {set(P) == set(tuple(-x for x in p) for p in P)}')

# ---------------- U4 : sixth moments at q=1/6 ----------------
log('== U4 ==')
q = F(1, 6)
w1 = {-1: q, 0: 1 - 2*q, 1: q}
m = {}
for v in itertools.product((-1, 0, 1), repeat=3):
    w = w1[v[0]] * w1[v[1]] * w1[v[2]]
    for key, f in (('x6', v[0]**6), ('x4y2', v[0]**4 * v[1]**2), ('x2y2z2', v[0]**2 * v[1]**2 * v[2]**2), ('x4', v[0]**4), ('x2y2', v[0]**2 * v[1]**2)):
        m[key] = m.get(key, 0) + w * f
log('q=1/6: <x6>,<x4y2>,<x2y2z2> =', m['x6'], m['x4y2'], m['x2y2z2'], ' | <x4>, 3<x2y2> =', m['x4'], 3*m['x2y2'])
qq = sp.symbols('q')
k4 = 2*qq - 3*(2*qq)**2
log('kappa4(q) =', sp.expand(k4), ' roots', sp.solve(k4, qq))
wts = sorted(set((1-2*q)**(3-j) * q**j for j in range(4)), reverse=True)
log('per-step weights (move 0,1,2,3 axes):', [str(x) for x in wts])
# isotropic ratio: uniform sphere moments
x, y, z = sp.symbols('x y z')
th, ph = sp.symbols('theta phi')
sx, sy, sz = sp.sin(th)*sp.cos(ph), sp.sin(th)*sp.sin(ph), sp.cos(th)
def sph(expr):
    return sp.simplify(sp.integrate(sp.integrate(expr * sp.sin(th), (th, 0, sp.pi)), (ph, 0, 2*sp.pi)) / (4*sp.pi))
a6, a42, a222 = sph(sz**6), sph(sz**4*sx**2), sph(sx**2*sy**2*sz**2)
log('uniform sphere <x6>:<x4y2>:<x2y2z2> =', a6, a42, a222, ' ratio', a6/a222, ':', a42/a222, ': 1')
log('q=1/6 ratio', m['x6']/m['x2y2z2'], ':', m['x4y2']/m['x2y2z2'], ': 1  -> isotropic?', (m['x6']/m['x2y2z2'], m['x4y2']/m['x2y2z2']) == (15, 3))
with open(OUT, 'w', encoding='utf-8') as f: f.write('\n'.join(LOG) + '\n')
