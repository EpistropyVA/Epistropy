# verify2 / U5 U6 U7 U11 : exact symbolic (independent of author scripts)
import itertools
import sympy as sp

OUT = __file__.replace('.py', '_results.txt')
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)

I2 = sp.eye(2)
sx = sp.Matrix([[0, 1], [1, 0]]); sy = sp.Matrix([[0, -sp.I], [sp.I, 0]]); sz = sp.Matrix([[1, 0], [0, -1]])
sig = (sx, sy, sz)
def W(a, th):
    a = [sp.nsimplify(x) for x in a]
    return sp.cos(th) * I2 - sp.I * sp.sin(th) * (a[0]*sx + a[1]*sy + a[2]*sz)
kx, ky, kz, t, m = sp.symbols('k_x k_y k_z t m', real=True)
K = (kx, ky, kz)
def half_trace(M): return sp.simplify(sp.expand((M[0, 0] + M[1, 1]) / 2))

# ---------- U5a : along coordinate axis omega = k/2 exactly ----------
log('== U5a ==')
axes = [(1,0,0),(0,1,0),(0,0,1)]
for order in itertools.permutations(range(3)):
    U = I2
    for i in order: U = U * W(axes[i], K[i]/2)
    u = half_trace(U)
    ux = sp.simplify(u.subs({ky: 0, kz: 0}))
    # also check U is SU(2): det
    log(''.join('xyz'[i] for i in order), ': u =', sp.factor(sp.expand_trig(u)), '| along x-axis u =', ux, '| det U =', sp.simplify(U.det()))
# omega=k/2 along axis: u = cos(k/2) => omega = |k|/2 for |k|<=2pi  (cos omega = u, eigenvalues e^{-+i omega})

# ---------- U5b : mass coupling small-quantity expansion ----------
log('== U5b ==')
# D = [[n U, i m I],[i m I, n U^dag]]; first round has cos(phi) = n*u exactly; here: series of phi^2
eps = sp.symbols('epsilon', positive=True)
a, b, c = sp.symbols('a b c', real=True)
mu = sp.symbols('mu', positive=True)
for eps0 in (1, -1):
    u = sp.cos(eps*a/2)*sp.cos(eps*b/2)*sp.cos(eps*c/2) + eps0*sp.sin(eps*a/2)*sp.sin(eps*b/2)*sp.sin(eps*c/2)
    cphi = sp.sqrt(1 - (eps*mu)**2) * u
    # phi^2 = acos(cphi)^2 ; expand to eps^3 : use 1-cos = phi^2/2 - phi^4/24 ...
    one_minus = sp.series(1 - cphi, eps, 0, 5).removeO()
    # phi^2 = 2(1-c) + (1/3)(1-c)^2 + ...  (inverse of 1-cos x = x^2/2 - x^4/24): x^2 = 2y + y^2/3 + O(y^3)
    y = one_minus
    phi2 = sp.expand(sp.series(2*y + y**2/3, eps, 0, 5).removeO())
    log(f'eps0={eps0}: phi^2 =', sp.collect(phi2, eps))
log('  (eps scales both m and k: phi^2 = m^2 + |k|^2/4 + O(3) ; the eps^3 term is the +-k_xk_yk_z/4 chirality term)')
# numeric sanity of the closed form at one point vs acos
val = {a: 0.3, b: -0.2, c: 0.5, mu: 0.7, eps: 1e-2}
uu = (sp.cos(eps*a/2)*sp.cos(eps*b/2)*sp.cos(eps*c/2) + sp.sin(eps*a/2)*sp.sin(eps*b/2)*sp.sin(eps*c/2)).subs(val)
phi = sp.acos(sp.sqrt(1 - (0.7e-2)**2) * uu)
log('  numeric phi^2 =', sp.N(phi**2, 12), ' m^2+k^2/4 =', sp.N((0.7e-2)**2 + (0.3**2+0.2**2+0.5**2)*1e-4/4, 12))

# ---------- U5c : four-diagonal product order 1234 followed by its reverse : cubic term ----------
log('== U5c ==')
d = [(sp.Rational(1,2),)*3, (sp.Rational(1,2), -sp.Rational(1,2), -sp.Rational(1,2)), (-sp.Rational(1,2), sp.Rational(1,2), -sp.Rational(1,2)), (-sp.Rational(1,2), -sp.Rational(1,2), sp.Rational(1,2))]
def Wd(i, kk):
    di = d[i]; nrm = sp.sqrt(sum(x**2 for x in di))
    ah = [x / nrm for x in di]
    th = sum(di[j]*kk[j] for j in range(3)) / 2
    return sp.cos(th)*I2 - sp.I*sp.sin(th)*(ah[0]*sx + ah[1]*sy + ah[2]*sz)
def prod(order, kk):
    U = I2
    for i in order: U = U * Wd(i, kk)
    return U
kk = (t*a, t*b, t*c)
Uf = prod((0,1,2,3), kk); Ur = prod((3,2,1,0), kk)
V = Uf * Ur
trV = sp.expand(V[0, 0] + V[1, 1])
trVneg = sp.expand(trV.subs(t, -t))
log('Tr V(k) - Tr V(-k) == 0 (exact, symbolic direction):', sp.simplify(trV - trVneg) == 0)
# exact structural reason: V(-k) = V(k)^dag  (each W(-th) = W(th)^dag, V palindromic)
Vneg = prod((0,1,2,3), tuple(-x for x in kk)) * prod((3,2,1,0), tuple(-x for x in kk))
log('V(-k) == V(k)^dagger (exact):', sp.simplify(Vneg - V.H) == sp.zeros(2))
log('det V == 1:', sp.simplify(V.det()) == 1)
# per-beat omega^2 series for symbolic direction up to t^4
half_tr = trV / 2
s = sp.series(half_tr, t, 0, 6).removeO()
y = sp.expand(1 - s)
Om2 = sp.expand(sp.series(2*y + y**2/3, t, 0, 5).removeO())   # Omega^2 over two beats
per_beat = sp.expand(Om2 / 4)
for p in (2, 3, 4):
    log(f'  per-beat omega^2 t^{p} coeff:', sp.factor(per_beat.coeff(t, p)))
# forward product alone: cubic term
trF = sp.expand(Uf[0,0] + Uf[1,1])
sF = sp.series(trF/2, t, 0, 5).removeO(); yF = sp.expand(1 - sF)
OmF = sp.expand(sp.series(2*yF + yF**2/3, t, 0, 4).removeO())
log('  forward 1234 alone: t^2 coeff', sp.factor(OmF.coeff(t, 2)), '| t^3 coeff', sp.factor(OmF.coeff(t, 3)))
# palindrome of three-axis product xyz.zyx (same symmetry argument)
Ux = W((1,0,0), t*a/2) * W((0,1,0), t*b/2) * W((0,0,1), t*c/2)
Uz = W((0,0,1), t*c/2) * W((0,1,0), t*b/2) * W((1,0,0), t*a/2)
V3 = Ux * Uz
log('xyz.zyx: V(-k)==V(k)^dag:', sp.simplify(V3.subs(t, -t) - V3.H) == sp.zeros(2))

# ---------- U6 : Cl(0,3) on F2^3 corners ----------
log('== U6 ==')
def cl_mul(bv, cv):
    # e_b e_c for e_b = g1^{b1} g2^{b2} g3^{b3}, g_i^2 = -1, anticommuting
    sign = 1
    # move generators of c past those of b with higher index: count pairs (i in b, j in c, i > j)
    for i in range(3):
        for j in range(3):
            if bv[i] and cv[j] and i > j: sign = -sign
    for i in range(3):
        if bv[i] and cv[i]: sign = -sign     # g_i^2 = -1
    return sign, tuple((x + y) % 2 for x, y in zip(bv, cv))
even = [(0,0,0), (0,1,1), (1,0,1), (1,1,0)]
closed = all(cl_mul(p, q_)[1] in even for p in even for q_ in even)
squares = [cl_mul(p, p)[0] for p in even]
log('even-weight 4 points closed under product (up to sign):', closed, ' squares:', squares)
# quaternion check: i=011 (g2g3), j=101 (g1g3), k=110 (g1g2): ij = ?
for (n1, p), (n2, q_) in itertools.combinations(list(zip(['011','101','110'], even[1:])), 2):
    s_, r = cl_mul(p, q_)
    log(f'   e_{n1} e_{n2} = {s_:+d} e_{"".join(map(str,r))}')
# associativity sanity of sign function
assoc = all((lambda s1, r1: (lambda s2, r2: s1*s2)(*cl_mul(r1, z_)))(*cl_mul(x_, y_)) == (lambda s1, r1: (lambda s2, r2: s1*s2)(*cl_mul(x_, r1)))(*cl_mul(y_, z_)) for x_ in itertools.product((0,1), repeat=3) for y_ in itertools.product((0,1), repeat=3) for z_ in itertools.product((0,1), repeat=3))
log('sign function associative:', assoc)

# ---------- U7 : elastic constants ----------
log('== U7 ==')
ux, uy, uz = sp.symbols('u_x u_y u_z', real=True)
c11, c12, c44 = sp.symbols('c11 c12 c44')
uvec = sp.Matrix([ux, uy, uz])
PE = sp.eye(3) - sp.ones(3, 3) / 3
G = sp.diag(ux, uy, uz) * PE * sp.diag(ux, uy, uz)
u_ = [ux, uy, uz]
Chr = sp.zeros(3, 3)
for i in range(3):
    for j in range(3):
        if i == j: Chr[i, j] = c11*u_[i]**2 + c44*(sum(x**2 for x in u_) - u_[i]**2)
        else: Chr[i, j] = (c12 + c44)*u_[i]*u_[j]
eqs = []
for i in range(3):
    for j in range(3):
        e = sp.expand(Chr[i, j] - G[i, j])
        eqs += sp.Poly(e, ux, uy, uz).coeffs()
sol = sp.solve(eqs, [c11, c12, c44], dict=True)
log('cubic Christoffel == diag(u) P_E diag(u) entrywise  =>', sol)
if sol:
    s0 = sol[0]
    log('  bulk modulus (c11+2c12)/3 =', sp.simplify((s0[c11] + 2*s0[c12]) / 3), '; c11-c12 =', s0[c11]-s0[c12], '; c44 =', s0[c44])
# spectrum consistency: eigenvalues of G for unit u == compression of diag(u^2) to (111)-perp
n111 = sp.Matrix([1,1,1]) / sp.sqrt(3)
lam = sp.symbols('lambda')
cpG = sp.factor(sp.expand((G - lam*sp.eye(3)).det()))
log('  charpoly(G) =', cpG)

# ---------- U11 ----------
log('== U11 ==')
nn = sp.sqrt(1 - m**2)
log('m=1: cos phi = n*u = ', (nn).subs(m, 1), '* u  => phi = pi/2 for every k')
hbar, G_, cc = sp.symbols('hbar G c', positive=True)
tP = sp.sqrt(hbar*G_/cc**5); MP = sp.sqrt(hbar*cc/G_)
E = hbar*(sp.pi/2)/tP
log('E = hbar*(pi/2)/t_P ; E/(M_P c^2) =', sp.simplify(E/(MP*cc**2)))
M = sp.symbols('M', positive=True)
sol_red = sp.solve(sp.Eq(2*G_*M/cc**2, hbar/(M*cc)), M)
sol_full = sp.solve(sp.Eq(2*G_*M/cc**2, 2*sp.pi*hbar/(M*cc)), M)
log('r_s = reduced Compton hbar/(Mc): M/M_P =', [sp.simplify(x/MP) for x in sol_red], '| r_s = h/(Mc): M/M_P =', [sp.simplify(x/MP) for x in sol_full])
with open(OUT, 'w', encoding='utf-8') as f: f.write('\n'.join(LOG) + '\n')
