"""does_the_metric_side_see_eps_or_det3_or_sgn_pi.py

What it computes: for a table of METRIC quantities (R^4 with rho_eps, R^3 with O_h via T), the
transformation under all 48 elements of O_h: one-dimensional quantities -> character, compared
with det3, eps, sgn pi; multi-dimensional tensors -> value on the centre element (-id / -I) and
decomposition into O_h irreps. Exact arithmetic (python ints, sympy for 4th roots).

Scope: metric transformation only. Homology / Lefschetz / H_0 readings are out of scope.
Convention: a quantity Q(C) of a configuration C (or a function f(x)); its character chi(g) is
defined by Q(gC) = chi(g) Q(C) for all C (resp. f(rho x) = chi(g) f(x) for all x).

Pre-registered predictions (written before the run):
 Q1  every polynomial / tensor entry: value on centre == (-1)^degree.            FAIL cell: any
     polynomial entry with centre value != (-1)^degree.
     Degree does NOT fix the full character: degree 4 holds both sgn pi (vol4) and trivial (prod x);
     degree 3 holds both det3 (tetra volume) and eps (xyz).                      FAIL cell: the two
     degree-4 (or degree-3) entries come out with equal characters.
     Expected break of the *degree* reading (not of the parity reading): AM/GM ratio is homogeneous
     of degree 0 yet odd under x -> -x once extended to the negative orthant -> centre value -1.
 Q2  h(x) = x.1/2: h(rho x) = eps(g) h(x) on 48/48; agrees with det3 on 24/48 only.
     FAIL cell: 1^T rho != eps 1^T for some g, or chi == det3 on 48/48.
 Q3  observer at o = s t_j, "which side of the origin" = sign(o_x o_y o_z) = s: character eps on
     48/48 for all 8 positions, independent of j. Fixed-frame side sign(o . t_1) is NOT an O_h
     character (depends on j); on the line stabiliser D3d it is eps|. Oriented face normal (axial)
     restricted to D3d carries sgn pi|; observed winding carries det3.
     FAIL cell: side character == det3 or sgn pi.
 Falsification arm (t2 -> (-1,1,1)): h'(x) = x.1/2 in the new coordinates is a rho'-eigenfunction
     only for the 12 g with pi(2)=2 (with eigenvalue eps); 36/48 not eigen. The kernel line
     D.1 = (1,-1,1,1) still carries eps on 48/48.   FAIL cell (of this prediction): h' eigen 48/48.
"""
import itertools
from fractions import Fraction
import sympy as sp

OUT = __file__.replace('.py', '_results.txt')
lines = []
def rep(tag, ok, msg=""):
    s = f"[{'PASS' if ok else 'FAIL'}] {tag}" + (f"  -- {msg}" if msg else "")
    print(s); lines.append(s)
def note(s):
    print(s); lines.append(s)

# ---------- linear algebra on int lists ----------
def mm(A, B): return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
def mv(A, v): return [sum(A[i][k]*v[k] for k in range(len(v))) for i in range(len(A))]
def tr(A): return sum(A[i][i] for i in range(len(A)))
def det(A):
    return int(sp.Matrix(A).det())
def dot(a, b): return sum(x*y for x, y in zip(a, b))
def cross(a, b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def neg(v): return [-x for x in v]
def sub(a, b): return [x-y for x, y in zip(a, b)]
def T_(A): return [list(r) for r in zip(*A)]

# ---------- O_h ----------
Oh = []
for p in itertools.permutations(range(3)):
    for s in itertools.product([1, -1], repeat=3):
        M = [[0]*3 for _ in range(3)]
        for i in range(3): M[p[i]][i] = s[i]
        Oh.append(M)
assert len(Oh) == 48
NEGI = [[-1,0,0],[0,-1,0],[0,0,-1]]

def lift(g, axes):
    """signed 4x4 matrix R with g t_i = R[j][i] t_j"""
    R = [[0]*4 for _ in range(4)]
    for i in range(4):
        w = mv(g, axes[i])
        for j in range(4):
            if w == axes[j]: R[j][i] = 1
            if w == neg(axes[j]): R[j][i] = -1
    assert all(sum(abs(R[j][i]) for j in range(4)) == 1 for i in range(4))
    return R

t = [[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]
rho = {id(g): lift(g, t) for g in Oh}
def RHO(g): return rho[id(g)]

# characters, each derived independently
def det3(g): return int(det(g))
def eps(g):  # uniform sign of rho_eps(g)
    R = RHO(g); sgns = {R[j][i] for i in range(4) for j in range(4) if R[j][i] != 0}
    assert len(sgns) == 1; return sgns.pop()
def sgnpi(g): return int(det([[abs(x) for x in r] for r in RHO(g)]))
rep("setup: rho_eps uniform-sign signed perm on 48/48, det3 == eps*sgn pi", all(det3(g) == eps(g)*sgnpi(g) for g in Oh))
rep("setup: rho_eps(-I) == -id_4 (centre -> centre)", RHO(NEGI_ := [g for g in Oh if g == NEGI][0]) == [[-1 if i == j else 0 for j in range(4)] for i in range(4)])

CH = {"1": lambda g: 1, "det3": det3, "eps": eps, "sgnpi": sgnpi}
def name_char(chi):
    hits = [k for k, f in CH.items() if all(chi(g) == f(g) for g in Oh)]
    return hits[0] if hits else "none"
def agree(chi, f): return sum(chi(g) == f(g) for g in Oh)

# ---------- O_h irreps (characters) ----------
def xyz_sign(g):  # product of nonzero entries
    pr = 1
    for r in g:
        for x in r:
            if x: pr *= x
    return pr
def chi_T2g(g):  # action on {yz,zx,xy}
    s = 0
    for i, j in [(1,2),(2,0),(0,1)]:
        ci = [r[i] for r in g]; cj = [r[j] for r in g]
        a = [k for k in range(3) if ci[k]][0]; b = [k for k in range(3) if cj[k]][0]
        if {a, b} == {i, j}: s += ci[a]*cj[b]
    return s
def chi_sym2(chi_g, chi_g2): return (chi_g**2 + chi_g2)//2
IRR = {
 "A1g": lambda g: 1, "A2g": lambda g: sgnpi(g), "A1u": det3, "A2u": xyz_sign,
 "T1u": lambda g: tr(g), "T1g": lambda g: det3(g)*tr(g),
 "T2g": chi_T2g, "T2u": lambda g: det3(g)*chi_T2g(g),
}
IRR["Eg"] = lambda g: chi_sym2(tr(g), tr(mm(g, g))) - 1 - chi_T2g(g)
IRR["Eu"] = lambda g: det3(g)*IRR["Eg"](g)
dims = {k: f(Oh[0]) for k, f in IRR.items()}
rep("irreps: 10 classes, sum dim^2 == 48 and orthonormal",
    sum(d*d for d in dims.values()) == 48 and all(sum(IRR[a](g)*IRR[b](g) for g in Oh) == (48 if a == b else 0) for a in IRR for b in IRR))
rep("eps == A2u (xyz) char, sgn pi == A2g", all(eps(g) == xyz_sign(g) for g in Oh))
def decomp(chi):
    out = []
    for k, f in IRR.items():
        m = Fraction(sum(chi(g)*f(g) for g in Oh), 48)
        assert m.denominator == 1
        if m: out.append(f"{'' if m == 1 else int(m)}{k}")
    return "+".join(out)

def ext_chars(chi_g, chi_g2, chi_g3, chi_g4):
    e1 = chi_g; p2, p3, p4 = chi_g2, chi_g3, chi_g4
    L2 = (e1**2 - p2)//2
    L3 = Fraction(e1**3 - 3*e1*p2 + 2*p3, 6)
    S2 = (e1**2 + p2)//2
    return L2, int(L3), S2
def pw(A, k):
    R = A
    for _ in range(k-1): R = mm(R, A)
    return R

TABLE = []  # rows: (side, name, definition, degree, symmetry, transform)
def row(*r): TABLE.append(r)

# ========================= R^4 side =========================
one = [1,1,1,1]
# h
chi_h = lambda g: eps(g) if mv(T_(RHO(g)), one) == [eps(g)]*4 else 0
ok_h = all(mv(T_(RHO(g)), one) == [eps(g)*1]*4 for g in Oh)
rep("Q2: 1^T rho_eps(g) == eps(g) 1^T on 48/48 (so h(rho x) = eps h(x) for all x)", ok_h)
rep("Q2: h character != det3 (agrees on exactly 24/48)", agree(chi_h, det3) == 24, f"agree {agree(chi_h, det3)}/48")
# sign of h on integer test points
pts = [list(p) for p in itertools.product(range(-2, 3), repeat=4) if sum(p) != 0]
def sgn(x): return (x > 0) - (x < 0)
ok_sh = all(sgn(sum(mv(RHO(g), x))) == eps(g)*sgn(sum(x)) for g in Oh for x in pts)
rep(f"Q2: sign(h(rho x)) == eps*sign(h(x)) over {len(pts)} lattice points x 48 g", ok_sh)
row("R4", "h(x)=x.1/2 (signed height along 1)", 1, "linear", name_char(chi_h), -1)
# h^2
row("R4", "h^2", 2, "sym", name_char(lambda g: chi_h(g)**2), 1)
# vol4
chi_v4 = lambda g: int(det(RHO(g)))
row("R4", "4-volume form e1^e2^e3^e4", 4, "antisym", name_char(chi_v4), chi_v4(NEGI_))
# prod x
okp = all(sp.prod(mv(RHO(g), x)) == sp.prod(x) for g in Oh for x in pts[:200])
row("R4", "prod x_i (GM^4)", 4, "sym", "1" if okp else "?", 1)
# AM^4/GM^4
row("R4", "AM^4/GM^4 = (sum x/4)^4/prod x", 0, "sym (rational, deg 0)", "1" if okp else "?", 1)
# AM/GM with GM = |prod x|^(1/4)
apts = [[1,1,4,4],[1,2,8,16],[2,3,5,7],[1,1,1,16],[sp.Rational(1,2),3,3,9]]
def amgm(x):
    return (sp.Add(*x)/4) / sp.root(abs(sp.Mul(*x)), 4)
chis = {}
for g in Oh:
    rs = {sp.nsimplify(sp.simplify(amgm(mv(RHO(g), x)) / amgm(x))) for x in apts}
    chis[id(g)] = rs.pop() if len(rs) == 1 else None
chi_amgm = lambda g: chis[id(g)]
rep("AM/GM (GM=|prod|^(1/4), extended off orthant): ratio is a character", all(chis[id(g)] in (1, -1) for g in Oh),
    f"char = {name_char(chi_amgm)}; centre value {chi_amgm(NEGI_)}")
stab_orth = [g for g in Oh if eps(g) == 1]
rep("AM/GM: stabiliser of positive orthant = {eps=+1}, |.|=24, acts trivially",
    len(stab_orth) == 24 and all(chi_amgm(g) == 1 for g in stab_orth))
row("R4", "AM/GM, GM=|prod x|^(1/4), on +/- orthant", "0 (homog.)", "non-poly, odd", name_char(chi_amgm), chi_amgm(NEGI_))
# inertia tensor
I4 = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
chi_rho = lambda g: tr(RHO(g))
chi_S2 = lambda g: chi_sym2(tr(RHO(g)), tr(pw(RHO(g), 2)))
chi_L2 = lambda g: ext_chars(tr(RHO(g)), tr(pw(RHO(g),2)), tr(pw(RHO(g),3)), tr(pw(RHO(g),4)))[0]
chi_L3 = lambda g: ext_chars(tr(RHO(g)), tr(pw(RHO(g),2)), tr(pw(RHO(g),3)), tr(pw(RHO(g),4)))[1]
cell16 = [[(1 if k == i else 0)*s for k in range(4)] for i in range(4) for s in (1, -1)]
inert = lambda P: [[sum(v[i]*v[j] for v in P) for j in range(4)] for i in range(4)]
J16 = inert(cell16)
rep("inertia of 16-cell == 2 I_4, invariant under 48/48",
    J16 == [[2*x for x in r] for r in I4] and all(mm(mm(RHO(g), J16), T_(RHO(g))) == J16 for g in Oh))
rep("trace of inertia: tr(rho M rho^T) == tr M for generic M, 48/48",
    all(tr(mm(mm(RHO(g), M), T_(RHO(g)))) == tr(M) for g in Oh for M in [[[i*4+j+1 for j in range(4)] for i in range(4)]]))
row("R4", "vector x (rho_eps itself)", 1, "-", decomp(chi_rho), chi_rho(NEGI_)//4)
row("R4", "inertia tensor sum x x^T (Sym^2)", 2, "sym", decomp(chi_S2), chi_S2(NEGI_)//10)
row("R4", "tr inertia", 2, "sym (contracted)", "1", 1)
row("R4", "bivector Lambda^2 R^4", 2, "antisym", decomp(chi_L2), chi_L2(NEGI_)//6)
row("R4", "trivector Lambda^3 R^4", 3, "antisym", decomp(chi_L3), chi_L3(NEGI_)//4)
# 16-cell signed distances to 1^perp: d(v) = v.1/2
full = sum(Fraction(sum(v), 2) for v in cell16)
upper = [v for v in cell16 if sum(v) > 0]
def up_sum_after(g): return sum(Fraction(sum(mv(RHO(g), v)), 2) for v in upper)
chi_up = lambda g: int(up_sum_after(g) / sum(Fraction(sum(v), 2) for v in upper))
rep("16-cell: sum of signed distances over all 8 vertices == 0 (degenerate: zero carries every char)", full == 0)
rep("16-cell: transported upper half {e_i} sum = chi * 2", all(chi_up(g) in (1, -1) for g in Oh), f"char = {name_char(chi_up)}")
row("R4", "16-cell sum_{all v} d(v,1^perp)", 1, "linear", "identically 0 (undetermined)", "0")
row("R4", "16-cell sum_{v in {e_i}} d(v) (transported half)", 1, "linear", name_char(chi_up), chi_up(NEGI_))
row("R4", "16-cell sum |d(v)|  (=4)", "1 (|.|)", "non-poly, even", "1", 1)

# ========================= R^3 side =========================
def vol(P):  # 6 * oriented volume of ordered tetra
    return int(det([sub(P[1], P[0]), sub(P[2], P[0]), sub(P[3], P[0])]))
VA = vol(t)
chi_V = lambda g: vol([mv(g, v) for v in t]) // VA
row("R3", "oriented vol of labelled tetra (t1..t4)", 3, "antisym", name_char(chi_V), chi_V(NEGI_))
B = [neg(v) for v in t]
rep("V(B) == -V(A) for B = (-t1..-t4) labelled", vol(B) == -VA, f"6V(A)={VA}")
chi_D = lambda g: (vol([mv(g, v) for v in t]) - vol([mv(g, v) for v in B])) // (VA - vol(B))
row("R3", "V(A)-V(B), both labelled, transported", 3, "antisym", name_char(chi_D), chi_D(NEGI_))
row("R3", "|V(A)|-|V(B)| unsigned", 3, "-", "identically 0 (undetermined)", "0")
# which tetrahedron: sum over vertex set of xyz
def xyzsum(P): return sum(v[0]*v[1]*v[2] for v in P)
chi_W = lambda g: xyzsum([mv(g, v) for v in t]) // xyzsum(t)
row("R3", "which-tetra indicator sum_{v in set} xyz(v)/4 (unordered)", 3, "sym", name_char(chi_W), chi_W(NEGI_))
# bivector / angular momentum
chi_L = lambda g: det3(g)*tr(g)
row("R3", "bivector / angular momentum r x p (Lambda^2 R^3)", 2, "antisym", decomp(chi_L), chi_L(NEGI_)//3)
# angular momentum of cube spinning about (1,1,1)
n1 = [1,1,1]
D3d = [g for g in Oh if mv(g, n1) in (n1, neg(n1))]
lc = lambda g: 1 if mv(g, n1) == n1 else -1
rep("|D3d| = 12 (stabiliser of line R(1,1,1))", len(D3d) == 12)
def on_D3d(chi, f): return all(chi(g) == f(g) for g in D3d)
def nameD(chi): return [k for k, f in CH.items() if on_D3d(chi, f)]
rep("on D3d the three chars eps|, det3|, sgn pi| are pairwise distinct and nontrivial",
    len({tuple(f(g) for g in D3d) for f in CH.values()}) == 4)
Lspin = n1  # L = omega * I_cube * n1 (axial)
chi_Lspin = lambda g: (lambda w: 1 if w == Lspin else -1)([det3(g)*x for x in mv(g, Lspin)])
row("R3", "L of cube spinning about (1,1,1) (axial), on D3d", 2, "antisym", "D3d: " + ",".join(nameD(chi_Lspin)), chi_Lspin(NEGI_))
# observer
u = neg(n1)
chi_u = lambda g: 1 if mv(g, u) == u else -1
row("R3", "view direction u=-(1,1,1)/sqrt3 (polar), on D3d", 1, "linear", "D3d: " + ",".join(nameD(chi_u)) + f"; on O_h: {decomp(lambda g: tr(g))}", chi_u(NEGI_))
obs = [[s*x for x in tj] for tj in t for s in (1, -1)]
def side(o): return sgn(o[0]*o[1]*o[2])
chiS = {}
okS = True
for g in Oh:
    vals = {side(mv(g, o)) * side(o) for o in obs}
    okS &= len(vals) == 1; chiS[id(g)] = vals.pop()
chi_side = lambda g: chiS[id(g)]
rep("Q3: side s(o)=sign(o_x o_y o_z) is one character for all 8 observer positions", okS, f"char = {name_char(chi_side)}")
# lift check: o = s t_j <-> s e_j, h = s/2
okLift = all(side([s*x for x in t[j]]) == s for j in range(4) for s in (1, -1))
rep("Q3: side(s t_j) == s == 2 h(s e_j) for every j (side = sign of 4D height of the lift)", okLift)
row("R3", "observer side s(o)=sign(xyz(o)), o in {+-t_j}", 3, "sym", name_char(chi_side), chi_side(NEGI_))
# fixed-frame side sign(o . t1)
def fside(o): return sgn(dot(o, t[0]))
okF = all(len({fside(mv(g, o))*fside(o) for o in obs}) == 1 for g in Oh)
depend = {j: fside(t[j]) for j in range(4)}
rep("Q3: fixed-frame side sign(o.t1) is NOT an O_h character (depends on j)", not okF, f"sign(t_j . t1) by j = {depend}")
chi_fD = lambda g: fside(mv(g, t[0]))*fside(t[0])
row("R3", "fixed-frame side sign(o.t1), o=t1, on D3d", 1, "linear", "not an O_h char; D3d: " + ",".join(nameD(chi_fD)), chi_fD(NEGI_))
# observed winding of face (t2,t3,t4) from o=t1
def wind(o, a, b, c): return sgn(det([sub(a, o), sub(b, o), sub(c, o)]))
w0 = wind(t[0], t[1], t[2], t[3])
chi_wind = lambda g: wind(*[mv(g, v) for v in t]) * w0
row("R3", "winding of face (t2,t3,t4) seen from t1 (labelled)", 3, "antisym", name_char(chi_wind), chi_wind(NEGI_))
# oriented face normal n = (t3-t2)x(t4-t2), on D3d
n0 = cross(sub(t[2], t[1]), sub(t[3], t[1]))
def nchi(g):
    G = [mv(g, v) for v in t]
    n = cross(sub(G[2], G[1]), sub(G[3], G[1]))
    return 1 if n == n0 else (-1 if n == neg(n0) else 0)
rep("oriented normal of face opposite t1 is parallel to t1", cross(n0, t[0]) == [0,0,0], f"n0={n0}")
row("R3", "oriented face normal (t3-t2)x(t4-t2), on D3d", 2, "antisym (axial)", "D3d: " + ",".join(nameD(nchi)), nchi(NEGI_))

# ========================= Q1 =========================
note("\n## Q1: centre value vs (-1)^degree")
q1 = []
for side_, nm, d, sym, ch, cv in TABLE:
    if cv in (1, -1):
        d = int(str(d).split()[0])  # homogeneity degree, also for non-polynomial entries
        poly = "non-poly" not in sym
        q1.append((nm, d, cv, cv == (-1)**d, poly))
bad_poly = [r for r in q1 if r[4] and not r[3]]
bad_np = [r for r in q1 if not r[4] and not r[3]]
rep("Q1 corrected: centre value == (-1)^degree on every polynomial/tensor entry", not bad_poly, f"{len([r for r in q1 if r[4]])} entries; bad={bad_poly}")
np_rows = [r for r in q1 if not r[4]]
rep("Q1 degree reading on non-polynomial entries: centre == (-1)^homog-degree ?", not bad_np,
    f"{len(np_rows)} non-poly entries; breaks on {[r[0] for r in bad_np]} (expected: AM/GM breaks)")
note("note: for non-poly entries 'parity' can only mean f(-x)/f(x), i.e. the centre value itself -- a restatement, not a test.")
rep("Q1: degree 4 holds two different chars (vol4 vs prod x)", name_char(chi_v4) != "1" and okp)
rep("Q1: degree 3 holds two different chars (tetra vol vs xyz indicator)", name_char(chi_V) != name_char(chi_W),
    f"{name_char(chi_V)} vs {name_char(chi_W)}")
rep("Q1: centre value = (eps,det3 -> -1 ; 1,sgnpi -> +1): parity fixes chi only modulo sgn pi",
    [CH[k](NEGI_) for k in ("1", "det3", "eps", "sgnpi")] == [1, -1, -1, 1])

# ========================= falsification arm =========================
note("\n## Falsification arm: t2 -> (-1,1,1)")
t2 = [t[0], [-1,1,1], t[2], t[3]]
rho2 = {id(g): lift(g, t2) for g in Oh}
Tker = [sum(t2[i][k] for i in range(4)) for k in range(3)]
rep("arm: T'1 != 0 (1 no longer the kernel)", Tker != [0,0,0], f"T'1={Tker}")
eig = []
for g in Oh:
    row1 = mv(T_(rho2[id(g)]), one)
    if row1 in ([1]*4, [-1]*4): eig.append((g, row1[0]))
fix2 = [g for g in Oh if any(abs(RHO(g)[1][1]) == 1 for _ in [0])]
rep("arm: h' is rho'-eigen only on 12/48, exactly {pi(2)=2}", len(eig) == 12 and {id(g) for g, _ in eig} == {id(g) for g in fix2},
    f"eigen on {len(eig)}/48")
rep("arm: eigenvalue on those 12 == eps", all(c == eps(g) for g, c in eig))
k2 = [1,-1,1,1]
rep("arm: kernel line D1=(1,-1,1,1): T'k=0 and rho'^T k == eps k on 48/48",
    [sum(k2[i]*t2[i][c] for i in range(4)) for c in range(3)] == [0,0,0] and all(mv(T_(rho2[id(g)]), k2) == [eps(g)*x for x in k2] for g in Oh))

# ========================= table =========================
hdr = "| side | quantity | degree | symmetry | character / irreps | value on centre (-id | -I) |"
tab = [hdr, "|---|---|---|---|---|---|"] + [f"| {a} | {b} | {c} | {d} | {e} | {f} |" for a, b, c, d, e, f in TABLE]
nfail = sum(l.startswith("[FAIL]") for l in lines)
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("# does_the_metric_side_see_eps_or_det3_or_sgn_pi -- results\n")
    fh.write("# group O_h (48); R^4 via rho_eps (lift through t1..t4), R^3 directly. exact ints/sympy.\n")
    fh.write("# predictions pre-registered in the script docstring.\n\n")
    fh.write("## Table\n" + "\n".join(tab) + "\n\n## Checks\n" + "\n".join(lines) + "\n")
print("\n".join(tab))
