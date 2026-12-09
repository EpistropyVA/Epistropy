"""
Sewing equation for gluing 8 trihedral corners around a shared origin.
Ω(θ) = 3*alpha(θ) - pi,  cos(alpha) = cos(θ)/(1+cos(θ))
Sewing: 8*Ω(θ) = 4*pi*k, k positive integer.

All arithmetic exact (sympy Rational / symbolic), no floats except optional display.
Preregistered gates G1-G4. Negative results reported as-is; no gate tuning to force a pass.
"""

import sympy as sp

out_lines = []

def log(line):
    print(line)
    out_lines.append(line)

theta = sp.symbols('theta', positive=True)

def cos_alpha_expr(theta_expr_cos):
    # theta_expr_cos = cos(theta) as an exact value/expression
    return theta_expr_cos / (1 + theta_expr_cos)

def Omega_from_cos_theta(c):
    """Given cos(theta) = c (exact sympy value), return exact Omega = 3*alpha - pi,
    where alpha = acos(cos_alpha), simplified exactly."""
    ca = sp.simplify(c / (1 + c))
    alpha = sp.acos(ca)
    Omega = 3*alpha - sp.pi
    return sp.simplify(Omega), ca, alpha


log("=== G1: solid angle formula anchors ===")

# G1(a): theta = pi/2 -> cos theta = 0
c_a = sp.Integer(0)
Omega_a, ca_a, alpha_a = Omega_from_cos_theta(c_a)
alpha_a_simpl = sp.nsimplify(sp.simplify(alpha_a))
Omega_a_simpl = sp.nsimplify(sp.simplify(Omega_a))
log(f"G1(a): theta=pi/2 -> cos(theta)=0 -> cos(alpha)={ca_a} -> alpha={alpha_a_simpl} -> Omega={Omega_a_simpl}")
g1a_pass = sp.simplify(ca_a - 0) == 0 and sp.simplify(alpha_a_simpl - sp.pi/2) == 0 and sp.simplify(Omega_a_simpl - sp.pi/2) == 0
log(f"G1(a) PASS = {g1a_pass}  (expected cos(alpha)=0, alpha=pi/2, Omega=pi/2)")

# G1(b): cos theta = -1/3
c_b = sp.Rational(-1, 3)
Omega_b, ca_b, alpha_b = Omega_from_cos_theta(c_b)
alpha_b_simpl = sp.nsimplify(sp.simplify(alpha_b))
Omega_b_simpl = sp.nsimplify(sp.simplify(Omega_b))
log(f"G1(b): cos(theta)=-1/3 -> cos(alpha)={sp.nsimplify(ca_b)} -> alpha={alpha_b_simpl} -> Omega={Omega_b_simpl}")
g1b_pass = sp.simplify(ca_b - sp.Rational(-1,2)) == 0 and sp.simplify(alpha_b_simpl - sp.Rational(2,3)*sp.pi) == 0 and sp.simplify(Omega_b_simpl - sp.pi) == 0
log(f"G1(b) PASS = {g1b_pass}  (expected cos(alpha)=-1/2, alpha=2*pi/3, Omega=pi)")


log("")
log("=== G2: integer-solution enumeration ===")

# Domain: cos(alpha) in [-1,1] requires cos(theta) in [-1/2, 1), i.e. theta in (0, 2*pi/3]
# Show Omega is strictly increasing on this domain.
# Method: cos(alpha) = f(x) = x/(1+x) where x = cos(theta), x in [-1/2, 1).
# f'(x) = 1/(1+x)^2 > 0 for x != -1 => f strictly increasing in x.
# theta increasing on (0, 2*pi/3] => x = cos(theta) is strictly DECREASING in theta.
# alpha = acos(f(x)); acos is strictly decreasing in its argument.
# So: theta up => x down => f(x) down (f increasing in x) => acos(f(x)) up (acos decreasing) => alpha up.
# Hence alpha is strictly increasing in theta on this domain, and Omega = 3*alpha - pi is strictly increasing in theta.
x = sp.symbols('x', real=True)
f = x/(1+x)
fprime = sp.diff(f, x)
fprime_simpl = sp.simplify(fprime)
log(f"f(x) = cos(alpha) = x/(1+x), f'(x) = {fprime_simpl} = 1/(1+x)^2 > 0 for x in [-1/2,1) -- confirmed symbolically")
log("Monotonicity method: chain rule via monotone composition (not direct dOmega/dtheta symbolic differentiation of acos(cos(theta)/(1+cos(theta))) directly, done via intermediate variable x=cos(theta)):")
log("  theta in (0, 2pi/3] : x=cos(theta) is strictly DECREASING (cos is decreasing on (0,pi))")
log("  f(x)=x/(1+x) is strictly INCREASING on x in [-1/2,1)  since f'(x)=1/(1+x)^2>0")
log("  => x decreasing => f(x) decreasing in theta")
log("  alpha = acos(f(x)), acos is strictly DECREASING in its argument")
log("  => f(x) decreasing in theta => alpha increasing in theta")
log("  => Omega = 3*alpha - pi strictly increasing in theta on (0, 2pi/3]")

# also verify directly via symbolic derivative of Omega(theta) as sanity cross-check (still exact, using sympy simplify with assumption)
theta_sym = sp.symbols('theta', positive=True)
cos_th = sp.cos(theta_sym)
alpha_expr = sp.acos(cos_th/(1+cos_th))
Omega_expr = 3*alpha_expr - sp.pi
dOmega_dtheta = sp.diff(Omega_expr, theta_sym)
dOmega_dtheta_simpl = sp.simplify(dOmega_dtheta)
log(f"Direct symbolic dOmega/dtheta = {dOmega_dtheta_simpl}")
# check sign at a sample interior point, e.g. theta = pi/2 (in domain (0, 2pi/3])
val_at_half_pi = dOmega_dtheta_simpl.subs(theta_sym, sp.pi/2)
val_at_half_pi_simpl = sp.nsimplify(sp.simplify(val_at_half_pi))
log(f"dOmega/dtheta at theta=pi/2 = {val_at_half_pi_simpl} (numeric check: {float(val_at_half_pi_simpl):.6f}) -- positive confirms increasing")

log("")
log("Enumerating integer k with 8*Omega(theta) = 4*pi*k, i.e. Omega(theta) = k*pi/2, theta in (0, 2pi/3]:")

# Compute exact limits of Omega as theta -> 0+ and theta -> 2pi/3 (endpoint INCLUDED, since 2pi/3 is in the closed domain)
lim_0 = sp.limit(Omega_expr, theta_sym, 0, dir='+')
Omega_at_2pi3 = sp.simplify(Omega_expr.subs(theta_sym, sp.Rational(2,3)*sp.pi))
log(f"lim theta->0+ Omega(theta) = {sp.nsimplify(lim_0)}")
log(f"Omega(theta=2pi/3) [endpoint, IN domain since theta<=2pi/3 closed] = {sp.nsimplify(Omega_at_2pi3)}")
log("=> Omega maps (0, 2pi/3] BIJECTIVELY and increasingly onto (0, 2*pi]  (NOT onto (0,pi] -- correcting an earlier mis-assumption:")
log("   cos(theta)=-1/3 at G1(b) is just an interior checkpoint, not the domain edge. The true domain edge is cos(theta)=-1/2 (theta=2pi/3), where cos(alpha)=-1, alpha=pi, Omega=3pi-pi=2*pi.)")

results_k = {}
for k in [1,2,3,4,5]:
    target = sp.Rational(k,2)*sp.pi
    # Solve Omega(theta)=target for cos(theta)=c: alpha = (target+pi)/3, cos(alpha) known,
    # then c/(1+c) = cos(alpha) => c = cos(alpha)/(1-cos(alpha)) provided cos(alpha) != 1.
    # VALIDITY REQUIRES alpha_target itself to lie in (0, pi) -- alpha is a spherical-triangle angle,
    # and acos() only returns principal values in [0,pi]; an alpha_target outside that range means
    # the algebraic "cos(alpha_target)" inversion is aliased (cos is not injective outside [0,pi]) and spurious.
    alpha_target = (target + sp.pi)/3
    # alpha range is (0, pi] -- CLOSED at pi, since theta=2pi/3 is itself INCLUDED in the domain (0, 2pi/3]
    # (that closed endpoint is exactly where alpha=pi, cos(alpha)=acos(-1)=pi is a genuine, non-aliased value).
    # Only alpha_target > pi (e.g. 7pi/6 for k=5) is unreachable/aliased since acos's principal range tops out at pi.
    alpha_in_valid_range = bool(0 < float(alpha_target) <= float(sp.pi) + 1e-12)
    cos_alpha_target = sp.cos(alpha_target)
    cos_alpha_target_simpl = sp.simplify(cos_alpha_target)
    if sp.simplify(cos_alpha_target_simpl - 1) == 0:
        c_sol = None
    else:
        c_sol = sp.simplify(cos_alpha_target_simpl/(1-cos_alpha_target_simpl))
    # domain membership of cos(theta): c in [-1/2, 1)
    in_domain = None
    if c_sol is not None:
        c_val = sp.nsimplify(c_sol)
        try:
            numeric_c = float(c_val)
            in_domain = (numeric_c >= -0.5 - 1e-9) and (numeric_c < 1 - 1e-12)
        except Exception:
            in_domain = None
    valid_solution = bool(in_domain) and alpha_in_valid_range
    results_k[k] = (cos_alpha_target_simpl, c_sol, in_domain, alpha_in_valid_range, valid_solution)
    log(f"k={k}: alpha_target=(k*pi/2+pi)/3={sp.nsimplify(alpha_target)}, alpha_target in (0,pi)={alpha_in_valid_range}, "
        f"cos(alpha_target)={sp.nsimplify(cos_alpha_target_simpl)}, solved cos(theta)={sp.nsimplify(c_sol) if c_sol is not None else 'UNDEFINED'}, "
        f"cos(theta) in [-1/2,1)={in_domain}  => VALID SOLUTION = {valid_solution}")

k1_costheta = results_k[1][1]
k2_costheta = results_k[2][1]
g2_k1_pass = sp.simplify(k1_costheta - 0) == 0
g2_k2_pass = sp.simplify(k2_costheta - sp.Rational(-1,3)) == 0
log(f"G2 k=1 gate (cos theta == 0): PASS = {g2_k1_pass}, value = {sp.nsimplify(k1_costheta)}")
log(f"G2 k=2 gate (cos theta == -1/3 exactly): PASS = {g2_k2_pass}, value = {sp.nsimplify(k2_costheta)}")
log(f"G2 k=3 exact cos(theta) = {sp.nsimplify(results_k[3][1])}  (VALID SOLUTION = {results_k[3][4]})")
log(f"G2 k=4 exact cos(theta) = {sp.nsimplify(results_k[4][1])}  (VALID SOLUTION = {results_k[4][4]})")
log(f"G2 k=5: alpha_target=7*pi/6, alpha_target in (0,pi) = {results_k[5][3]} (7pi/6 > pi -- the acos-based inversion for k=5 is ALIASED/spurious, "
    f"since cos(7pi/6)=cos(5pi/6)=-sqrt(3)/2 identically -- the algebraic solve reproduces the k=3 root but it does not satisfy Omega(theta)=5pi/2)")
log(f"G2 k=5 VALID SOLUTION = {results_k[5][4]}  (expected False)")

no_k_ge_5 = not results_k[5][4]
log(f"G2 no-k>=5-solutions confirmed: PASS = {no_k_ge_5}  (Omega range on domain is (0, 2*pi]; k*pi/2 <= 2*pi <=> k <= 4; k=5 target 5pi/2 exceeds the max)")

log("")
log("Range check (corrected): Omega maps (0, 2pi/3] increasingly onto (0, 2*pi]. Since target = k*pi/2 must lie in (0,2*pi] for a real theta-domain solution,")
log("k*pi/2 <= 2*pi  <=>  k <= 4.  Hence k=1,2,3,4 ALL admit a genuine theta in the physical domain (0, 2pi/3]; k=5 (target=5pi/2) exceeds the achievable range and its")
log("algebraic root is a spurious alias (alpha_target=7pi/6 outside acos principal range (0,pi)).")
valid_ks = [k for k in [1,2,3,4,5] if results_k[k][4]]
log(f"k values with VALID SOLUTION in domain (0,2pi/3]: {valid_ks}")
log("=> Full enumeration result: k in {1,2,3,4} each have an exact cos(theta) solution in the physical domain; k>=5 has none. Reported as-is.")


log("")
log("=== G3: deck transformation = antipodal = parity swap ===")

even_parity = [(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)]
odd_parity  = [(-1,-1,-1), (-1,1,1), (1,-1,1), (1,1,-1)]

antipodal_images = [tuple(-c for c in v) for v in even_parity]
log(f"Even-parity set: {even_parity}")
log(f"Antipodal images of even-parity set: {antipodal_images}")
log(f"Odd-parity set: {odd_parity}")

set_images = set(antipodal_images)
set_odd = set(odd_parity)
bijective_onto_odd = (set_images == set_odd) and (len(antipodal_images) == len(set(antipodal_images)) == 4)
log(f"Antipodal map maps even-parity set EXACTLY bijectively onto odd-parity set: PASS = {bijective_onto_odd}")

all_vertices = even_parity + odd_parity
fixed_points = [v for v in all_vertices if tuple(-c for c in v) == v]
no_fixed_points = (len(fixed_points) == 0)
log(f"All 8 cube vertices: {all_vertices}")
log(f"Fixed points of antipodal map among 8 vertices: {fixed_points}")
log(f"No fixed points on antipodal map over 8 vertices: PASS = {no_fixed_points}")

g3_pass = bijective_onto_odd and no_fixed_points
log(f"G3 overall PASS = {g3_pass}")


log("")
log("=== G4: excess bookkeeping identity ===")

Omega_2pi3 = Omega_b_simpl   # Omega(arccos(-1/3)) computed above = pi
Omega_pi2 = Omega_a_simpl    # Omega(pi/2) computed above = pi/2
diff_val = sp.simplify(Omega_2pi3 - Omega_pi2)
log(f"Omega(arccos(-1/3)) - Omega(pi/2) = {sp.nsimplify(Omega_2pi3)} - {sp.nsimplify(Omega_pi2)} = {sp.nsimplify(diff_val)}")
g4a_pass = sp.simplify(diff_val - sp.pi/2) == 0
log(f"G4(a) PASS (== pi/2 exactly) = {g4a_pass}")

eight_half_pi = sp.simplify(8*(sp.pi/2))
g4b_pass = sp.simplify(eight_half_pi - 4*sp.pi) == 0
log(f"8 * (pi/2) = {eight_half_pi}  ==  4*pi exactly: PASS = {g4b_pass}")

chi = 2
rhs_chi = sp.simplify(2*sp.pi*chi)
g4c_pass = sp.simplify(4*sp.pi - rhs_chi) == 0
log(f"4*pi == 2*pi*chi with chi={chi}: 2*pi*chi = {rhs_chi}; PASS = {g4c_pass}")

g4_pass = g4a_pass and g4b_pass and g4c_pass
log(f"G4 overall PASS = {g4_pass}")


log("")
log("=== SUMMARY ===")
log(f"G1(a) PASS={g1a_pass}, G1(b) PASS={g1b_pass}")
log(f"G2: k=1 cos(theta)=0 PASS={g2_k1_pass}; k=2 cos(theta)=-1/3 PASS={g2_k2_pass}; "
    f"k=3 exact cos(theta)={sp.nsimplify(results_k[3][1])} (VALID SOLUTION={results_k[3][4]}); "
    f"k=4 exact cos(theta)={sp.nsimplify(results_k[4][1])} (VALID SOLUTION={results_k[4][4]}); "
    f"k=5 VALID SOLUTION={results_k[5][4]} (no k>=5 solutions in domain, confirmed)")
log(f"G3 PASS={g3_pass}")
log(f"G4 PASS={g4_pass}")

overall_pass = g1a_pass and g1b_pass and g2_k1_pass and g2_k2_pass and g3_pass and g4_pass
log(f"OVERALL ALL-GATES PASS = {overall_pass}")

with open("s2_octant_sewing_equation_results.txt", "w", encoding="utf-8") as f_out:
    f_out.write("\n".join(out_lines) + "\n")
