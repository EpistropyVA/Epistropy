"""
which_hats_of_the_one_axis_carry_a_sign_and_why

Classifies the hats of the 1-axis (边界层析 ⟦锚:迹轴4D核观察轴⟧) by the character
their line carries, and tests two readings:
  R1: cross-dimensional hat => trivial character; dimension-pinned hat => signed.
  R2: layer-0 unit (H^0 one, augmentation, permutation-fixed full sum) => trivial;
      top orientation (fundamental class, volume form, det) => signed, and the sign is det.

PREREGISTRATION (written before running):
  R1 expected FAIL cell: kernel hat. 1 in Z^n is defined for every n, and under
      Aut(A_{n-1}) = S_n x {±1} (signed action eps*P_pi) its line carries eps for every n.
  R2 expected FAIL cell: kernel hat. 1 = t1+..+t4 is a permutation-fixed full sum
      (R2's own layer-0 list) yet carries eps; and eps != det3 (only equal on T_h).
  Third-type hypothesis H3 (can FAIL): the kernel line's character equals the
      co-orientation of the complement, eps = det(rho on R^n) * det(rho on complement),
      for every n in 2..6. Cell that would FAIL: any n where the product != eps.
  Observation axis (3D body diagonal line) expected: char on its stabiliser = eps|, not det3|.
      Cell that would FAIL: stabiliser char == det3| (then obs axis is det-type, not kernel-type).

Scope: characters of one-dimensional lines under finite signed-permutation groups. Algebra-unit
statements (e0 under Aut of a unital algebra) are not computed here.
"""
import itertools
import numpy as np

out = []
def rep(tag, ok, msg=""):
    out.append(f"{'PASS' if ok else 'FAIL'} | {tag} | {msg}")

# ---------- O_h as signed 3x3 permutation matrices ----------
def signed_perms(n):
    for p in itertools.permutations(range(n)):
        for s in itertools.product([1, -1], repeat=n):
            M = np.zeros((n, n), dtype=int)
            for i in range(n):
                M[p[i], i] = s[i]
            yield M
Oh = list(signed_perms(3))
assert len(Oh) == 48
det3 = lambda g: int(round(np.linalg.det(g)))
eps = lambda g: int(np.prod([g[np.nonzero(g[:, i])[0][0], i] for i in range(3)]))  # sign on xyz
def sgn_axes(g):  # sign of the unsigned axis permutation (= sgn pi via S4->S3)
    P = np.abs(g); return int(round(np.linalg.det(P)))

# four body diagonals t_i (W3 four axes) and rho_eps
T = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]).T  # 3x4
def rho_eps(g):
    R = np.zeros((4, 4), dtype=int)
    gt = g @ T
    for i in range(4):
        for j in range(4):
            if (gt[:, i] == T[:, j]).all(): R[j, i] = 1
            if (gt[:, i] == -T[:, j]).all(): R[j, i] = -1
    return R
ok = all((T @ rho_eps(g) == g @ T).all() for g in Oh)
rep("setup T∘rho_eps == g∘T", ok, "48/48" if ok else "")

one4 = np.ones(4, dtype=int)
# kernel hat
chars_ker = [int((rho_eps(g) @ one4)[0]) for g in Oh]
rep("kernel hat: char of Q·1 in Q^4 == eps", all(c == eps(g) for c, g in zip(chars_ker, Oh)))
rep("kernel hat: char == det3 ?", all(c == det3(g) for c, g in zip(chars_ker, Oh)),
    f"agree on {sum(c == det3(g) for c, g in zip(chars_ker, Oh))}/48")
# trace hat
I4 = np.eye(4, dtype=int)
rep("trace hat: rho I4 rho^-1 == I4 (trivial)", all((rho_eps(g) @ I4 @ rho_eps(g).T == I4).all() for g in Oh))
rep("trace hat 3D: g I3 g^-1 == I3", all((g @ g.T == np.eye(3, dtype=int)).all() for g in Oh))

# Lambda grading of (Q^4, rho_eps): top = det rho_eps
det4 = [int(round(np.linalg.det(rho_eps(g)))) for g in Oh]
rep("top of Q^4: det rho_eps == sgn pi (axis sign)", all(d == sgn_axes(g) for d, g in zip(det4, Oh)))
rep("top of Q^4: det rho_eps == det3 ?", all(d == det3(g) for d, g in zip(det4, Oh)),
    f"agree on {sum(d == det3(g) for d, g in zip(det4, Oh))}/48")
rep("H3(n=4): eps == det(Q^4) * det(Q^3 complement)", all(eps(g) == d * det3(g) for d, g in zip(det4, Oh)))

# observation axis: line Q(1,1,1) in R^3
v = np.array([1, 1, 1])
line_stab = [g for g in Oh if (g @ v == v).all() or (g @ v == -v).all()]
ray_stab = [g for g in Oh if (g @ v == v).all()]
lc = lambda g: 1 if (g @ v == v).all() else -1
rep("obs axis: |line stabiliser| == 12, |ray stabiliser| == 6", len(line_stab) == 12 and len(ray_stab) == 6)
rep("obs axis: line char == eps| on stabiliser", all(lc(g) == eps(g) for g in line_stab))
rep("obs axis: line char == det3| on stabiliser ?", all(lc(g) == det3(g) for g in line_stab),
    f"agree on {sum(lc(g) == det3(g) for g in line_stab)}/12")
rep("obs axis: ray stabiliser (C3v) acts trivially on ray", all(lc(g) == 1 for g in ray_stab))
rep("obs axis: det3 nontrivial on C3v (ray-stab sees det, not on the ray)", any(det3(g) == -1 for g in ray_stab))
# Ind_{D3d}^{Oh}(eps|) character vs character of rho_eps
def conj_char_ind(g):
    # induced character: sum over cosets fixing: count lines t_j with g t_j = ±t_j, sign
    tot = 0
    for j in range(4):
        w = T[:, j]
        if (g @ w == w).all(): tot += 1
        elif (g @ w == -w).all(): tot -= 1
    return tot
rep("obs axis: Ind_{D3d}^{Oh}(line char) == char(rho_eps)", all(conj_char_ind(g) == int(np.trace(rho_eps(g))) for g in Oh))

# AM-GM: which signed perms preserve the positive orthant
for n in (2, 3, 4):
    G = list(signed_perms(n))
    pres = [g for g in G if (g @ np.ones(n) > 0).all() and (g >= 0).all()]
    rep(f"AM-GM n={n}: positive-orthant preservers == unsigned S_n (no -id, no sign)",
        len(pres) == len(list(itertools.permutations(range(n)))),
        f"{len(pres)} of {len(G)}")

# cross-dimension: S_n x {±1} on Z^n, n=2..6
for n in range(2, 7):
    perms = list(itertools.permutations(range(n)))
    okk, okI, okH3, okR1 = True, True, True, False
    for p in perms:
        P = np.zeros((n, n), dtype=int)
        for i in range(n): P[p[i], i] = 1
        sp = int(round(np.linalg.det(P)))
        for e in (1, -1):
            R = e * P
            if not ((R @ np.ones(n, dtype=int)) == e).all(): okk = False
            if not (R @ np.eye(n, dtype=int) @ R.T == np.eye(n, dtype=int)).all(): okI = False
            # complement = sum-zero sublattice, basis e_i - e_n
            B = np.zeros((n, n - 1), dtype=int)
            for i in range(n - 1): B[i, i] = 1; B[n - 1, i] = -1
            X = np.linalg.lstsq(B, R @ B, rcond=None)[0]
            dc = int(round(np.linalg.det(X)))
            dn = int(round(np.linalg.det(R)))
            if e * 1 != dn * dc: okH3 = False
            if e == -1: okR1 = True
    rep(f"n={n}: 1 carries eps (signed) | I_n trivial | H3 eps == det(R^n)·det(complement)",
        okk and okI and okH3, f"1->eps:{okk} I:{okI} H3:{okH3}")

# F2 collapse
rep("F2: eps, det3, sgn pi all trivial mod 2", all(x % 2 == 1 for g in Oh for x in (eps(g), det3(g), sgn_axes(g))))

with open(__file__.replace('.py', '_results.txt'), 'w', encoding='utf-8') as f:
    f.write("# which_hats_of_the_one_axis_carry_a_sign_and_why — results\n")
    f.write("# group: O_h (48) signed 3x3 perms; rho_eps on Q^4 via four body diagonals; S_n x {±1} on Z^n for n=2..6\n\n")
    f.write("\n".join(out) + "\n")
print("\n".join(out))
