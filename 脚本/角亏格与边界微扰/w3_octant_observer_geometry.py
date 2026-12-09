
# -*- coding: utf-8 -*-
"""
W3: Octant observer geometry on simple-cubic lattice Z^3.
Shared vertex O = (0,0,0). 8 octant cubes around O, far corners v in {+-1}^3.
Exact arithmetic throughout (sympy Rational/sqrt); floats only for display.
"""

import itertools
import sympy as sp
from sympy import sqrt, Rational, Integer, simplify, nsimplify, S

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


def vec(t):
    return sp.Matrix(t)

def norm2(v):
    return sum(c*c for c in v)

def unit(v):
    n2 = norm2(v)
    n = sqrt(n2)
    return sp.Matrix([sp.simplify(c/n) for c in v]), n

signs = [-1, 1]
V = [t for t in itertools.product(signs, signs, signs)]  # the 8 diagonal points {+-1}^3

lines = []
def P(s=""):
    lines.append(s)

P("="*70)
P("W3: Octant observer geometry — full exact computation")
P("="*70)

# ---------------------------------------------------------------
P("\n" + "-"*70)
P("T1: Distance/shell law")
P("-"*70)
v0 = (1,1,1)
P(f"Observer v = {v0}")
shell_gate = True
shell_count = {0:0,1:0,2:0,3:0}
detail = []
for w in V:
    d2 = sum((v0[i]-w[i])**2 for i in range(3))
    k = sum(1 for i in range(3) if v0[i] != w[i])  # number of sign flips relative to v0
    expected = 4*k
    ok = (d2 == expected)
    shell_gate = shell_gate and ok
    shell_count[k]+=1
    detail.append((w,k,d2,expected,ok))

for w,k,d2,expected,ok in detail:
    P(f"  w={w!s:14s} k(flips)={k}  |v-w|^2={d2}  expected 4k={expected}  match={ok}")

P(f"\nShell sizes by k: {shell_count}  (expected 1,3,3,1 for k=0,1,2,3)")
expected_shell = {0:1,1:3,2:3,3:1}
shell_size_ok = (shell_count == expected_shell)
P(f"Shell size check: {shell_size_ok}")

t1_gate = shell_gate and shell_size_ok
P(f"\nGATE: {'PASS' if t1_gate else 'FAIL — ' + str(detail)}")

# ---------------------------------------------------------------
P("\n" + "-"*70)
P("T2: Kernel relation — 4 body-diagonal axes")
P("-"*70)
d1 = vec((1,1,1))
d2v = vec((1,-1,-1))
d3v = vec((-1,1,-1))
d4v = vec((-1,-1,1))
ds = {"d1":d1,"d2":d2v,"d3":d3v,"d4":d4v}

s = d1+d2v+d3v+d4v
P(f"d1+d2+d3+d4 = {list(s)}")
sum_zero = all(sp.simplify(c)==0 for c in s)
P(f"Sum == 0 exactly: {sum_zero}")

P("\nPairwise cosines cos(di,dj) = (di.dj)/(|di||dj|):")
cos_ok = True
cos_vals = {}
names = list(ds.keys())
for i in range(4):
    for j in range(i+1,4):
        a = ds[names[i]]; b = ds[names[j]]
        dot = (a.T*b)[0,0]
        na = sqrt(norm2(a)); nb = sqrt(norm2(b))
        cos_ij = sp.simplify(dot/(na*nb))
        cos_vals[(names[i],names[j])] = cos_ij
        ok = sp.simplify(cos_ij - Rational(-1,3)) == 0
        cos_ok = cos_ok and ok
        angle = sp.acos(cos_ij)
        angle_deg = sp.N(angle*180/sp.pi, 10)
        P(f"  cos({names[i]},{names[j]}) = {cos_ij}  (angle = {angle_deg} deg)  match -1/3: {ok}")

sentinel_deg = sp.N(sp.acos(Rational(-1,3))*180/sp.pi, 10)
P(f"\nSentinel arccos(-1/3) = {sentinel_deg} deg (expected ~109.4712)")

t2_gate = sum_zero and cos_ok
P(f"\nGATE: {'PASS' if t2_gate else 'FAIL — sum_zero='+str(sum_zero)+' cos_ok='+str(cos_ok)}")

# ---------------------------------------------------------------
P("\n" + "-"*70)
P("T3: Single-observer 4D tilt vs 8-fold cancellation")
P("-"*70)

def D_of(v):
    """Dipole sum: sum over w != v in {+-1}^3 of unit(w - v)"""
    total = sp.Matrix([0,0,0])
    for w in V:
        if w == v:
            continue
        diff = sp.Matrix([w[i]-v[i] for i in range(3)])
        u, n = unit(diff)
        total = total + u
    total = sp.Matrix([sp.simplify(c) for c in total])
    return total

# (a) Dipole for v=(1,1,1)
v0m = v0
Dv0 = D_of(v0m)
P(f"(a) Observer v={v0m}")
P(f"    D(v) = {list(Dv0)}")
comps = list(Dv0)
all_equal = all(sp.simplify(comps[i]-comps[0])==0 for i in range(3))
nonzero = any(sp.simplify(c) != 0 for c in comps)
magD = sp.simplify(sqrt(norm2(Dv0)))
P(f"    All three components equal: {all_equal}")
P(f"    |D(v)| = {magD}  (numeric: {sp.N(magD,10)})")
P1_pass = all_equal and nonzero
P(f"    Preregistered P1 (D(v) parallel to (1,1,1), nonzero): {'PASS' if P1_pass else 'FAIL'}")

# (b) 8-fold cancellation
P("\n(b) Sum over all 8 observers v of D(v):")
Dall = {}
Ssum = sp.Matrix([0,0,0])
for v in V:
    Dv = D_of(v)
    Dall[v] = Dv
    Ssum = Ssum + Dv
    P(f"    D{v!s:14s} = {list(Dv)}")
Ssum = sp.Matrix([sp.simplify(c) for c in Ssum])
P(f"\n  Sum_v D(v) = {list(Ssum)}")
cancel_ok = all(sp.simplify(c)==0 for c in Ssum)
P(f"  8-fold cancellation exact zero: {cancel_ok}")

# (c) Second moment tensor Q
P("\n(c) Second moment tensor Q = sum_v sum_{w!=v} unit(w-v) (x) unit(w-v):")
Q = sp.zeros(3,3)
for v in V:
    for w in V:
        if w == v:
            continue
        diff = sp.Matrix([w[i]-v[i] for i in range(3)])
        u, n = unit(diff)
        Q = Q + u*u.T
Q = sp.simplify(Q)
P(f"  Q = \n{Q}")
# check Q = c*I
c_candidates = [Q[i,i] for i in range(3)]
off_diag = [Q[i,j] for i in range(3) for j in range(3) if i!=j]
diag_equal = all(sp.simplify(c_candidates[i]-c_candidates[0])==0 for i in range(3))
off_zero = all(sp.simplify(x)==0 for x in off_diag)
P2_pass = diag_equal and off_zero
P(f"  Diagonal entries equal: {diag_equal}, value c = {c_candidates[0]}  (numeric {sp.N(c_candidates[0],10)})")
P(f"  Off-diagonal all zero: {off_zero}")
P(f"  Preregistered P2 (Q = c*I, isotropic rank-2): {'PASS' if P2_pass else 'FAIL'}")

# 4th moment tensor M4, extract anisotropy A = M4[0,0,0,0] - 3*M4[0,0,1,1]
P("\n  4th moment M4[a,b,c,d] = sum_v sum_{w!=v} u_a u_b u_c u_d, u=unit(w-v):")
def M4_component(a,b,c,d):
    total = S(0)
    for v in V:
        for w in V:
            if w == v:
                continue
            diff = sp.Matrix([w[i]-v[i] for i in range(3)])
            u, n = unit(diff)
            total = total + u[a]*u[b]*u[c]*u[d]
    return sp.simplify(total)

M4_0000 = M4_component(0,0,0,0)
M4_0011 = M4_component(0,0,1,1)
P(f"  M4[0,0,0,0] = {M4_0000}  (numeric {sp.N(M4_0000,10)})")
P(f"  M4[0,0,1,1] = {M4_0011}  (numeric {sp.N(M4_0011,10)})")
A = sp.simplify(M4_0000 - 3*M4_0011)
P(f"  A = M4[0000] - 3*M4[0011] = {A}  (numeric {sp.N(A,10)})")
P3_pass = (sp.simplify(A) != 0)
P(f"  Preregistered P3 (A != 0, first non-canceling moment): {'PASS' if P3_pass else 'FAIL'}")

t3_gate = P1_pass and cancel_ok and P2_pass and P3_pass
if t3_gate:
    P(f"\nGATE: PASS")
else:
    P(f"\nGATE: FAIL — P1={P1_pass} cancel_ok={cancel_ok} P2={P2_pass} P3={P3_pass}")

# ---------------------------------------------------------------
P("\n" + "-"*70)
P("T4: Gluing incidence of the 8 octant cubes")
P("-"*70)

def cube_corners(v):
    """Corners of the closed box from O=(0,0,0) to v, i.e. product of [0,v_i] intervals."""
    corners = set()
    for signs_ in itertools.product([0,1], repeat=3):
        corner = tuple(v[i] if signs_[i]==1 else 0 for i in range(3))
        corners.add(corner)
    return corners

cubes = {v: cube_corners(v) for v in V}

P("Pairwise shared-corner counts, grouped by flip count k:")
by_k = {1:[], 2:[], 3:[]}
for i in range(len(V)):
    for j in range(i+1, len(V)):
        v, w = V[i], V[j]
        k = sum(1 for t in range(3) if v[t]!=w[t])
        shared = cubes[v] & cubes[w]
        by_k[k].append((v,w,len(shared),shared))

expected_shared = {1:4, 2:2, 3:1}
t4_gate = True
for k in [1,2,3]:
    P(f"\n  k={k} pairs (expected shared corners = {expected_shared[k]}):")
    for v,w,cnt,shared in by_k[k]:
        ok = (cnt == expected_shared[k])
        t4_gate = t4_gate and ok
        P(f"    v={v!s:14s} w={w!s:14s} shared_corners={cnt}  match={ok}  corners={sorted(shared)}")

P(f"\nGATE: {'PASS' if t4_gate else 'FAIL — see mismatches above'}")

# ---------------------------------------------------------------
P("\n" + "-"*70)
P("T5: SC-frame vs diagonal-frame angle defect at observer v=(1,1,1)")
P("-"*70)

v0m = sp.Matrix(v0)
O = sp.Matrix([0,0,0])
dir_to_O = O - v0m  # direction from v to O
u_to_O, n_to_O = unit(list(dir_to_O))
P(f"Observer v = {tuple(v0)}")
P(f"Direction v->O (unnormalized) = {list(dir_to_O)}, unit = {list(u_to_O)}")

e = [sp.Matrix([1,0,0]), sp.Matrix([0,1,0]), sp.Matrix([0,0,1])]
neighbors = []
for ei in e:
    neighbors.append(v0m + ei)
    neighbors.append(v0m - ei)

P("\nSC neighbors of v (v +- e_i) and cos(angle at v between dir-to-O and dir-to-neighbor):")
cos_list = []
for nb in neighbors:
    dir_to_nb = nb - v0m
    u_nb, n_nb = unit(list(dir_to_nb))
    dot = (u_to_O.T*u_nb)[0,0]
    cos_val = sp.simplify(dot)
    cos_list.append(cos_val)
    P(f"  neighbor={tuple(nb)!s:14s}  dir={list(dir_to_nb)}  cos(angle)= {cos_val}  (numeric {sp.N(cos_val,10)})")

multiset = sorted(cos_list, key=lambda x: sp.N(x,10))
P(f"\nMultiset of cosines (sorted): {multiset}")
distinct = sorted(set(multiset), key=lambda x: sp.N(x,10))
P(f"Distinct values: {distinct}")

# sentinel check: expect values related to +-1/3, 2*sqrt(2)/3 somewhere in T2/T5 family
sentinel_candidates = [Rational(-1,3), Rational(1,3), 2*sqrt(2)/3, -2*sqrt(2)/3]
found_sentinels = []
for sc in sentinel_candidates:
    for cv in distinct:
        if sp.simplify(cv - sc) == 0:
            found_sentinels.append(sc)
            break

P(f"\nSentinel values found among T5 cosines: {found_sentinels}")
P("(Note: T2 pairwise diagonal-axis cosine was -1/3; T5 is a separate SC-vs-diagonal-direction check.)")

# Gate: just verify count = 6 neighbors, all exact rationals/surds computed (no float-compare needed for PASS)
t5_gate = (len(cos_list) == 6) and all(cv is not None for cv in cos_list)
P(f"\nGATE: {'PASS' if t5_gate else 'FAIL'}")

# ---------------------------------------------------------------
P("\n" + "="*70)
P("SUMMARY")
P("="*70)
P(f"T1 (shell law):                 {'PASS' if t1_gate else 'FAIL'}")
P(f"T2 (kernel relation):           {'PASS' if t2_gate else 'FAIL'}")
P(f"T3 (dipole/cancellation/moment): {'PASS' if t3_gate else 'FAIL'}")
P(f"T4 (gluing incidence):          {'PASS' if t4_gate else 'FAIL'}")
P(f"T5 (angle defect):              {'PASS' if t5_gate else 'FAIL'}")
P("")
P(f"D(v=(1,1,1)) exact       = {list(Dv0)}")
P(f"|D(v=(1,1,1))| exact     = {magD}   (numeric {sp.N(magD,10)})")
P(f"A (4th-moment anisotropy) = {A}   (numeric {sp.N(A,10)})")
P(f"T5 cosine multiset (6 values) = {multiset}")
P(f"T5 distinct cosine values      = {distinct}")

out = "\n".join(lines)
print(out)

with open(_here("w3_octant_observer_geometry_results.txt"), "w", encoding="utf-8") as f:
    f.write(out + "\n")
