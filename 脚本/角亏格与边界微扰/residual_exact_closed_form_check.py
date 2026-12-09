"""
补充脚本（精确算术）：把
`rebuild_four_numbers_A0_73_center3_residual_D44.py` 里的浮点残差 2.121320
换成精确有理封闭式，验证它是否为浮点误差还是精确数。

辖域：只算 T_{+x} 对 V_+（J 的 +1 本征空间，10 维）的残差；六字母 x 两空间共 12 个
读数在浮点脚本里已验证恒等，故只需精确验证其中一个代表值。

结论：残差² 的取值依赖是否用正交归一基——非正交基（sympy nullspace 原始基）算出
的 Frobenius 范数不是不变量（给出 3，见第一组输出），basis-free 不变量须用
trace(P_perp · T_a · P · T_a^T) 计算（P = V_+ 的正交投影子，与基选择无关），
后者才是与浮点脚本 2.121320 对应的量：精确值 = 3*sqrt(2)/2 = sqrt(9/2)。
"""
import itertools
import numpy as np
import sympy as sp

def enumerate_simplex_faces(i, j, k):
    bc_v = ('bc', i, j, k)
    even, odd = [], []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        v = ('c', i + dx, j + dy, k + dz)
        (even if (dx + dy + dz) % 2 == 0 else odd).append(v)
    faces = []
    for tet in (even, odd):
        simplex = [bc_v] + tet
        for combo in itertools.combinations(simplex, 3):
            faces.append(frozenset(combo))
    return faces

def translate_vertex(v, shift):
    si, sj, sk = shift
    if v[0] == 'bc':
        _, i, j, k = v
        return ('bc', i + si, j + sj, k + sk)
    _, cx, cy, cz = v
    return ('c', cx + si, cy + sj, cz + sk)

def translate_face(face, shift):
    return frozenset(translate_vertex(v, shift) for v in face)

REF_FACES = enumerate_simplex_faces(0, 0, 0)

def bc_faces(i, j, k):
    return [translate_face(f, (i, j, k)) for f in REF_FACES]

def adjacency_block(fa, fb):
    n, m = len(fa), len(fb)
    M = np.zeros((n, m), dtype=np.int64)
    for a in range(n):
        for b in range(m):
            if len(fa[a] & fb[b]) == 2:
                M[a, b] = 1
    return M

AXES = {'+x': (1,0,0), '-x': (-1,0,0), '+y': (0,1,0), '-y': (0,-1,0), '+z': (0,0,1), '-z': (0,0,-1)}
faces0 = bc_faces(0,0,0)
T = {name: adjacency_block(faces0, bc_faces(*R)) for name, R in AXES.items()}

def invert_vertex(v):
    if v[0] == 'bc':
        _, i, j, k = v
        return ('bc', -i, -j, -k)
    _, cx, cy, cz = v
    return ('c', 1 - cx, 1 - cy, 1 - cz)

def invert_face(face):
    return frozenset(invert_vertex(v) for v in face)

inv_faces0 = [invert_face(f) for f in faces0]
idx = {f: i for i, f in enumerate(faces0)}
perm = [idx[f] for f in inv_faces0]
Jmat = sp.zeros(20, 20)
for p, q in enumerate(perm):
    Jmat[q, p] = 1

I = sp.eye(20)
Vplus_basis = (Jmat - I).nullspace()
Vminus_basis = (Jmat + I).nullspace()
print("dim V+ exact:", len(Vplus_basis), "dim V- exact:", len(Vminus_basis))

Vp = sp.Matrix.hstack(*Vplus_basis)  # 20 x 10, exact rational (not orthonormal)
# Gram-Schmidt exact orthonormal not needed for residual computed via projector P = Vp (Vp^T Vp)^-1 Vp^T
G = Vp.T * Vp
Ginv = G.inv()
P = Vp * Ginv * Vp.T  # exact projector onto V+, rational

Ta = sp.Matrix(T['+x'].tolist())
TV = Ta * Vp
diff = TV - P * TV
# squared Frobenius norm = trace(diff^T diff)
sqnorm = (diff.T * diff).trace()
sqnorm = sp.nsimplify(sqnorm)
print("exact squared Frobenius residual (T_+x on V+):", sp.simplify(sqnorm))
print("sqrt:", sp.sqrt(sp.simplify(sqnorm)), float(sp.sqrt(sp.simplify(sqnorm))))

# basis-free (orthonormal-invariant) residual: trace(P_perp * Ta * P * Ta^T)
Pperp = I - P
val = (Pperp * Ta * P * Ta.T).trace()
val = sp.nsimplify(val)
print("basis-free squared residual trace(P_perp Ta P Ta^T):", val, float(val))
print("sqrt:", sp.sqrt(val), float(sp.sqrt(val)))
