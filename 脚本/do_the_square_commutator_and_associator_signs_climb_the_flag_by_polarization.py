# -*- coding: utf-8 -*-
"""
算什么：Cayley–Dickson 代数（下标 𝔽₂ⁿ，e_x e_y ＝ σ(x,y) e_{x⊕y}）的三层符号沿旗 [0] ⊂ [0x] ⊂ [0xy] ⊂ [0xyz] 逐层由上一层算出：
  q(x) := e_x² 的号 · β(x,y) := σ(x,y)σ(y,x)（交换号）· φ(x,y,z) := (e_x e_y)e_z 与 e_x(e_y e_z) 之比（结合号）。
辖域：CD 公式 (a,b)(c,d) ＝ (ac − d̄b, da ＋ bc̄)，n ＝ 3（𝕆）全量；n ＝ 4（𝕊）只作探索读数。全整数精确。
接 `互洽（二）` 结合子指数 α ＝ det · v673 载体轴（结合 ⟺ 共线）· 开放问题运算维度绑定卡 V 续提行。

预注册（写于运行之前，𝕆）：
  E1 q(x) ＝ −1 ⟺ x ≠ 0（[0x] 不退化）
  E2 β(x,y) ＝ −1 ⟺ x ∧ y ≠ 0（[0xy] 不退化）
  E3 φ(x,y,z) ＝ −1 ⟺ x ∧ y ∧ z ≠ 0（[0xyz] 有体积）
  E4 极化：β(x,y) ＝ q(x) q(y) q(x⊕y)，512 对全中
  E5 双线性缺陷：φ(x,y,z) ＝ β(x⊕y, z) β(x, z) β(y, z)，512 组全中
证伪臂（预期 FAIL）：
  C1 E5 少乘一项：φ ＝ β(x⊕y, z) β(x, z)
探索（不预注册）：𝕊 上 E4 E5 各中多少
"""
import itertools

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/do_the_square_commutator_and_associator_signs_climb_the_flag_by_polarization_results.txt"
LOG = []
def log(s=""):
    print(s); LOG.append(str(s))

def cd_mul(a, b):
    """a, b：长 2ⁿ 的整数列表（CD 代数元的坐标）。"""
    n = len(a)
    if n == 1:
        return [a[0] * b[0]]
    h = n // 2
    a1, a2, b1, b2 = a[:h], a[h:], b[:h], b[h:]
    def conj(v):
        return [v[0]] + [-t for t in v[1:]]
    def sub(u, v): return [p - q for p, q in zip(u, v)]
    def add(u, v): return [p + q for p, q in zip(u, v)]
    return sub(cd_mul(a1, b1), cd_mul(conj(b2), a2)) + add(cd_mul(b2, a1), cd_mul(a2, conj(b1)))

def sign_table(n):
    N = 2 ** n
    def e(i): return [1 if k == i else 0 for k in range(N)]
    sig = {}
    for x in range(N):
        for y in range(N):
            p = cd_mul(e(x), e(y))
            nz = [(k, v) for k, v in enumerate(p) if v]
            assert len(nz) == 1 and nz[0][0] == x ^ y and abs(nz[0][1]) == 1
            sig[(x, y)] = nz[0][1]
    return sig

def rank(vs):
    rows = [v for v in vs if v]; r = 0
    basis = []
    for v in rows:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v); r += 1
    return r

def run(n, tag, pre=True):
    N = 2 ** n
    s = sign_table(n)
    q = {x: s[(x, x)] for x in range(N)}
    beta = {(x, y): s[(x, y)] * s[(y, x)] for x in range(N) for y in range(N)}
    phi = {(x, y, z): s[(x, y)] * s[(x ^ y, z)] * s[(y, z)] * s[(x, y ^ z)]
           for x in range(N) for y in range(N) for z in range(N)}
    e1 = sum((q[x] == -1) == (x != 0) for x in range(N))
    e2 = sum((beta[(x, y)] == -1) == (rank([x, y]) == 2) for x in range(N) for y in range(N))
    e3 = sum((phi[(x, y, z)] == -1) == (rank([x, y, z]) == 3) for x in range(N) for y in range(N) for z in range(N))
    e4 = sum(beta[(x, y)] == q[x] * q[y] * q[x ^ y] for x in range(N) for y in range(N))
    e5 = sum(phi[(x, y, z)] == beta[(x ^ y, z)] * beta[(x, z)] * beta[(y, z)] for x in range(N) for y in range(N) for z in range(N))
    c1 = sum(phi[(x, y, z)] == beta[(x ^ y, z)] * beta[(x, z)] for x in range(N) for y in range(N) for z in range(N))
    return dict(N=N, e1=e1, e2=e2, e3=e3, e4=e4, e5=e5, c1=c1)

r = run(3, "O")
N = r["N"]
log("𝕆（n ＝ 3）")
log(f"  E1 q ＝ −1 ⟺ x ≠ 0 · {r['e1']}/{N}  {'PASS' if r['e1'] == N else 'FAIL'}")
log(f"  E2 β ＝ −1 ⟺ x∧y ≠ 0 · {r['e2']}/{N**2}  {'PASS' if r['e2'] == N**2 else 'FAIL'}")
log(f"  E3 φ ＝ −1 ⟺ x∧y∧z ≠ 0 · {r['e3']}/{N**3}  {'PASS' if r['e3'] == N**3 else 'FAIL'}")
log(f"  E4 β ＝ q(x)q(y)q(x⊕y) · {r['e4']}/{N**2}  {'PASS' if r['e4'] == N**2 else 'FAIL'}")
log(f"  E5 φ ＝ β(x⊕y,z)β(x,z)β(y,z) · {r['e5']}/{N**3}  {'PASS' if r['e5'] == N**3 else 'FAIL'}")
log(f"  C1 φ ＝ β(x⊕y,z)β(x,z)（少一项）· {r['c1']}/{N**3}  {'PASS' if r['c1'] == N**3 else 'FAIL（预期）'}")
s16 = run(4, "S")
M = s16["N"]
log("𝕊（n ＝ 4，探索，不预注册）")
log(f"  E1 {s16['e1']}/{M} · E2 {s16['e2']}/{M**2} · E3 {s16['e3']}/{M**3} · E4 {s16['e4']}/{M**2} · E5 {s16['e5']}/{M**3}")

open(OUT, "w", encoding="utf-8").write("\n".join(LOG) + "\n")
