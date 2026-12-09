"""SC 的 111 片（x+y+z ∈ {0,1}）是蜂窝格；它模 2 与模 7 各商出什么，两种标号对得上几成。

对象：
  片 S：0 层（坐标和 0）与 1 层（坐标和 1）的格点，0 层 → 1 层走 +e_i，1 层 → 0 层走 −e_i。
  平移格 L = {v ∈ ℤ³ : Σv = 0}。
  模 2：位置 mod 2ℤ³ ⟹ 𝔽₂³ 位置标号（W² §4.1 的 T_odd／T_even 二部）。
  模 7：ψ(x,y,z) = x + 2y + 4z mod 7（与坐标轮换等变：轮换一次 ψ 乘 2），Λ₇ = ker ψ ∩ L。
  𝔽₈ = 𝔽₂[t]/(t³+t²+1)，β = t，正规基 (β, β², β⁴) ↔ SC 标号表（互洽（二）「𝔽₂ 的盲区」节）。

闸：
  G1  片每点度 3（片内），且 0 层只走 +e_i、1 层只走 −e_i
  G2  模 2：顶点 8 · 棱 12 · 二部按标号重量奇偶 ⟹ Q₃；去掉 000 余 9 棱、111 度 3（W² §4.1）
  G3  模 7（Λ₇，每层 7 类）：顶点 14 · 棱 21 · 1 层类 ℓ 邻 0 层类 ℓ−1, ℓ−2, ℓ−4 ⟹ 经离散对数 k ↦ β^k
      每个 1 层类的三个邻点在 𝔽₂³ 中和为 0（Fano 线），7 类给出全部 7 条线 ⟹ Heawood
  G4  公共商（2Λ₇）：每层类数 28 · 顶点 56 · 棱 84 · 六边形面 28
  G5  + 步：ψ 增量 {1,2,4} 与标号表 x₊,y₊,z₊ 的离散对数逐轴相等
  R1  读数（不是闸）：− 步的 ψ 增量（乘法逆 β^{−k}）与标号表 x₋ = x₊ ⊕ 111（加法补）逐轴比较，
      两者之间的置换是 𝔽₈ 的哪个映射
  F1  证伪臂：镜像 ψ' = x + 4y + 2z ⟹ G5 必 FAIL（+ 步逐轴不等），G3 仍 PASS（另一手征的 Heawood）
"""
import itertools

# ---------- 𝔽₈ ----------
def f8_mul(a, b):  # 多项式基，位 i = t^i，模 t³+t²+1
    r = 0
    for i in range(3):
        if b >> i & 1: r ^= a << i
    for i in (4, 3):
        if r >> i & 1: r ^= 0b1101 << (i - 3)
    return r
beta = 0b010
pw = [1]
for _ in range(6): pw.append(f8_mul(pw[-1], beta))
nb = [pw[1], pw[2], pw[4]]          # 正规基 β, β², β⁴
def to_normal(p):                    # 多项式基 → 正规基坐标串 (c_β, c_β², c_β⁴)
    for c in itertools.product((0, 1), repeat=3):
        s = 0
        for ci, bi in zip(c, nb):
            if ci: s ^= bi
        if s == p: return c
dlog = {to_normal(pw[k]): k for k in range(7)}   # 正规基标号 → 指数
label = {'x+': (1,0,0), 'y+': (0,1,0), 'z+': (0,0,1), 'x-': (0,1,1), 'y-': (1,0,1), 'z-': (1,1,0)}

results = []
def gate(name, ok, note=""):
    results.append((name, ok)); print(f"{name:3s} {'PASS' if ok else 'FAIL'}  {note}")

E = [(1,0,0), (0,1,0), (0,0,1)]
R = 6
pts = [(x, y, z) for x in range(-R, R+1) for y in range(-R, R+1) for z in range(-R, R+1) if x+y+z in (0, 1)]
P = set(pts)
def nbrs(p):
    s = sum(p); sg = 1 if s == 0 else -1
    return [tuple(p[i] + sg * e[i] for i in range(3)) for e in E]
inner = [p for p in pts if max(map(abs, p)) <= R - 2]
gate("G1", all(all(q in P and sum(q) in (0, 1) for q in nbrs(p)) for p in inner), f"内部 {len(inner)} 点度 3")

def quotient(key):
    V = {(sum(p), key(p)) for p in inner}
    Ed = {frozenset([(sum(p), key(p)), (sum(q), key(q))]) for p in inner for q in nbrs(p) if q in P}
    return V, Ed

def run(psi_w, tag):
    psi = lambda p: (psi_w[0]*p[0] + psi_w[1]*p[1] + psi_w[2]*p[2]) % 7
    V7, E7 = quotient(psi)
    ok_counts = len(V7) == 14 and len(E7) == 21
    lines = set()
    for l in range(7):
        nb3 = [k for k in range(7) if frozenset([(1, l), (0, k)]) in E7]
        s = (0, 0, 0)
        for k in nb3:
            s = tuple(a ^ b for a, b in zip(s, to_normal(pw[k])))
        lines.add((frozenset(nb3), s == (0, 0, 0)))
    ok_lines = len(lines) == 7 and all(z for _, z in lines)
    plus = {a: psi_w[i] % 7 for i, a in enumerate(['x+', 'y+', 'z+'])}
    minus = {a: (-psi_w[i]) % 7 for i, a in enumerate(['x-', 'y-', 'z-'])}
    g5 = all(plus[a] == dlog[label[a]] for a in plus)
    return ok_counts and ok_lines, g5, plus, minus

V2, E2 = quotient(lambda p: tuple(c % 2 for c in p))
par_ok = all((sum(a[1]) % 2) != (sum(b[1]) % 2) for a, b in (tuple(e) for e in E2))
E2m = [e for e in E2 if not any(v[1] == (0, 0, 0) for v in e)]
deg111 = sum(1 for e in E2m if any(v[1] == (1, 1, 1) for v in e))
gate("G2", len(V2) == 8 and len(E2) == 12 and par_ok and len(E2m) == 9 and deg111 == 3,
     f"顶点 {len(V2)} · 棱 {len(E2)} · 去 000 余 {len(E2m)} 棱 · 111 度 {deg111}")

g3, g5, plus, minus = run((1, 2, 4), "ψ")
gate("G3", g3, "ψ = x+2y+4z：14 顶点 · 21 棱 · 7 类各给一条 Fano 线")

V28, E28 = quotient(lambda p: (tuple(c % 2 for c in p), (p[0] + 2*p[1] + 4*p[2]) % 7))
F28 = len(E28) - len(V28)            # 环面 χ = 0
gate("G4", len(V28) == 56 and len(E28) == 84 and F28 == 28, f"顶点 {len(V28)} · 棱 {len(E28)} · 面 {F28}")

gate("G5", g5, "+ 步 ψ 增量 " + str(plus) + " ＝ 标号离散对数 " + str({a: dlog[label[a]] for a in plus}))

print("\nR1 读数 · − 步")
perm = {}
for a in ['x-', 'y-', 'z-']:
    k_psi, k_lab = minus[a], dlog[label[a]]
    perm[k_lab] = k_psi
    print(f"  {a}: ψ 增量 {k_psi}（β^{k_psi}，乘法逆）  标号 {label[a]} = β^{k_lab}（x₊⊕111，加法补）")
for name, m in [("x↦x²", 2), ("x↦x⁴", 4), ("x↦x⁻¹", 6)]:
    print(f"  标号指数 → ψ 指数 是 {name}：", all((k * m) % 7 == v for k, v in perm.items()))

g3m, g5m, plusm, _ = run((1, 4, 2), "ψ'")
gate("F1", g3m and not g5m, f"镜像 ψ' = x+4y+2z：Heawood {g3m} · + 步逐轴相等 {g5m}（应为 False）")

print("\n总判：", "ALL PASS" if all(ok for _, ok in results) else "有 FAIL")
