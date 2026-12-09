"""握手 T²（`⟦锚:K7环面即双Fano握手⟧`：标准 Fano 7 面 ＋ 一套无公共块的 STS(7) 7 面）里，两张 Fano 轮流作原点（作已注册的底），
各给出一个边界：它们是不是同一组 21 条边、号相反？两者之和是否闭合成一个新的 2 维类（单张 Fano 没有）？
也补该卡「据：脚本未注」的 H₀ H₁ H₂。
运行：python do_two_fanos_as_origin_in_turn_register_the_torus_class.py

记：c_A ＝ Fano A 的 7 个面（按环面的相容定向取号）之和 · c_B 同 · E ＝ 21 条边
预注册：
P1 A ∪ B 每边恰属 2 面、每点 link 为单圈；H₀ H₁ H₂ ＝ ℤ, ℤ², ℤ，无挠（ℤ 上 Smith 标准形）
P2 ker ∂₂ 一维，生成元各分量 ±1 ⟹ 相容定向存在且唯一（差总号）
P3 ∂c_A ＝ −∂c_B，且二者都是 21 条边各 ±1（每边恰一次）⟹ 「两个 ± 边界」
P4 单张 Fano（W² 载体）：H₀ H₁ H₂ ＝ ℤ, ℤ⁸, 0 ⟹ 单张不闭、没有 2 维类
P5 以 A 为底：相对链只剩 B 的 7 面，H₂(T², A) ＝ ℤ⁷；长正合列秩 0 → 1 → 7 → 8 → 2 → 0 交错和 0；c_B 的边界在 H₁(A) 里为 0 ⟹ c_B 提升为 H₂(T²) 的生成元 c_A ＋ c_B
P6 𝔽₂ 上 ∂c_A ＝ ∂c_B（号消失），c_A ＋ c_B 仍是闭链：± 之分只在 ℤ 上
P8 Aut(T₇)（7 点置换保 14 面）阶 42，保 A 的 21、换 A↔B 的 21；交换 A、B 的元是否翻转 T₇ 的定向（[T₇] ↦ ±[T₇]）——预期：全部保定向（T₇ 手征，镜像是另一个标号环面）
C1（证伪臂）B 换成与 A 共一块的 STS(7) ⟹ 某边属 3 面或 1 面、P1 FAIL
"""
import itertools
import sympy as sp

NZ = [v for v in itertools.product((0, 1), repeat=3) if any(v)]
idx = {v: i for i, v in enumerate(NZ)}
xor = lambda a, b: tuple((x + y) % 2 for x, y in zip(a, b))
A = sorted({tuple(sorted((idx[a], idx[b], idx[xor(a, b)]))) for a, b in itertools.combinations(NZ, 2)})
assert len(A) == 7


def sts_all():
    out = []
    for blocks in itertools.combinations(itertools.combinations(range(7), 3), 7):
        if all(sum(1 for t in blocks if a in t and c in t) == 1 for a, c in itertools.combinations(range(7), 2)):
            out.append(sorted(blocks))
    return out


STS = sts_all()
partners = [s for s in STS if not set(map(tuple, s)) & set(A)]
sharing = [s for s in STS if 0 < len(set(map(tuple, s)) & set(A)) < 7]
E = list(itertools.combinations(range(7), 2))
eix = {e: i for i, e in enumerate(E)}


def d2(faces):
    M = sp.zeros(len(E), len(faces))
    for j, (a, b, c) in enumerate(faces):
        for (u, v), s in (((b, c), 1), ((a, c), -1), ((a, b), 1)):
            M[eix[(u, v)], j] = s
    return M


def d1():
    M = sp.zeros(7, len(E))
    for j, (u, v) in enumerate(E):
        M[u, j] = -1; M[v, j] = 1
    return M


def homology(faces):
    D1, D2 = d1(), d2(faces)
    r1, r2 = D1.rank(), D2.rank()
    b = (7 - r1, len(E) - r1 - r2, len(faces) - r2)
    # 挠：∂₂ 的 Smith 标准形非零对角元是否全为 1
    from sympy.matrices.normalforms import smith_normal_form
    snf = smith_normal_form(D2, domain=sp.ZZ)
    diag = [snf[i, i] for i in range(min(snf.shape)) if snf[i, i] != 0]
    return b, all(abs(x) == 1 for x in diag)


def surface_ok(faces):
    if len(set(map(tuple, faces))) != len(faces):   # 共块 ⟹ 重面；边计数仍各 2，拦不住（首跑 C1 在 link 遍历处崩）
        return False
    cnt = {e: 0 for e in E}
    for f in faces:
        for e in itertools.combinations(f, 2):
            cnt[e] += 1
    if set(cnt.values()) != {2}:
        return False
    for v in range(7):   # link 单圈
        lk = [tuple(x for x in f if x != v) for f in faces if v in f]
        adj = {}
        for a, b in lk:
            adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
        if any(len(n) != 2 for n in adj.values()):
            return False
        seen, cur, prev = {lk[0][0]}, lk[0][1], lk[0][0]
        while cur not in seen:
            seen.add(cur); nxt = [x for x in adj[cur] if x != prev][0]; prev, cur = cur, nxt
        if len(seen) != len(adj):
            return False
    return True


res = {}
B = partners[0]
T = A + [tuple(f) for f in B]
hT, tfT = homology(T)
res["P1 闭曲面 · H ＝ ℤ, ℤ², ℤ · 无挠"] = surface_ok(T) and hT == (1, 2, 1) and tfT
ker = d2(T).nullspace()
v = ker[0] / max(abs(x) for x in ker[0])
res["P2 相容定向唯一（ker ∂₂ 一维 · 分量 ±1）"] = len(ker) == 1 and all(abs(x) == 1 for x in v)
cA = sp.Matrix(list(v[:7]) + [0] * 7); cB = sp.Matrix([0] * 7 + list(v[7:]))
DA, DB = d2(T) * cA, d2(T) * cB
res["P3 ∂c_A ＝ −∂c_B · 各为 21 边各 ±1"] = DA == -DB and all(abs(x) == 1 for x in DA)
hA, tfA = homology(A)
res["P4 单张 Fano：ℤ, ℤ⁸, 0"] = hA == (1, 8, 0) and tfA
ranks = [0, hT[2], 7, hA[1], hT[1], 0]
res["P5 以 A 为底：H₂(T²,A) ＝ ℤ⁷ · 长正合列 1−7＋8−2 ＝ 0 · c_B 提升为 c_A＋c_B"] = \
    hT[2] - 7 + hA[1] - hT[1] == 0 and sp.Matrix(list(v)) == cA + cB and (d2(A) * sp.Matrix(list(v[:7]))) == DA
# P5 里「∂c_B 在 H₁(A) 为 0」：∂c_B ＝ −∂c_A 是 A 内的边界 ⟸ P3
DA2 = [int(x) % 2 for x in DA]; DB2 = [int(x) % 2 for x in DB]
res["P6 𝔽₂ 上 ∂c_A ＝ ∂c_B（全 21 边）"] = DA2 == DB2 == [1] * 21
bad = A + [tuple(f) for f in sharing[0]]
res["C1 证伪臂：B 与 A 共块（应 FAIL）"] = surface_ok(bad)
print(f"STS(7) {len(STS)} · A 的无公共块伙伴 {len(partners)} · 共块的 {len(sharing)}")
print(f"T² 的 H 秩 {hT} · 单张 Fano 的 H 秩 {hA} · 长正合列秩 {ranks}")
print(f"相容定向下 A 面号 {list(v[:7])} · B 面号 {list(v[7:])}")
ok_all = all(surface_ok(A + [tuple(f) for f in p]) and homology(A + [tuple(f) for f in p])[0] == (1, 2, 1) for p in partners)
res["P7 8 个伙伴逐个皆成 T²"] = ok_all and len(partners) == 8

def perm_sign(t):
    s_ = 1
    t = list(t)
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            if t[i] > t[j]:
                s_ = -s_
    return s_


coef = {tuple(f): v[i] for i, f in enumerate(T)}
setA, setT = set(A), set(map(tuple, T))
aut = []
for pm in itertools.permutations(range(7)):
    img = {tuple(sorted(pm[x] for x in f)) for f in T}
    if img == setT:
        w = {}
        for f in T:
            g = tuple(pm[x] for x in f)
            w[tuple(sorted(g))] = coef[tuple(f)] * perm_sign(g)
        sign = 1 if all(w[f] == coef[f] for f in coef) else (-1 if all(w[f] == -coef[f] for f in coef) else 0)
        keepsA = {tuple(sorted(pm[x] for x in f)) for f in A} == setA
        aut.append((keepsA, sign))
nA = sum(1 for k, _ in aut if k); nswap = len(aut) - nA
signs = {(k, sg) for k, sg in aut}
print(f"|Aut(T₇)| {len(aut)} · 保 A {nA} · 换 A↔B {nswap} · (保A?, 定向号) 出现 {sorted(signs)}")
res["P8 Aut 42 ＝ 21 ＋ 21 · 全保定向（交换 A↔B 不翻号）"] = len(aut) == 42 and nA == 21 and signs == {(True, 1), (False, 1)}
for k, val in res.items():
    print(k, "PASS" if val else "FAIL")
