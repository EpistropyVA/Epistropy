"""
is_exactness_the_self_check_being_a_boundary.py

问句：增广复形 C̃ 无环 ⟺ 恒等自检 id 在内 Hom 复形里是边界（∃h：∂h + h∂ = id，即 id 与零检 0 之间有一条边）？
      锥化、重心细分、链自同态在这条判据下各给出什么？

对象（有限单纯复形，增广：∅ 面作 −1 度）
  ∅ · pt · S⁰ · D¹ = C(pt) · C(S⁰) = sd D¹ · S¹ = ∂Δ² · Δ² = C(D¹) · C(S¹) · RP²₆（6 顶点极小三角剖分）· C(RP²₆)
  C(X) := X * {a}（锥顶 a）
系数：𝔽₂ 与 𝔽₁₀₀₀₇（ℚ 的代理：这些复形的挠只有 2，奇素数 p 上的秩与 ℚ 同）

算什么
  A  每个对象两种系数下：H̃ 是否全零 · 方程 ∂h + h∂ = id（h ∈ Hom₁(C̃,C̃)）是否可解。
     预注册：可解 ⟺ H̃ = 0，逐对象逐系数一致；
             H̃ = 0 恰为 pt · D¹ · C(S⁰) · Δ² · C(S¹) · C(RP²₆)（两系数皆然），另 RP²₆ 在 𝔽₁₀₀₀₇ 上（ℚ 无环）；
             ∅ · S⁰ · S¹ 两系数皆非零，RP²₆ 在 𝔽₂ 上非零。
     判决格（系数依赖）：RP²₆ —— 𝔽₂ 上 id 不是边界，𝔽₁₀₀₀₇ 上是。
  B  锥化：每个 C(X) 两系数皆无环；C(∅) = pt。
  C  重心细分 sd(Δⁿ)，n = 1, 2, 3：顶面数 = (n+1)! [1→2, 2→6, 3→24]；每个顶面都含重心 b（⟹ sd(Δⁿ) 是以 b 为锥顶的锥）；
     link(b) = sd(∂Δⁿ)，其 H̃ 仅 n−1 度为 1 维（球面 Sⁿ⁻¹）；sd(Δⁿ) 无环。
  D  链自同态代数 End_ch(C̃) := {f : 度 0 , ∂f = f∂}（𝔽₂）：
     预注册：dim End_ch(pt̃) = 1，幂等元 {0,1}（2 个）；
             dim End_ch(D̃¹) = 3，幂等元 6 个，非交换（≅ 上三角 T₂(𝔽₂)，即二元链 {0 < 1} 的关联代数）；
             dim End_ch(Δ̃²) = 10（原子重数 (1,2,1)：Σm² + Σmᵢmᵢ₊₁ = 6 + 4）。
     Δ̃² 的幂等元个数不预注册（无竞争模型给出数），作探索读数报出。
辖域：上列有限复形；h 的存在按线性方程组可解性判（模 p 秩），不枚举 h。
"""
import itertools
import math

import numpy as np


# ---------------- 单纯复形 ----------------
def closure(facets):
    faces = {frozenset()}
    for F in facets:
        F = tuple(sorted(F))
        for k in range(1, len(F) + 1):
            for s in itertools.combinations(F, k):
                faces.add(frozenset(s))
    return faces


def cone(faces, apex="a"):
    out = set(faces)
    for f in faces:
        out.add(f | {apex})
    return out


def graded(faces):
    deg = {}
    for f in faces:
        deg.setdefault(len(f) - 1, []).append(tuple(sorted(f, key=str)))
    for d in deg:
        deg[d].sort(key=lambda t: [str(x) for x in t])
    return deg


def boundary_mats(faces, p):
    deg = graded(faces)
    lo, hi = min(deg), max(deg)
    idx = {d: {s: i for i, s in enumerate(deg[d])} for d in deg}
    mats = {}
    for d in range(lo + 1, hi + 1):
        M = np.zeros((len(deg[d - 1]), len(deg[d])), dtype=np.int64)
        for j, s in enumerate(deg[d]):
            for i in range(len(s)):
                t = s[:i] + s[i + 1:]
                M[idx[d - 1][t], j] = ((-1) ** i) % p
        mats[d] = M
    dims = {d: len(deg[d]) for d in deg}
    return mats, dims, lo, hi


def rank_mod(M, p):
    if M.size == 0:
        return 0
    A = M.copy() % p
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        inv = pow(int(A[r, c]), p - 2, p)
        A[r] = (A[r] * inv) % p
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] = (A[i] - A[i, c] * A[r]) % p
        r += 1
        if r == rows:
            break
    return r


def reduced_betti(faces, p):
    mats, dims, lo, hi = boundary_mats(faces, p)
    b = {}
    for d in range(lo, hi + 1):
        rk_out = rank_mod(mats[d], p) if d in mats else 0
        rk_in = rank_mod(mats[d + 1], p) if (d + 1) in mats else 0
        b[d] = dims[d] - rk_out - rk_in
    return b


def id_is_boundary(faces, p):
    """∃ h (h_n : C_n → C_{n+1}) 使 ∂_{n+1} h_n + h_{n-1} ∂_n = id_{C_n} 对一切 n。"""
    mats, dims, lo, hi = boundary_mats(faces, p)
    degs = list(range(lo, hi + 1))
    # 未知元块：h_n for n in lo..hi-1（h_hi 映到 C_{hi+1} = 0）
    hblocks = [n for n in degs if n + 1 in dims]
    offs, tot = {}, 0
    for n in hblocks:
        offs[n] = tot
        tot += dims[n + 1] * dims[n]
    rows, rhs = [], []
    for n in degs:
        c = dims[n]
        eq = np.zeros((c * c, tot), dtype=np.int64)
        if n in offs:  # ∂_{n+1} h_n : vec = (I_c ⊗ ∂_{n+1}) vec(h_n)
            A = np.kron(np.eye(c, dtype=np.int64), mats[n + 1])
            eq[:, offs[n]:offs[n] + A.shape[1]] += A
        if (n - 1) in offs and n in mats:  # h_{n-1} ∂_n : vec = (∂_nᵀ ⊗ I_c) vec(h_{n-1})
            B = np.kron(mats[n].T, np.eye(c, dtype=np.int64))
            eq[:, offs[n - 1]:offs[n - 1] + B.shape[1]] += B
        rows.append(eq % p)
        rhs.append(np.eye(c, dtype=np.int64).reshape(-1, order="F"))
    A = np.vstack(rows) % p
    b = np.concatenate(rhs).reshape(-1, 1) % p
    if tot == 0:
        return not b.any()
    return rank_mod(A, p) == rank_mod(np.hstack([A, b]), p)


# ---------------- 对象 ----------------
RP2 = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 6, 2), (2, 3, 5), (3, 4, 6), (4, 5, 2), (5, 6, 3), (6, 2, 4)]
objs = {
    "∅": {frozenset()},
    "pt": closure([(0,)]),
    "S⁰": closure([(0,), (1,)]),
    "D¹=C(pt)": cone(closure([(0,)])),
    "C(S⁰)=sd D¹": cone(closure([(0,), (1,)])),
    "S¹=∂Δ²": closure([(0, 1), (1, 2), (0, 2)]),
    "Δ²=C(D¹)": cone(closure([(0, 1)])),
    "C(S¹)": cone(closure([(0, 1), (1, 2), (0, 2)])),
    "RP²₆": closure(RP2),
    "C(RP²₆)": cone(closure(RP2)),
}
PRIMES = {"𝔽₂": 2, "𝔽₁₀₀₀₇": 10007}
expected_acyclic = {
    ("pt", 2), ("pt", 10007), ("D¹=C(pt)", 2), ("D¹=C(pt)", 10007), ("C(S⁰)=sd D¹", 2), ("C(S⁰)=sd D¹", 10007),
    ("Δ²=C(D¹)", 2), ("Δ²=C(D¹)", 10007), ("C(S¹)", 2), ("C(S¹)", 10007), ("C(RP²₆)", 2), ("C(RP²₆)", 10007),
    ("RP²₆", 10007),
}

out = []
P = out.append
verdicts = []


def check(name, ok):
    verdicts.append((name, ok))
    P(f"   {name}: {'HIT' if ok else 'MISS'}")


# ---------- A ----------
okA_equiv, okA_list = True, True
for name, F in objs.items():
    for cname, p in PRIMES.items():
        b = reduced_betti(F, p)
        acyc = all(v == 0 for v in b.values())
        idb = id_is_boundary(F, p)
        nz = {d: v for d, v in b.items() if v}
        P(f"A {name:14s} {cname:9s} H̃≠0 处 {nz if nz else '无'} · id 是边界 {idb}")
        okA_equiv &= (acyc == idb)
        okA_list &= (acyc == ((name, p) in expected_acyclic))
check("A 可解 ⟺ H̃ = 0（逐对象逐系数）", okA_equiv)
check("A 无环清单与预注册一致（含 RP²₆ 系数依赖判决格）", okA_list)

# ---------- B ----------
okB = all(all(v == 0 for v in reduced_betti(cone(F), p).values())
          for F in objs.values() for p in PRIMES.values())
okB &= cone({frozenset()}) == closure([("a",)])
P(f"B 每个 C(X) 两系数皆无环 · C(∅) = pt：{okB}")
check("B", okB)

# ---------- C ----------
okC = True
for n in (1, 2, 3):
    verts = list(range(n + 1))
    simplex_faces = [frozenset(s) for k in range(1, n + 2) for s in itertools.combinations(verts, k)]
    top = frozenset(verts)
    # 重心细分 = 面偏序（去 ∅）的序复形：单形 = 面的链
    chains = []
    for perm in itertools.permutations(verts):
        chains.append(tuple(frozenset(perm[:k]) for k in range(1, n + 2)))
    sd = closure(chains)
    tops = {frozenset(c) for c in chains}
    all_have_b = all(top in c for c in tops)
    link_b = {f - {top} for f in sd if top in f}
    lb = reduced_betti(link_b, 2)
    sph = {d: v for d, v in lb.items() if v} == {n - 1: 1}
    acyc = all(v == 0 for v in reduced_betti(sd, 2).values())
    P(f"C sd(Δ{n})：顶面 {len(tops)} · (n+1)! = {math.factorial(n + 1)} · 皆含重心 {all_have_b} · link(b) 的 H̃ {lb} · sd 无环 {acyc}")
    okC &= len(tops) == math.factorial(n + 1) and all_have_b and sph and acyc
check("C", okC)


# ---------- D ----------
def chain_endos(F, p=2):
    mats, dims, lo, hi = boundary_mats(F, p)
    degs = list(range(lo, hi + 1))
    offs, tot = {}, 0
    for n in degs:
        offs[n] = tot
        tot += dims[n] * dims[n]
    rows = []
    for n in degs:  # 条件 ∂_n f_n = f_{n-1} ∂_n ，n 从 lo+1 到 hi
        if n not in mats:
            continue
        d = mats[n]  # C_n → C_{n-1}
        a, c = d.shape  # a = dim C_{n-1}, c = dim C_n
        eq = np.zeros((a * c, tot), dtype=np.int64)
        eq[:, offs[n]:offs[n] + c * c] += np.kron(np.eye(c, dtype=np.int64), d)       # vec(∂ f_n)
        eq[:, offs[n - 1]:offs[n - 1] + a * a] -= np.kron(d.T, np.eye(a, dtype=np.int64))  # vec(f_{n-1} ∂)
        rows.append(eq % p)
    A = np.vstack(rows) % p if rows else np.zeros((0, tot), dtype=np.int64)
    # 零空间基（𝔽₂）
    M = A.copy()
    r, pivcols = 0, []
    for c in range(tot):
        piv = None
        for i in range(r, M.shape[0]):
            if M[i, c]:
                piv = i
                break
        if piv is None:
            continue
        M[[r, piv]] = M[[piv, r]]
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] = (M[i] + M[r]) % 2
        pivcols.append(c)
        r += 1
    free = [c for c in range(tot) if c not in pivcols]
    basis = []
    for fc in free:
        v = np.zeros(tot, dtype=np.int64)
        v[fc] = 1
        for i, pc in enumerate(pivcols):
            v[pc] = M[i, fc] % 2
        basis.append(v)

    def unpack(v):
        return {n: v[offs[n]:offs[n] + dims[n] ** 2].reshape(dims[n], dims[n], order="F") for n in degs}

    return basis, unpack, degs


def idem_count(F):
    basis, unpack, degs = chain_endos(F)
    k = len(basis)
    cnt, commut = 0, True
    elems = []
    for coeffs in itertools.product((0, 1), repeat=k):
        v = sum((c * b for c, b in zip(coeffs, basis)), np.zeros_like(basis[0])) % 2 if k else None
        f = unpack(v)
        elems.append(f)
        if all(((f[n] @ f[n]) % 2 == f[n]).all() for n in degs):
            cnt += 1
    for f, g in itertools.combinations(elems, 2):
        if not all((((f[n] @ g[n]) - (g[n] @ f[n])) % 2 == 0).all() for n in degs):
            commut = False
            break
    return k, cnt, commut


rd = {}
for nm in ["pt", "D¹=C(pt)", "Δ²=C(D¹)"]:
    rd[nm] = idem_count(objs[nm])
    P(f"D End_ch({nm})：dim {rd[nm][0]} · 幂等元 {rd[nm][1]} · 交换 {rd[nm][2]}")
check("D pt：dim 1 · 幂等 2", rd["pt"][:2] == (1, 2))
check("D D¹：dim 3 · 幂等 6 · 非交换", rd["D¹=C(pt)"] == (3, 6, False))
check("D Δ²：dim 10", rd["Δ²=C(D¹)"][0] == 10)
P(f"D 探索读数（未预注册）：End_ch(Δ̃²) 幂等元 {rd['Δ²=C(D¹)'][1]} 个")

P("—— 汇总：" + " · ".join(f"{n} {'HIT' if v else 'MISS'}" for n, v in verdicts))
text = "\n".join(out)
print(text)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write(text + "\n")
