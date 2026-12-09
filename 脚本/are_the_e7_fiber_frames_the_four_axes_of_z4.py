"""问：𝔽₂³（SC 立方体标号，e₇ ＝ 111）里 e₇ 纤维的 4 个标架，是不是 ℤ⁴ 的 4 根轴（BCC ＝ ℤ⁴ 沿 (1,1,1,1) 投影）？

对象：
  标架 F    := {a,b,c} ⊂ 𝔽₂³∖{0,111}，线性无关且 a+b+c = 111（e₇ 纤维）
  非平凡点  := 𝔽₂³∖{000,111}（6 个）
  余线 L    := 不过 111 的 Fano 线（4 条）
  4-立方体  := {0,1}⁴ 按重数分层 1·4·6·4·1；ℤ⁴ 轴 ＝ 重 1；投影沿 (1,1,1,1) 到 1^⊥
候选对应 Φ（只用组合，不用度量）：
  0000 ↦ 000 · 1111 ↦ 111 · e_i ↦ F_i · e_i+e_j ↦ F_i ∩ F_j 的那一点 · 1111−e_i ↦ L_i（与 F_i 不交的余线）

预注册（先写预期，再跑）：
  V1 PASS 预期：Stab_GL(3,2)(111) 阶 24，在 4 标架上忠实（像 ＝ S₄）
  V2 PASS 预期：每个非平凡点恰在 2 个标架里 ⟹ 点 ↔ 标架二元子集，双射
  V3 PASS 预期：对径点 {p, p+111} ↔ 互补二元子集（{i,j} ↔ {k,l}）
  V4 PASS 预期：每个标架在 6 点里的补集是一条余线 ⟹ F_i ↦ L_i 双射
  V5 PASS 预期：Φ 是双射，且 Stab(111) 经 V1 的同构 ≅ S₄（坐标置换）时 Φ 等变；覆盖关系（重 k ≤ 重 k+1）↔ 包含／属于
  V6 FAIL 预期（证伪臂·几何群）：T_d := {x ↦ πx+v : π∈S₃, v∈T_even}（SC 立方体 {0,1}³ 自身的几何对称：坐标置换 ＋ 偶重平移，作用在 8 角；≠ ℤ⁴ 坐标置换经 BCC 投影的那个 T_d，后者即 Stab(e₇) 的作用、保持标架）
                                不保持标架集 ⟹ Φ 不是 T_d 等变（对应住 𝔽₂ 层，不住 3D 度量层）
  V7 FAIL 预期（证伪臂·度量）：SC 角点位置 与 Φ 对应的 4-立方体顶点的投影位置，两两距离不成比例
  V8 FAIL 预期（证伪臂·取全体标架）：把「e₇ 纤维」放宽为全部 28 个标架，V2（每点恰在 2 个标架）不成立
  V9 PASS 预期：Φ⁻¹(SC 8 角点) ＝ {0,1}⁴ 的偶重 8 顶点（一个 16-胞），立方体 4 条体对角 {v, v+111} ↔ 4-立方体互补对（16-胞对顶）；
                奇重 8 顶点 ↔ 4 标架 ＋ 4 余线（另一个 16-胞，BCC 投影下落到立方体 8 角）
  V10 PASS 预期（W³ 甲板）：W³ 8 份共享的甲板 x ↦ x＋111（`⟦锚:共享的是甲板⟧`）经 Φ 是 {0,1}⁴ 的取补，投影后是中心反演 p ↦ −p；
                16 个顶点里投影塌成一点的只有 {0000,1111} ＝ {000,111} 那一条（e₇ 线段 ＝ 投影核线 (1,1,1,1)）
辖域：𝔽₂³ 全 8 点、GL(3,2) 全 168 元枚举；整数精确，度量侧用有理数平方距离。
"""
import itertools
from fractions import Fraction as Q

V = list(itertools.product([0, 1], repeat=3))
Z, E7 = (0, 0, 0), (1, 1, 1)
add = lambda a, b: tuple((x + y) % 2 for x, y in zip(a, b))
NZ = [v for v in V if v != Z]
PTS = [v for v in NZ if v != E7]


def span(*vs):
    s = {Z}
    for v in vs:
        s |= {add(x, v) for x in s}
    return s


def indep3(a, b, c):
    return len(span(a, b, c)) == 8


def app(m, v):
    out = Z
    for bit, col in zip(v, m):
        if bit:
            out = add(out, col)
    return out


GL = [m for m in itertools.product(NZ, repeat=3) if indep3(*m)]
STAB = [m for m in GL if app(m, E7) == E7]
FR = sorted([frozenset(t) for t in itertools.combinations(PTS, 3)
             if add(add(t[0], t[1]), t[2]) == E7 and indep3(*t)], key=sorted)
LINES = [frozenset({a, b, add(a, b)}) for a, b in itertools.combinations(NZ, 2)]
LINES = sorted(set(LINES), key=sorted)
COLINES = [l for l in LINES if E7 not in l]
res = {}

# V1
img = {tuple(FR.index(frozenset(app(m, v) for v in F)) for F in FR) for m in STAB}
res['V1'] = (len(STAB) == 24 and len(img) == 24, f'|Stab|={len(STAB)} 像 {len(img)}')

# V2
pair = {p: frozenset(i for i, F in enumerate(FR) if p in F) for p in PTS}
res['V2'] = (all(len(s) == 2 for s in pair.values()) and len(set(pair.values())) == 6,
             f'每点所在标架数 {sorted(len(s) for s in pair.values())}')

# V3
comp = lambda s: frozenset(range(4)) - s
res['V3'] = (all(pair[add(p, E7)] == comp(pair[p]) for p in PTS), '对径 ↔ 互补')

# V4
co = {}
for i, F in enumerate(FR):
    c = frozenset(PTS) - F
    co[i] = c
res['V4'] = (all(c in COLINES for c in co.values()) and len(set(co.values())) == 4,
             f'补集是余线 {sum(c in COLINES for c in co.values())}/4')

# V5 · Φ
def phi(t):
    w = sum(t)
    if w == 0:
        return ('pt', Z)
    if w == 4:
        return ('pt', E7)
    ones = frozenset(i for i in range(4) if t[i])
    if w == 1:
        return ('F', next(iter(ones)))
    if w == 3:
        return ('L', next(iter(frozenset(range(4)) - ones)))
    (p,) = [p for p in PTS if pair[p] == ones]
    return ('pt', p)


T4 = list(itertools.product([0, 1], repeat=4))
images = [phi(t) for t in T4]
bij = len(set(images)) == 16
ok_eq = True
for m in STAB:
    perm = [FR.index(frozenset(app(m, v) for v in F)) for F in FR]      # 坐标 i ↦ perm[i]
    for t in T4:
        t2 = [0] * 4
        for i in range(4):
            t2[perm[i]] = t[i]
        a = phi(t)
        if a[0] == 'pt':
            ga = ('pt', app(m, a[1]))
        elif a[0] == 'F':
            ga = ('F', perm[a[1]])
        else:
            ga = ('L', perm[a[1]])
        if ga != phi(tuple(t2)):
            ok_eq = False


def inc(x, y):          # x 覆盖于 y 之下（组合侧）
    if x[0] == 'pt' and y[0] == 'F':
        return x[1] in FR[y[1]]
    if x[0] == 'pt' and y[0] == 'L':
        return x[1] in co[y[1]]
    if x[0] == 'F' and y[0] == 'pt':        # e_i ≤ e_i+e_j  ⟺  点 ∈ F_i
        return y[1] in FR[x[1]]
    if x[0] == 'pt' and y[0] == 'L':
        return x[1] in co[y[1]]
    return None


cover_ok = True
for a, b in itertools.product(T4, repeat=2):
    if sum(b) == sum(a) + 1 and all(x <= y for x, y in zip(a, b)) is not None:
        le = all(x <= y for x, y in zip(a, b))
        A, B = phi(a), phi(b)
        if sum(a) == 1 and sum(b) == 2:
            if (B[1] in FR[A[1]]) != le:
                cover_ok = False
        if sum(a) == 2 and sum(b) == 3:
            if (A[1] in co[B[1]]) != le:
                cover_ok = False
res['V5'] = (bij and ok_eq and cover_ok, f'双射 {bij} · Stab 等变 {ok_eq} · 覆盖↔属于 {cover_ok}')

# V6 · T_d
EVEN = [v for v in V if sum(v) % 2 == 0]
TD = []
for pi in itertools.permutations(range(3)):
    for v in EVEN:
        TD.append(lambda x, pi=pi, v=v: add(tuple(x[pi[k]] for k in range(3)), v))
keeps = all({frozenset(g(x) for x in F) for F in FR} == set(FR) for g in TD)
res['V6'] = (keeps, f'T_d（{len(TD)} 元）保持标架集：{keeps}')

# V7 · 度量
def proj(t):            # 1^⊥ 上的坐标，用 4 维有理向量表示
    s = Q(sum(t), 4)
    return tuple(Q(x) - s for x in t)


def d2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


pos_sc = {('pt', p): tuple(Q(x) for x in p) for p in V}
pairs = [(a, b) for a, b in itertools.combinations(T4, 2) if phi(a)[0] == 'pt' and phi(b)[0] == 'pt']
ratios = {d2(proj(a), proj(b)) / d2(pos_sc[phi(a)], pos_sc[phi(b)]) for a, b in pairs
          if d2(pos_sc[phi(a)], pos_sc[phi(b)]) != 0}
res['V7'] = (len(ratios) == 1, f'SC 角点距² 与投影距² 之比的取值 {sorted(ratios)}')

# V8 · 全体标架
ALLFR = [frozenset(t) for t in itertools.combinations(NZ, 3) if indep3(*t)]
cnt = sorted({sum(p in F for F in ALLFR) for p in NZ})
res['V8'] = (cnt == [2], f'全体标架 {len(ALLFR)} 个，每点所在个数 {cnt}')

even = {t for t in T4 if sum(t) % 2 == 0}
pre = {t for t in T4 if phi(t)[0] == 'pt'}
anti = all(phi(tuple(1 - x for x in t)) == ('pt', add(phi(t)[1], E7)) for t in pre)
odd_img = sorted(phi(t)[0] for t in T4 if sum(t) % 2 == 1)
res['V9'] = (pre == even and anti and odd_img == ['F'] * 4 + ['L'] * 4,
             f'SC 角点之原像＝偶重 {pre == even} · 体对角↔互补 {anti} · 奇重↦ {odd_img.count("F")} 标架 ＋ {odd_img.count("L")} 余线')
deck_ok = all(phi(tuple(1 - x for x in tt)) == ('pt', add(phi(tt)[1], E7)) for tt in T4 if phi(tt)[0] == 'pt')
inv_ok = all(proj(tuple(1 - x for x in tt)) == tuple(-x for x in proj(tt)) for tt in T4)
zero = [tt for tt in T4 if all(x == 0 for x in proj(tt))]
res['V10'] = (deck_ok and inv_ok and sorted(zero) == [(0, 0, 0, 0), (1, 1, 1, 1)],
              f'甲板 ↔ 取补 {deck_ok} · 取补投影 ＝ 中心反演 {inv_ok} · 投影到原点的顶点 {zero}')
expect = {'V10': True, 'V9': True, 'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': False, 'V7': False, 'V8': False}
print('e₇ 纤维标架', [sorted(F) for F in FR])
print('余线', [sorted(l) for l in COLINES])
for k in sorted(res):
    got, note = res[k]
    print(f'{k} 预期 {"PASS" if expect[k] else "FAIL"} · 实 {"PASS" if got else "FAIL"} · {"✓" if got == expect[k] else "✗ 与预注册不符"} · {note}')
