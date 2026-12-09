"""问：框架里散在各处的「4」，哪些是同一个对象 —— 锚 e₇ ＋ e₇ 纤维里的一个标架（＝ 一条不过 e₇ 的线的补集）？
标号：e_k ↔ k 的二进制（e₁=001 … e₇=111）；锚 e₇；L∞ = {e₂,e₄,e₆}（协边表 2.3）；SC 三轴 {e₁,e₂,e₄}（`⟦锚:e7纤维四标架⟧`）。

候选（各处原文的对象）：
  T_odd            W² `⟦锚:ToddTeven身份⟧`「T_odd = {e₁,e₂,e₄,e₇}」，与 T_even∖0 = circle 成 4:3
  ℍ⊥(L)            Fano「任一 Fano 线(3点)+标量1 → ℍ … 剩余4点 =: ℍ⊥」，3.10 的 4/3 = |ℍ⊥|/|ℍ∩L|
  仿射 4 点         协边表 2.3「PG\\L∞ … Affine=4点」，再劈 1+3（2.3.3 第二支：独点 e₇ · triplet {e₁,e₃,e₅}）
  4 条体对角        {v, v+111}（含 {000,111}）
  V₄               Stab(e₇) ≅ S₄ 的正规 Klein 四元子群

预注册（先写预期，再跑）：
  P1 PASS：T_odd ＝ e₇ ＋ SC 三轴标架；T_even∖0 ＝ 该标架的两两和线（circle）
  P2 PASS：7 条线 L 中，ℍ⊥(L) ∋ e₇ 恰 4 条（不过 e₇ 的线），此时 ℍ⊥(L) ∖ {e₇} 是 e₇ 纤维标架，4 条线 ↔ 4 标架双射；过 e₇ 的 3 条线给出的 ℍ⊥ 不含 e₇
  P3 PASS：L = L∞ 时 ℍ⊥ ＝ 2.3 的仿射 4 点 ＝ {e₇} ∪ {e₁,e₃,e₅}，triplet 即 2.3.3 第二支的 triplet
  P4 PASS：W² 的 4:3（T_odd : circle）与 Fano 的 4/3（ℍ⊥(L∞) : L∞）同在一条 Stab(e₇)-轨道：存在 g 把前一对整体送到后一对，个数 ＝ 6（＝ 标架稳定子 S₃ 的阶）
  P5 FAIL 预期（证伪臂·体对角不是标架）：4 条体对角在 Stab(e₇) 下不是一条轨道（预期 1 ＋ 3）
  P6 PASS：3 条非 e₇ 体对角 ↔ 4 标架的 3 种两两配对（每条对角的两端各在 2 个标架，两端的标架对互补）
  P7 PASS：Stab(e₇) → Sym(3 条非 e₇ 体对角) 的核阶 4，且在 4 标架上单正则（V₄ 正是「体对角看不见、标架看得见」的那部分对称）
  P8 PASS（辖域臂）：换锚为 e₁，P2 的计数（4／3）不变 ⟹ 「4 ＝ 锚 ＋ 标架」只依赖锚的选取，不依赖 e₇ 本身
辖域：𝔽₂³ 全 8 点、GL(3,2) 168 元全枚举，整数精确。不在本脚本：Cℓ(1,3) 四生成元 · Goldstone 4 自由度 · d_c = 4 · Casimir 8/6（非 𝔽₂³ 上的锚—标架结构，证据面外）。
"""
import itertools

V = list(itertools.product([0, 1], repeat=3))
Z = (0, 0, 0)
add = lambda a, b: tuple((x + y) % 2 for x, y in zip(a, b))
e = {k: tuple(int(c) for c in format(k, '03b')) for k in range(1, 8)}
name = {v: f'e{k}' for k, v in e.items()}
NZ = [e[k] for k in range(1, 8)]
LINES = sorted({frozenset({a, b, add(a, b)}) for a, b in itertools.combinations(NZ, 2)}, key=sorted)


def indep3(a, b, c):
    s = {Z}
    for v in (a, b, c):
        s |= {add(x, v) for x in s}
    return len(s) == 8


def fiber(p):
    return [frozenset(t) for t in itertools.combinations([v for v in NZ if v != p], 3)
            if add(add(t[0], t[1]), t[2]) == p and indep3(*t)]


def app(m, v):
    out = Z
    for bit, col in zip(v, m):
        if bit:
            out = add(out, col)
    return out


GL = [m for m in itertools.product(NZ, repeat=3) if indep3(*m)]
S = lambda X: {name[v] for v in X}
res = {}
E7 = e[7]
FR = fiber(E7)
STAB = [m for m in GL if app(m, E7) == E7]
pairsum = lambda F: frozenset(add(a, b) for a, b in itertools.combinations(F, 2))

# P1
SC = frozenset({e[1], e[2], e[4]})
T_odd = {v for v in V if sum(v) % 2 == 1}
T_even0 = {v for v in V if sum(v) % 2 == 0} - {Z}
res['P1'] = (SC in FR and T_odd == SC | {E7} and pairsum(SC) == T_even0, f'T_odd={sorted(S(T_odd))} · circle={sorted(S(T_even0))}')

# P2
perp = {L: frozenset(NZ) - L for L in LINES}
with7 = [L for L in LINES if E7 in perp[L]]
frames_from = {perp[L] - {E7} for L in with7}
res['P2'] = (len(with7) == 4 and frames_from == set(FR) and all(E7 not in perp[L] for L in LINES if E7 in L),
             f'ℍ⊥∋e₇ 的线 {len(with7)} 条 · 所得 {len(frames_from)} 个皆 e₇ 纤维标架 {frames_from == set(FR)}')

# P3
Linf = frozenset({e[2], e[4], e[6]})
trip = frozenset({e[1], e[3], e[5]})
res['P3'] = (perp[Linf] == trip | {E7} and trip in FR, f'ℍ⊥(L∞)={sorted(S(perp[Linf]))}')

# P4
g_ok = [m for m in STAB if {app(m, v) for v in T_odd} == perp[Linf] and {app(m, v) for v in T_even0} == Linf]
res['P4'] = (len(g_ok) == 6, f'把 (T_odd, circle) 送到 (ℍ⊥(L∞), L∞) 的 g 个数 {len(g_ok)}')

# P5
diag = sorted({frozenset({v, add(v, E7)}) for v in V}, key=sorted)
orb, seen = [], set()
for d in diag:
    if d in seen:
        continue
    o = {frozenset(app(m, v) for v in d) for m in STAB}
    seen |= o
    orb.append(len(o))
res['P5'] = (orb == [4], f'体对角轨道 {sorted(orb)}')

# P6
nd = [d for d in diag if E7 not in d]
fpair = lambda p: frozenset(i for i, F in enumerate(FR) if p in F)
ok6 = all(len(fpair(a)) == 2 and fpair(a) | fpair(b) == frozenset(range(4)) and not (fpair(a) & fpair(b))
          for a, b in (sorted(d) for d in nd))
res['P6'] = (ok6 and len(nd) == 3, '每条非 e₇ 对角两端 ↔ 互补标架对（4 标架的一种两两配对）')

# P7
def on_diag(m):
    return tuple(nd.index(frozenset(app(m, v) for v in d)) for d in nd)
ker = [m for m in STAB if on_diag(m) == (0, 1, 2)]
reg = len(ker) == 4 and all(len({frozenset(app(m, v) for v in F) for m in ker}) == 4 for F in FR[:1]) \
    and all(sum(frozenset(app(m, v) for v in F) == F for m in ker) == 1 for F in FR)
res['P7'] = (reg, f'核阶 {len(ker)} · 在标架上单正则 {reg}')

# P8
E1 = e[1]
w1 = [L for L in LINES if E1 in perp[L]]
res['P8'] = (len(w1) == 4 and {perp[L] - {E1} for L in w1} == set(fiber(E1)), f'锚 e₁：ℍ⊥∋锚 {len(w1)} 条')

expect = {'P1': True, 'P2': True, 'P3': True, 'P4': True, 'P5': False, 'P6': True, 'P7': True, 'P8': True}
print('e₇ 纤维标架', [sorted(S(F)) for F in FR])
for k in sorted(res):
    got, note = res[k]
    print(f'{k} 预期 {"PASS" if expect[k] else "FAIL"} · 实 {"PASS" if got else "FAIL"} · {"✓" if got == expect[k] else "✗ 与预注册不符"} · {note}')
