"""
is_one_sharp_the_idempotent_self_checks_of_the_unit.py

问句：「1 是 1」的自检 ＝ 单位到自身的映射。在加了一个基点的世界里（1# := 1₊ = 1 ⊔ {#}），
      自检全体是否恰为 {0, 1}（0 ＝ 被加进来的 # 点所给的零映射），其中正合（可逆）的只剩 1？
      0 → R →u R → 0 正合是否恰为「u 可逆」，正合 ∧ 幂等是否恰为 u ＝ 1？

记号
  Set：有限集与映射；n := {1..n}，0 := ∅。
  Set_*：带基点有限集与保基点映射；X₊ := X ⊔ {#}（# 为基点）；零对象 0_* := ∅₊ = {#}。
  ∨ ：带基点不交并（基点粘合）；∧ ：smash 积 X ∧ Y := (X × Y)/(X × {#} ∪ {#} × Y)。
  L：带基点集 → 交换群，L(X) := ℤ[X]/ℤ·#（约化自由交换群）；L(1₊) = ℤ。
  环 R 上：E(R) := {u ∈ R : 0 → R →u R → 0 正合}（直接查 ker ＝ 0 与 im ＝ R）· U(R) 单位群 · I(R) 幂等元。

预注册（写在运行之前）
  P1 Set：|End(n)| = nⁿ，n = 0..4 → [1, 1, 4, 27, 256]（|End(∅)| = 1 即 0⁰ = 1，那一个元素是 id_∅）；
          幂等数 → [1, 1, 3, 10, 41]；幂等 ∩ 双射 = {id}，各 n 恰 1 个；
          Set 无零对象：|Hom(1, ∅)| = 0 而 |Hom(∅, 1)| = 1。
  P2 Set_*：|End_*(n₊)| = (n+1)ⁿ → [1, 2, 9, 64, 625]；零映射 z 与 id 相等 ⟺ n = 0
          （End_*(0_*) 只有一个元素，id = z）；End_*(1₊) = {z, id}，复合表 ≅ ({0,1}, ×)；
          幂等 ∩ 双射 = {id}；∅₊ 是零对象：对 |Y| ≤ 3 的带基点 Y，|Hom_*(0_*, Y)| = |Hom_*(Y, 0_*)| = 1。
  P3 (−)₊：对 |X|, |Y| ≤ 3，显式构造并核双射 (X ⊔ Y)₊ ≅ X₊ ∨ Y₊ · (X × Y)₊ ≅ X₊ ∧ Y₊；
          1₊ ∧ Z ≅ Z（1₊ 是 ∧ 的单位）对 |Z| ≤ 4 的带基点 Z；|Hom_*(X₊, Y)| = |Hom(X, U Y)|。
  P4 线性化（判决格，两竞争模型在此分叉）：
          模型 A「1# ＝ 幂等自检 I」与模型 B「1# ＝ 正合自检 ∪ {0} ＝ 𝔽_{1²}」在 ℤ 上预测不同（{0,1} 对 {0,±1}）。
          P4a End_*(1₊) 经 L 的像 ⊂ End(ℤ) = ℤ：预注册 {0, 1}（＝ I(ℤ)，模型 A）。
          P4b 无基点 S⁰ = {a, b} 的 End(S⁰) 作用在 ker ε = ℤ(b − a) 上：预注册 {−1, 0, 1}（＝ U(ℤ) ∪ {0}，模型 B）。
          ⟹ 两模型各对应一张脸：带基点的 1# 给 {0,1}，对称的 S⁰（∂D¹ 的两端）给 {0, ±1}。
  P5 环：R ∈ {ℤ（|u| ≤ 30）, 𝔽₂, 𝔽₃, 𝔽₅, ℤ/4, ℤ/8, ℤ/9, ℤ/6, ℤ/10, ℤ/12, 𝔽₂×𝔽₂, 零环}：
          E(R) = U(R) 全部 R · E ∩ I = {1} 全部 R · 0 ∈ I ∖ E 对全部非零环 ·
          零环：0 = 1，E = I = {0}（1# 塌成一点）·
          I(R) = {0, 1}：在 ℤ, 𝔽_p, ℤ/pᵏ 上 HIT；在 ℤ/6, ℤ/10, ℤ/12, 𝔽₂×𝔽₂ 上预期 FAIL（证伪臂：
          「1# ＝ 幂等自检」只在无非平凡幂等元〔连通〕的环上成立；E ∩ I = {1} 不受此影响）。
辖域：有限集到 4 元（P1 P2）、3 元（P3）；ℤ 只取 |u| ≤ 30（E(ℤ) 的满射性按 ∃x ∈ [−30, 30], ux = 1 判，u = ±1 时 x = ±1 落在范围内）。
"""
import itertools
from fractions import Fraction


def maps(dom, cod):
    for vals in itertools.product(cod, repeat=len(dom)):
        yield dict(zip(dom, vals))


def compose(f, g):  # f ∘ g
    return {x: f[g[x]] for x in g}


def is_bij(f, cod):
    return sorted(map(str, f.values())) == sorted(map(str, cod)) and len(set(f.values())) == len(f)


out = []
p = out.append
verdicts = []


def check(name, ok):
    verdicts.append((name, ok))
    p(f"   {name}: {'HIT' if ok else 'MISS'}")


# ---------- P1 Set ----------
endo, idem, both = [], [], []
for n in range(5):
    X = list(range(1, n + 1))
    E = list(maps(X, X))
    endo.append(len(E))
    I = [f for f in E if compose(f, f) == f]
    idem.append(len(I))
    both.append(sum(1 for f in I if is_bij(f, X)))
hom_1_empty = len(list(maps([1], [])))
hom_empty_1 = len(list(maps([], [1])))
p(f"P1 |End(n)| n=0..4 = {endo} · 幂等数 = {idem} · 幂等∩双射 = {both} · |Hom(1,∅)| = {hom_1_empty} · |Hom(∅,1)| = {hom_empty_1}")
check("P1", endo == [1, 1, 4, 27, 256] and idem == [1, 1, 3, 10, 41] and both == [1] * 5
      and hom_1_empty == 0 and hom_empty_1 == 1)

# ---------- P2 Set_* ----------
H = "#"


def plus(X):
    return [H] + list(X)


def pmaps(dom, cod):
    rest = [x for x in dom if x != H]
    for vals in itertools.product(cod, repeat=len(rest)):
        f = dict(zip(rest, vals))
        f[H] = H
        yield f


sizes, z_eq_id, both2 = [], [], []
for n in range(5):
    X = plus(range(1, n + 1))
    E = list(pmaps(X, X))
    sizes.append(len(E))
    z = {x: H for x in X}
    idf = {x: x for x in X}
    z_eq_id.append(z == idf)
    I = [f for f in E if compose(f, f) == f]
    both2.append(sum(1 for f in I if is_bij(f, X)))
S0p = plus([1])
E1 = list(pmaps(S0p, S0p))
z = {H: H, 1: H}
idf = {H: H, 1: 1}
key = lambda f: tuple(sorted((str(k), str(v)) for k, v in f.items()))
names = {key(z): 0, key(idf): 1}
table = {}
for f in E1:
    for g in E1:
        table[(names[key(f)], names[key(g)])] = names[key(compose(f, g))]
mult01 = {(a, b): a * b for a in (0, 1) for b in (0, 1)}
zero_obj_ok = True
for m in range(0, 4):
    Y = plus(range(1, m + 1))
    a = len(list(pmaps([H], Y)))
    b = len(list(pmaps(Y, [H])))
    zero_obj_ok &= (a == 1 and b == 1)
p(f"P2 |End_*(n₊)| = {sizes} · z=id? {z_eq_id} · 幂等∩双射 = {both2} · End_*(1₊) 复合表 {table} · ∅₊ 零对象 {zero_obj_ok}")
check("P2", sizes == [1, 2, 9, 64, 625] and z_eq_id == [True] + [False] * 4 and both2 == [1] * 5
      and len(E1) == 2 and table == mult01 and zero_obj_ok)

# ---------- P3 (−)₊ ----------
ok3 = True
for a in range(4):
    for b in range(4):
        X = [("x", i) for i in range(a)]
        Y = [("y", j) for j in range(b)]
        # (X ⊔ Y)₊ vs X₊ ∨ Y₊ : wedge = X ⊔ Y ⊔ {#}
        lhs = plus(X + Y)
        wedge = [H] + [x for x in plus(X) if x != H] + [y for y in plus(Y) if y != H]
        ok3 &= sorted(map(str, lhs)) == sorted(map(str, wedge))
        # (X × Y)₊ vs X₊ ∧ Y₊ : smash = pairs with no # coordinate, plus #
        prod_plus = plus([(x, y) for x in X for y in Y])
        smash = [H] + [(x, y) for x in plus(X) for y in plus(Y) if x != H and y != H]
        ok3 &= sorted(map(str, prod_plus)) == sorted(map(str, smash))
        # adjunction size: |Hom_*(X₊, Y₊)| = |Hom(X, Y₊)|
        ok3 &= len(list(pmaps(plus(X), plus(Y)))) == len(list(maps(X, plus(Y))))
unit_ok = True
for m in range(5):
    Z = plus([("z", k) for k in range(m)])
    smash = [H] + [(u, w) for u in S0p for w in Z if u != H and w != H]
    unit_ok &= len(smash) == len(Z)  # (1, z) ↦ z 为双射，# ↦ #
p(f"P3 ⊔/∨ · ×/∧ · 伴随 皆对：{ok3} · 1₊ ∧ Z ≅ Z：{unit_ok}")
check("P3", ok3 and unit_ok)

# ---------- P4 线性化 ----------
# P4a：End_*(1₊) 经 L：L(1₊) = ℤ·[1]；f ↦ 系数（f(1) = 1 ↦ 1，f(1) = # ↦ 0）
img_a = sorted({(1 if f[1] == 1 else 0) for f in E1})
# P4b：End(S⁰) 作用在 Δ = b − a 上：f(Δ) = [f(b)] − [f(a)] ∈ ℤ⟨a,b⟩，落在 ℤΔ 上，读系数
S0 = ["a", "b"]
img_b = set()
for f in maps(S0, S0):
    vec = {"a": 0, "b": 0}
    vec[f["b"]] += 1
    vec[f["a"]] -= 1
    # vec = c·(b − a) ⟹ c = vec["b"]，且 vec["a"] = −c
    assert vec["a"] == -vec["b"]
    img_b.add(vec["b"])
img_b = sorted(img_b)
p(f"P4a End_*(1₊) 经 L 的像 = {img_a} · P4b End(S⁰) 在 ker ε 上的像 = {img_b}")
check("P4a（模型 A：1# ↦ {0,1}）", img_a == [0, 1])
check("P4b（模型 B：S⁰ ↦ {0,±1}）", img_b == [-1, 0, 1])


# ---------- P5 环 ----------
def zmod(n):
    els = list(range(n))
    return els, (lambda a, b: (a + b) % n), (lambda a, b: (a * b) % n), 0, 1 % n


def f2xf2():
    els = [(a, b) for a in (0, 1) for b in (0, 1)]
    return els, (lambda x, y: ((x[0] + y[0]) % 2, (x[1] + y[1]) % 2)), \
        (lambda x, y: (x[0] * y[0], x[1] * y[1])), (0, 0), (1, 1)


def ring_readings(els, add, mul, zero, one):
    E, I, U = [], [], []
    for u in els:
        img = {mul(u, x) for x in els}
        ker = [x for x in els if mul(u, x) == zero]
        if len(ker) == 1 and img == set(els):
            E.append(u)
        if mul(u, u) == u:
            I.append(u)
        if any(mul(u, v) == one for v in els):
            U.append(u)
    return E, I, U


rings = {
    "𝔽₂": zmod(2), "𝔽₃": zmod(3), "𝔽₅": zmod(5), "ℤ/4": zmod(4), "ℤ/8": zmod(8), "ℤ/9": zmod(9),
    "ℤ/6": zmod(6), "ℤ/10": zmod(10), "ℤ/12": zmod(12), "𝔽₂×𝔽₂": f2xf2(), "零环": zmod(1),
}
connected = {"𝔽₂", "𝔽₃", "𝔽₅", "ℤ/4", "ℤ/8", "ℤ/9"}
ok_EU, ok_EI, ok_0, I01 = True, True, True, {}
for name, (els, add, mul, zero, one) in rings.items():
    E, I, U = ring_readings(els, add, mul, zero, one)
    EI = [u for u in E if u in I]
    p(f"P5 {name}: E = {E} · I = {I} · U = {U} · E∩I = {EI}")
    ok_EU &= sorted(map(str, E)) == sorted(map(str, U))
    ok_EI &= EI == [one]
    if name != "零环":
        ok_0 &= (zero in I and zero not in E)
    I01[name] = sorted(map(str, I)) == sorted(map(str, {zero, one}))
# ℤ
B = 30
EZ = [u for u in range(-B, B + 1) if u != 0 and any(u * x == 1 for x in range(-B, B + 1))]
IZ = [u for u in range(-B, B + 1) if u * u == u]
p(f"P5 ℤ（|u| ≤ {B}）: E = {EZ} · I = {IZ} · E∩I = {[u for u in EZ if u in IZ]}")
ok_EU &= EZ == [-1, 1]
ok_EI &= [u for u in EZ if u in IZ] == [1]
ok_0 &= (0 in IZ and 0 not in EZ)
I01["ℤ"] = IZ == [0, 1]
check("P5 E = U（正合原子 ⟺ 可逆）全部环", ok_EU)
check("P5 E ∩ I = {1} 全部环（零环里 1 = 0）", ok_EI)
check("P5 0 ∈ I∖E 全部非零环", ok_0)
check("P5 I = {0,1} 在连通环（ℤ, 𝔽_p, ℤ/pᵏ）", all(I01[k] for k in list(connected) + ["ℤ"]))
for k in ["ℤ/6", "ℤ/10", "ℤ/12", "𝔽₂×𝔽₂"]:
    check(f"P5 证伪臂 I = {{0,1}} 在 {k}（预期 MISS）", I01[k])
check("P5 零环 0 = 1（1# 塌成一点）", zmod(1)[3] == zmod(1)[4])

p("—— 汇总：" + " · ".join(f"{n} {'HIT' if v else 'MISS'}" for n, v in verdicts))
text = "\n".join(out)
print(text)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write(text + "\n")
