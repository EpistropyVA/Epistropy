"""四条 Frobenius 转轴 t1..t4（W³ §1.6 ⑧，Σtᵢ=0）逐项求和时，中间每一步读到什么。

算什么：对 4! 个加入次序，列部分和 s1,s2,s3,s4 在 ℤ³ 与 𝔽₂³ 上的读数。
辖域：W³ 刚性摆法、观察原点 = (0,0,0) 的坐标约定；精确整数算术。
读数：
  R1 每个 tᵢ mod 2 是否都等于 (1,1,1)=e₇
  R2 两两之和 tᵢ+tⱼ 的全体（期望：恰 ±2e_k，三条坐标轴）
  R3 𝔽₂ 部分和序列在 24 个次序上有几种（预注册：1 种，0,e₇,0,e₇,0）
  R4 ℤ 部分和序列在 24 个次序上有几种（预注册：24 种，次序可由序列唯一复原）
  R5 第一对（s2）落在哪条轴，与次序的对应（预注册：由「前两项是哪一对」决定，3 种配对 ↔ 3 条轴）
     ⚠ R5 为恒真闸：Σtᵢ=0 下 t_k+t_l = −(tᵢ+tⱼ)，取绝对值必同，证伪臂亦 PASS；有内容的是 R2。
证伪臂：把 t 换成 4 个和为 0 但 mod 2 不全等的整向量，R1/R3 应 FAIL（R3 出现多于 1 种）。
"""
from itertools import permutations

T = {1: (1, 1, 1), 2: (1, -1, -1), 3: (-1, 1, -1), 4: (-1, -1, 1)}


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def mod2(v):
    return tuple(x % 2 for x in v)


def partial_sums(vecs, order):
    s, out = (0, 0, 0), []
    for i in order:
        s = add(s, vecs[i])
        out.append(s)
    return out


def run(vecs, label):
    print(f"== {label}")
    assert sum(sum(v[k] for v in vecs.values()) != 0 for k in range(3)) == 0, "Σ≠0"
    r1 = {mod2(v) for v in vecs.values()}
    print(f"R1 tᵢ mod 2 的取值集: {sorted(r1)}  {'PASS' if r1 == {(1, 1, 1)} else 'FAIL'}")
    pairs = {(i, j): add(vecs[i], vecs[j]) for i in vecs for j in vecs if i < j}
    print("R2 两两之和: " + " · ".join(f"t{i}+t{j}={v}" for (i, j), v in pairs.items()))
    orders = list(permutations(vecs))
    f2 = {tuple(mod2(s) for s in partial_sums(vecs, o)) for o in orders}
    z = {tuple(partial_sums(vecs, o)) for o in orders}
    print(f"R3 𝔽₂ 部分和序列种数: {len(f2)}  {'PASS' if len(f2) == 1 else 'FAIL'}  例 {sorted(f2)[0]}")
    print(f"R4 ℤ 部分和序列种数: {len(z)}  {'PASS' if len(z) == len(orders) else 'FAIL'}")
    axis_of = {}
    for o in orders:
        s2 = partial_sums(vecs, o)[1]
        key = frozenset({frozenset(o[:2]), frozenset(o[2:])})
        axis_of.setdefault(key, set()).add(tuple(abs(x) for x in s2))
    ok = len(axis_of) == 3 and all(len(v) == 1 for v in axis_of.values())
    print(f"R5 配对 → s2 所在轴（取绝对值）: " +
          " · ".join(f"{sorted(sorted(p) for p in k)}→{sorted(v)}" for k, v in axis_of.items()) +
          f"  {'PASS' if ok else 'FAIL'}")


run(T, "W³ 四条转轴")
run({1: (1, 1, 1), 2: (1, -1, 0), 3: (-1, 0, -1), 4: (-1, 0, 0)}, "证伪臂：和为 0 但 mod 2 不全等")
