# -*- coding: utf-8 -*-
"""
sc_closed_neighbourhood_v0_exhaustion.py

算什么：Fano机制 §9 / 附录A —— SC 闭邻域 7 点贴 F2^3 非零标签。
  锚定 x+ = 100, y+ = 010, z+ = 001（标架选择）；轴共线约束 a xor b xor c = 0 对三条轴
  {x+, x-, v0} {y+, y-, v0} {z+, z-, v0} ⟹ x- = x+ xor v0 等。
  穷举 v0 的全部 8 个值，判哪些给出 7 个互异非零标签；再验所得 7 点 7 线即 Fano 平面
  （7 条三元组 xor 闭合 · 每对点恰在一条线上）。
辖域：标签空间 F2^3，锚定之后的步骤。锚定那一步本身在 O_h 与 GL(3,2) 下不唯一，不归本脚本。
预注册：
  P1 v0 ∈ F2^3 的 8 个值中恰 1 个无冲突：v0 = 111
  P2 v0 = 111 时 x- = 011, y- = 101, z- = 110
  P3 所得 7 点上的 7 条线（3 轴线 + 4 仿射线）xor 闭合，且 21 个点对各恰被一条线覆盖
证伪臂：取消「v0 ∉ {x+,y+,z+}」与「标签互异」两条约束中的互异 ⟹ 无冲突者不再唯一（预期 8 个全过）。
调用方：一次性，产出已被 Fano机制 §9 与 附录A 的「据：」消费。
"""
import sys
from itertools import combinations, product

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def s(v):
    return "".join(map(str, v))

def xor(a, b):
    return tuple(x ^ y for x, y in zip(a, b))

ZERO = (0, 0, 0)
xp, yp, zp = (1, 0, 0), (0, 1, 0), (0, 0, 1)
fails = 0
def check(name, ok):
    global fails
    print(f"  {name:<52}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        fails += 1

def labels(v0):
    return {"x+": xp, "y+": yp, "z+": zp, "x-": xor(xp, v0), "y-": xor(yp, v0), "z-": xor(zp, v0), "v0": v0}

print("[1] v0 穷举")
ok_list = []
for v0 in product([0, 1], repeat=3):
    L = labels(v0)
    vals = list(L.values())
    distinct = len(set(vals)) == 7
    nonzero = ZERO not in vals
    good = distinct and nonzero
    clash = [k for k, v in L.items() if list(L.values()).count(v) > 1 or v == ZERO]
    print(f"  v0={s(v0)}  x-={s(L['x-'])} y-={s(L['y-'])} z-={s(L['z-'])}  {'✓' if good else '✗ 冲突/零: ' + ','.join(sorted(set(clash)))}")
    if good:
        ok_list.append(v0)
check("P1 恰 1 个 v0 无冲突，且为 111", ok_list == [(1, 1, 1)])

L = labels((1, 1, 1))
check("P2 x-=011 y-=101 z-=110", (s(L["x-"]), s(L["y-"]), s(L["z-"])) == ("011", "101", "110"))

print("\n[2] 7 线（v0 = 111）")
pts = list(L.values())
lines = [t for t in combinations(pts, 3) if xor(xor(t[0], t[1]), t[2]) == ZERO]
for t in lines:
    print("  " + " ⊕ ".join(s(p) for p in t) + " = 000")
cover = {frozenset(p) for t in lines for p in combinations(t, 2)}
check("P3 xor 闭合三元组恰 7 条", len(lines) == 7)
check("P3 21 个点对各恰被覆盖一次", len(cover) == 21 and len(lines) * 3 == 21)
axis = [t for t in lines if (1, 1, 1) in t]
check("P3 过 v0 的 3 条即三条轴线", len(axis) == 3)

print("\n[3] 证伪臂：只要求非零、不要求互异（预期唯一性失效）")
loose = [v0 for v0 in product([0, 1], repeat=3) if ZERO not in labels(v0).values()]
print(f"  无零标签的 v0：{[s(v) for v in loose]}")
check("去掉互异后不再唯一（>1 个）", len(loose) > 1)

print(f"\nFAIL = {fails}")
sys.exit(1 if fails else 0)
