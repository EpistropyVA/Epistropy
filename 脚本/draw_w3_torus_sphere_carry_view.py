"""
draw_w3_torus_sphere_carry_view.py

视图工具（不产读数）：W³ 刚性摆法 14 个位置（8 个立方体角点 ＋ 6 个轴点）上，画四张图：
  ① 一份拷贝的环面（14 张面：7 FANO ＋ 7 孪生）
  ② 两个四面体球面（各 4 张大面）与缺陷八面体（8 张面）
  ③ 8 个环面的全和（＝ 恰属一份拷贝的面，64 张）
  ④ 进位（＝ ③ 去掉 8 张四面体大面，56 张；即 8 条胞闭链的全和，
     读数见 `does_the_carry_refuse_a_symmetric_complement_results.txt`）
面集取自 `does_the_handshake_live_in_no_single_copy.py`。输出 `w3_torus_sphere_carry_view.png`。
"""
import io
import contextlib
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/does_the_handshake_live_in_no_single_copy.py"
src = io.open(SRC, encoding="utf-8").read()
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:src.index("for k in range(2, 9):")], SRC, "exec"), g)
FACES_OF, LOC, HS = g["FACES_OF"], g["LOC"], set(g["HS"])
FANO = g["ns"]["FANO"]
fano_faces = {frozenset(LOC[b][x] for x in L) for b in range(8) for L in FANO}
mult = Counter(f for b in range(8) for f in FACES_OF[b])

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def kind(f):
    pts = sorted(f)
    nd = sum(1 for p in pts if all(p))
    u = [pts[1][i] - pts[0][i] for i in range(3)]
    v = [pts[2][i] - pts[0][i] for i in range(3)]
    cr = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    if cr == (0, 0, 0):
        return "退化（三点共线）"
    if f in HS:
        return "穿原点面"
    if nd == 3:
        return "四面体大面"
    if nd == 0:
        return "八面体面"
    return "1 角 2 轴" if nd == 1 else "2 角 1 轴"


COL = {"四面体大面": "#d62728", "八面体面": "#f2c300", "1 角 2 轴": "#2ca02c", "2 角 1 轴": "#1f77b4",
       "穿原点面": "#9467bd", "退化（三点共线）": "#000000"}


def draw(ax, faces, title, alpha=0.35):
    used = Counter()
    for f in faces:
        k = kind(f)
        used[k] += 1
        pts = [list(p) for p in sorted(f)]
        if k.startswith("退化"):
            ax.add_collection3d(Line3DCollection([pts], colors=COL[k], linewidths=2.2))
        else:
            ax.add_collection3d(Poly3DCollection([pts], facecolors=COL[k], edgecolors="k", linewidths=0.4, alpha=alpha))
    for s in (-1, 1):                     # 立方体骨架，作参照
        for t in (-1, 1):
            ax.plot([-1, 1], [s, s], [t, t], color="0.75", lw=0.5)
            ax.plot([s, s], [-1, 1], [t, t], color="0.75", lw=0.5)
            ax.plot([s, s], [t, t], [-1, 1], color="0.75", lw=0.5)
    ax.scatter([0], [0], [0], color="k", s=14)
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_zlim(-1.1, 1.1)
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off(); ax.view_init(elev=18, azim=32)
    ax.set_title(title + "\n" + " · ".join(f"{k} {n}" for k, n in used.items()), fontsize=9)
    return used


big = {f for f in mult if kind(f) == "四面体大面"}
octa = {f for f in mult if kind(f) == "八面体面"}
odd = {f for f, m in mult.items() if m % 2}
carry = odd - big

fig = plt.figure(figsize=(13, 12))
u1 = draw(fig.add_subplot(221, projection="3d"), FACES_OF[0], "① 一份拷贝的环面（拷贝 000，14 张面）", 0.45)
u2 = draw(fig.add_subplot(222, projection="3d"), big | octa, "② 两个四面体球面 ＋ 缺陷八面体", 0.30)
u3 = draw(fig.add_subplot(223, projection="3d"), odd, f"③ 8 个环面的全和（恰属一份拷贝的面，{len(odd)} 张）", 0.22)
u4 = draw(fig.add_subplot(224, projection="3d"), carry, f"④ 进位 ＝ ③ 去掉四面体大面（{len(carry)} 张）", 0.25)
handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in COL.values()]
fig.legend(handles, list(COL.keys()), loc="lower center", ncol=6, fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(BASE + "/w3_torus_sphere_carry_view.png", dpi=110)
print("面型计数：", dict(u1), "|", dict(u2), "|", dict(u3), "|", dict(u4))
print("重数分布：", dict(Counter(mult.values())))
