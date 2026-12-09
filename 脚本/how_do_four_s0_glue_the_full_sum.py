"""
how_do_four_s0_glue_the_full_sum.py

算什么：`how_do_the_two_splittings_of_29_cross.py` 中两处「N 个同权者的全和被商掉」按 S⁰ 四联的四条轴（4 个 S⁰，
        每个 S⁰ ＝ 一对对径拷贝）拆开后的粘合条件。
        跨类：8 条胞平面闭链 ＝ 4 个 S⁰ × 2 端（对径的两个 3＋1 号胞）。模 B ＝ Z₂(C₊)＋Z₂(C₋) 读：
          G1 各 S⁰ 的两端之和 p_i 的秩与关系；G2 取 4 个 S⁰ 的任一非空真子集（两端都取）之和是否落在 B 内；
          G3 每个 S⁰ 取一端的 16 种取法，其和模 B 等于八面体 O 的有几种。
        同号类：4 个环面 ＝ 4 个 S⁰ 各取同侧一端。G4 环面的非空子集之和不经原点（穿原点限制为零）的有哪些。
辖域：同源脚本（典范标号、正规基、𝔽₂、全量）。
预注册（运行前写）：
  G1 p_i 模 B 秩 3，唯一关系为四个全和。
  G2 14 个非空真子集全不落在 B 内（少一个 S⁰ 即不闭合）。FAIL 格：任一真子集落入。
  G3 16 种取法中恰 2 种给出 O（四个全取 ＋ 多数端 · 四个全取 − 多数端）。FAIL 格：个数 ≠ 2。
  G4 每类 15 个非空子集中恰 1 个（四个全取）不经原点。FAIL 格：个数 ≠ 1。
"""
import io
import itertools
import runpy
import contextlib

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/how_do_four_s0_glue_the_full_sum_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(BASE + "/how_do_the_two_splittings_of_29_cross.py")
cells31, cell_plane, AXES_OF = g["cells31"], g["cell_plane"], g["AXES_OF"]
base, O, in_span, rank_bitmask = g["zp"] + g["zm"], g["O"], g["in_span"], g["rank_bitmask"]
zvecs, HSMASK, plus, minus = g["zvecs"], g["HSMASK"], g["plus"], g["minus"]


def sig(S):
    s = [0, 0, 0, 0]
    for b in S:
        s[AXES_OF[b][0]] = AXES_OF[b][1]
    return tuple(s)


by_sig = {sig(S): v for S, v in zip(cells31, cell_plane)}
pairs = []
for i in range(4):
    s = tuple(-1 if j == i else 1 for j in range(4))       # 多数 ＋，第 i 轴取 −
    pairs.append((by_sig[s], by_sig[tuple(-x for x in s)]))
assert len(by_sig) == 8
p = [a ^ b for a, b in pairs]
nb = rank_bitmask(base)
rk = rank_bitmask(base + p) - nb
rel = [m for m in range(1, 16)
       if in_span(__import__("functools").reduce(lambda a, b: a ^ b, [p[i] for i in range(4) if (m >> i) & 1]), base)]
log(f"G1 四个 S⁰ 的两端之和 p_i 模 B：秩 {rk} · 关系 {[bin(m) for m in rel]} : {'PASS' if rk == 3 and rel == [15] else 'FAIL'}")
log(f"G2 非空真子集（两端都取）落在 B 内的个数 ＝ {len([m for m in rel if m != 15])} / 14 : {'PASS' if rel == [15] else 'FAIL'}")
hits = []
for choice in itertools.product((0, 1), repeat=4):
    v = 0
    for i, c in enumerate(choice):
        v ^= pairs[i][c]
    if in_span(v ^ O, base):
        hits.append(choice)
log(f"G3 每个 S⁰ 取一端、和 ≡ O (mod B) 的取法 {hits}（共 {len(hits)} / 16）: {'PASS' if sorted(hits) == [(0, 0, 0, 0), (1, 1, 1, 1)] else 'FAIL'}")
ok4 = True
for name, cls in (("C₊", plus), ("C₋", minus)):
    tori = [zvecs([b])[0] for b in cls]
    flat = []
    for m in range(1, 16):
        v = 0
        for i in range(4):
            if (m >> i) & 1:
                v ^= tori[i]
        if v & HSMASK == 0:
            flat.append(bin(m))
    ok4 &= flat == ["0b1111"]
    log(f"G4 {name}: 环面子集之和不经原点的 {flat}")
log(f"G4 每类恰四个全取 : {'PASS' if ok4 else 'FAIL'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
