"""
does_the_twin_carry_independent_bits.py

算什么：「乘法孪生线是否是虚关系」缺的「可数形式」。`W² ⟦锚:体对角虚关系⟧`：虚关系 ＝ 读一次征用一位 S⁰、
        读完归还（不常驻）。译为闭链空间上的两个数：
          必要性 ：去掉孪生面后 Z₂ 的维数降多少；
          独立位 ：Z₂(K) → 𝔽₂^{FANO 面} 的核维数（＝ 只由孪生面支撑的闭链）；对称地，FANO 的独立位 ＝ Z₂ → 𝔽₂^{孪生面}
                   的核维数（＝ 只由 FANO 面支撑的闭链）。
        虚关系的可数形式 :＝ 必要性 ＞ 0 且 独立位 ＝ 0（闭合离不开它，但它的坐标完全由另一类面决定）。

辖域：K ＝ W³ 8 份拷贝之并，面集与组合边界同 `does_the_handshake_live_in_no_single_copy.py`（复现闸 dim Z₂ ＝ 29）；
      面的颜色按其所在拷贝的标号线属 FANO 或乘法孪生；𝔽₂ 与 ℚ 两读（ℚ：面按顶点字典序定向）。

预注册（运行前写）：
  R  复现闸：dim Z₂(K; 𝔽₂) ＝ 29；每张面在全部拷贝中颜色唯一（无一面兼属两色）——否则颜色不是面的函数，下列不可读。
  V1 孪生独立位 ＝ 0（𝔽₂ 与 ℚ）。FAIL 格：≥ 1 ⟹ 孪生自存位，不是虚关系。
  V2 FANO 独立位 ＝ 1（只 FANO 的闭曲面唯缺陷八面体，已载读数之复现）。FAIL 格：≠ 1。
  V3 孪生必要性 ＝ 28（29 → 1）。FAIL 格：≠ 28。
对照臂（同一定义施于单份拷贝 T，环面）：Z₂(T) ＝ 1 维（基本类，FANO 7 ＋ 孪生 7 全取）⟹ 两色独立位皆 0、必要性皆 1：
  单份上两色对称，「虚」只能在黏合后出现。若对照臂给出不对称，则 V1 的读数可能只是单份的性质，照报。
读数注：V1 FAIL（孪生独立位 3，𝔽₂ 与 ℚ 同读），V2／V3 PASS，对照臂对称。孪生独立的 3 维（scratch 探索臂逐一列支撑）：
  S₊、S₋ 两个四面体（各 4 面，只用 8 个角点 r² ＝ 3，每个四面体在四条体对角上各取一端）· 全 56 孪生面之和
  （＝ 8 环面之和 ＋ O）。FANO 独立的 1 维 ＝ 缺陷八面体 O，只用 6 个轴点 r² ＝ 1。FANO 面 32 张（共享，56 次出现），
  孪生面 56 张（重数 1，不共享）。
"""
import io
import itertools
from collections import Counter, defaultdict

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
SRC = BASE + "why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT = BASE + "does_the_twin_carry_independent_bits_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def rank2(vs):
    piv = {}
    for v in vs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    return len(piv)


def null_basis2(cols, nrows):
    """𝔽₂：列向量组（位掩码，nrows 位）的线性关系空间基，返回关系的位掩码（按列下标）。"""
    piv = {}
    rel = []
    for j, v0 in enumerate(cols):
        v, tag = v0, 1 << j
        while v:
            h = v.bit_length() - 1
            if h in piv:
                pv, pt = piv[h]
                v ^= pv
                tag ^= pt
            else:
                piv[h] = (v, tag)
                break
        if not v:
            rel.append(tag)
    return rel


def analyse(faces, color, tag):
    F = sorted(faces, key=lambda f: sorted(f))
    E = sorted({frozenset(e) for f in F for e in itertools.combinations(sorted(f), 2)}, key=sorted)
    ei = {e: i for i, e in enumerate(E)}
    cols = [sum(1 << ei[frozenset(e)] for e in itertools.combinations(sorted(f), 2)) for f in F]
    Z = null_basis2(cols, len(E))
    fano_mask = sum(1 << j for j, f in enumerate(F) if color[f] == "F")
    twin_mask = sum(1 << j for j, f in enumerate(F) if color[f] == "T")
    dimZ = len(Z)
    rF = rank2([z & fano_mask for z in Z])
    rT = rank2([z & twin_mask for z in Z])
    indep_twin = dimZ - rF
    indep_fano = dimZ - rT
    # 必要性：去掉某色后 Z₂ 维数
    ZnoT = len(null_basis2([c for j, c in enumerate(cols) if color[F[j]] == "F"], len(E)))
    ZnoF = len(null_basis2([c for j, c in enumerate(cols) if color[F[j]] == "T"], len(E)))
    log(f"[{tag}] 面 {len(F)}（FANO {bin(fano_mask).count('1')} · 孪生 {bin(twin_mask).count('1')}）· dim Z₂ {dimZ}")
    log(f"  独立位：孪生 {indep_twin} · FANO {indep_fano}")
    log(f"  必要性：去孪生 {dimZ}→{ZnoF if False else ZnoT}（降 {dimZ - ZnoT}）· 去 FANO {dimZ}→{ZnoF}（降 {dimZ - ZnoF}）")
    return dimZ, indep_twin, indep_fano, dimZ - ZnoT, dimZ - ZnoF, F, color


def analyse_Q(F, color):
    from sympy import zeros, Matrix
    E = sorted({tuple(sorted(e)) for f in F for e in itertools.combinations(sorted(f), 2)})
    ei = {e: i for i, e in enumerate(E)}
    D2 = zeros(len(E), len(F))
    for j, f in enumerate(F):
        a, b, c = sorted(f)
        D2[ei[(b, c)], j] += 1
        D2[ei[(a, c)], j] -= 1
        D2[ei[(a, b)], j] += 1
    Z = D2.nullspace()
    if not Z:
        return 0, 0, 0
    Zm = Matrix.hstack(*Z)
    rowsF = [j for j, f in enumerate(F) if color[f] == "F"]
    rowsT = [j for j, f in enumerate(F) if color[f] == "T"]
    rF = Zm.extract(rowsF, list(range(Zm.shape[1]))).rank()
    rT = Zm.extract(rowsT, list(range(Zm.shape[1]))).rank()
    return len(Z), len(Z) - rF, len(Z) - rT


def main():
    src = io.open(SRC, encoding="utf-8").read()
    MARK = "print(" + chr(34) + chr(92) + "n[G1]"
    ns = {"itertools": itertools, "Counter": Counter}
    exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
    loc_B, f8inv = ns["loc_B"], ns["f8inv"]
    FANO = ns["FANO"]
    TWIN = {frozenset(f8inv(x) for x in L) for L in FANO}
    LOC = [[loc_B(b, x)[1:] for x in range(8)] for b in range(8)]
    colors = defaultdict(set)
    for b in range(8):
        for L in FANO:
            colors[frozenset(LOC[b][x] for x in L)].add("F")
        for L in TWIN:
            colors[frozenset(LOC[b][x] for x in L)].add("T")
    faces = [f for f in colors if len(f) == 3]
    degenerate = [f for f in colors if len(f) < 3]
    mixed = [f for f in faces if len(colors[f]) > 1]
    color = {f: next(iter(colors[f])) for f in faces}
    dimZ, it, iF, nT, nF, F, _ = analyse(faces, color, "K（8 份之并）")
    R = dimZ == 29 and not mixed
    log(f"R 复现闸（dim Z₂ ＝ 29 · 兼属两色的面 {len(mixed)} · 位置重合面（不足 3 个不同位置；非 W³「共线退化面」）{len(degenerate)}）—— {'PASS' if R else 'FAIL'}")
    zq, itq, iFq = analyse_Q(F, color)
    log(f"  ℚ：dim Z₂ {zq} · 孪生独立位 {itq} · FANO 独立位 {iFq}")
    V1 = it == 0 and itq == 0
    V2 = iF == 1 and iFq == 1
    V3 = nT == 28
    log(f"V1 孪生独立位 ＝ 0 —— {'PASS' if V1 else 'FAIL'}")
    log(f"V2 FANO 独立位 ＝ 1 —— {'PASS' if V2 else 'FAIL'}")
    log(f"V3 孪生必要性 ＝ 28 —— {'PASS' if V3 else 'FAIL'}")
    # 对照臂：单份拷贝
    c0 = {}
    for L in FANO:
        c0[frozenset(LOC[0][x] for x in L)] = "F"
    for L in TWIN:
        c0[frozenset(LOC[0][x] for x in L)] = "T"
    analyse(list(c0), c0, "对照：单份拷贝 T")
    log(f"总判 : {'PASS' if (R and V1 and V2 and V3) else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
