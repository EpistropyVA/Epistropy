"""素因子箍（边界层析 §2.2.8）的迹表，能否只从正规形式脚本（§2.2.4）自己的 Ê 态读出 —— 给全 ℓ 陈述第二条来源。

背景：§2.2.8 的全 ℓ 陈述 tr Q_w ＝ 3^b·tr Ê^{ℓ mod 2}_{首,末} ∈ {0, 2·3^b, 2·3^{b+1}} 原只有一条来源
      （`does_the_word_trace_stay_two_three_smooth_for_all_lengths.py`：自建 Ê 72 格 ＋ 转移一致 432/432 归纳）。
      正规形式 Q_w ＝ 3^b·Ê^{ℓ mod 2}_{首,末}（全 ℓ）由 `bcc_full_alphabet_normal_form.py` 独立给出（M1 逐长 ℓ≤7 ·
      M2 周期 2 自 ℓ＝3 · M3 转移一致），早于箍这条论断；故箍的全 ℓ 陈述 ⟸ 正规形式（全 ℓ）＋ 有限迹表（72 格）。
算什么：在命名空间里执行正规形式脚本源码（其结果文件路径改指 scratch，存档不动），取它自己的 states[3]（Ê¹）、
      states[4]（Ê⁰），对 36 胞 (首 c, 末 d) 按 c＝d · c＝−d · 其余 分组求精确整数迹；ℓ＝1、2 的部分视图同法列出。
预注册（FAIL 格）：Ê⁰：c＝d 组迹全 0 · c＝−d 组全 6 · 其余全 2；Ê¹：36 胞全 0；且正规形式自身闸
      （M1 全 OK · 周期 2 自 ℓ＝3 · M3 全 OK）为真。任一组出现别的值或多个值 ⟹ 该行 FAIL。
辖域：六轴字母（不含 T₀）· 精确整数 · ℓ ≥ 3 经正规形式推到一切 ℓ。见过旧值（0/2/6 由前一来源给出）；
      实现不同（Ê 由正规形式脚本自己的逐长坍缩造出），精确整数运算无可调参数。T 矩阵两者同取自参考构造（对象定义共用）。
"""
import os, pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "bcc_full_alphabet_normal_form.py"
SCR = pathlib.Path(r"d:/AI thoery/.agent/data/scratch/2026-11-21/normal_form_exec_results.txt")
SCR.parent.mkdir(parents=True, exist_ok=True)
src = SRC.read_text(encoding="utf-8")
old = 'OUT = os.path.join(HERE, "bcc_full_alphabet_normal_form_results.txt")'
assert src.count(old) == 1
orig = (HERE / "bcc_full_alphabet_normal_form_results.txt").read_bytes()
ns = {"__file__": str(SRC), "__name__": "normal_form_exec"}
exec(compile(src.replace(old, f"OUT = r'{SCR}'"), str(SRC), "exec"), ns)
assert (HERE / "bcc_full_alphabet_normal_form_results.txt").read_bytes() == orig, "存档被改写"

states, OPP = ns["states"], ns["OPP"]
out = [f"正规形式自身闸: M1 {'OK' if ns['ok1'] else 'FAIL'} · 周期 {ns['period']} 自 ℓ＝{ns['L1s']} · M3 {'OK' if ns['ok3'] else 'FAIL'}"]
gate = [ns["ok1"], ns["period"] == 2 and ns["L1s"] == 3, ns["ok3"]]


def rel(c, d):
    return "c＝d" if c == d else ("c＝−d" if OPP[c] == d else "其余")


def table(L):
    g = {}
    for (c, d), (M, b0) in states[L].items():
        tr = sum(M[i, i] for i in range(M.shape[0]))
        assert tr % (3 ** b0) == 0
        g.setdefault(rel(c, d), []).append(tr // 3 ** b0)
    return {k: sorted(set(v)) for k, v in g.items()}, {k: len(v) for k, v in g.items()}


EXPECT = {4: {"c＝d": [0], "c＝−d": [6], "其余": [2]}, 3: {"c＝d": [0], "c＝−d": [0], "其余": [0]}}
for L in (1, 2, 3, 4):
    vals, cnt = table(L)
    tag = {1: "ℓ＝1 部分视图", 2: "ℓ＝2 部分视图", 3: "Ê¹（ℓ 奇，ℓ≥3）", 4: "Ê⁰（ℓ 偶，ℓ≥4）"}[L]
    line = f"{tag}: " + " · ".join(f"{k} {cnt[k]} 胞 tr/3^b0 ∈ {vals[k]}" for k in ("c＝d", "c＝−d", "其余") if k in vals)
    if L in EXPECT:
        ok = vals == EXPECT[L]
        gate.append(ok)
        line += f"   预注册 {'PASS' if ok else 'FAIL'}"
    out.append(line)
out.append("")
out.append("∴ 若全 PASS：tr Q_w ＝ 3^b·tr Ê^{ℓ mod 2}_{首,末}（正规形式，全 ℓ）∈ {0, 2·3^b, 2·3^{b+1}}：ℓ 奇恒 0 · ℓ 偶 首＝末 0 · 首＝−末 2·3^{b+1} · 余 2·3^b")
out.append(f"总判: {'PASS' if all(gate) else 'FAIL'}（{sum(gate)}/{len(gate)}）")
txt = "\n".join(out)
print("\n" + txt)
(HERE / (pathlib.Path(__file__).stem + "_results.txt")).write_text(txt + "\n", encoding="utf-8")
