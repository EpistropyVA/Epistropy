# -*- coding: utf-8 -*-
"""（终）#18 · ℤ/16 的 sep 71 大于 ℤ/8 的 70，而对象集 2-深度 ≤ 3：多分开的那一对是谁？

辖域：is_probe_depth_the_number_of_S0_or_the_gluing.py 的同一 13 个对象、同一 sep 判据（AST 抽取其 ALL / sep_of，不执行模块）。
问：ℤ/16 分开而 ℤ/8 不分开的对；ℤ/32 相对 ℤ/16 多出的对（预期 0）；奇素数对照 ℤ/27 相对 ℤ/9（对象 3-深度 2）。
被测读法：挠 ℤ/p^d 与自由 ℤ 在 ℤ/p^d 系数下读成同一群（ℤ⊗ℤ/p^d ≅ ℤ/p^d ≅ Tor 项），要 ℤ/p^{d+1} 才分开
 ⟹ 2-进饱和于 ℤ/16 而非 ℤ/8，3-进饱和于 ℤ/27 而非 ℤ/9。
证伪臂：若多出的对不是「挠 ℤ/2^3（或 ℤ/3^2）对一个同位置自由」的形状，被测读法死，照报；若 ℤ/32 相对 ℤ/16 仍有新对，饱和点读法死。
一次性测量件，读数进（终）#18 的正文写法。
"""
import ast
import os
import sys
import types
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from f2_versus_z4_what_the_four_segments_carry import zero  # noqa: E402  （有 __main__ 守卫）


def _load():
    """两份上游无 __main__ 守卫、import 即重跑并覆写 _results.txt ⟹ 只抽函数源码执行，不执行模块。"""
    ns = {"combinations": combinations, "zero": zero}
    src = open(os.path.join(HERE, "redo_the_hollow_gates_with_search.py"), encoding="utf-8").read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in ("klein_complex", "from_faces"):
            exec(compile(ast.Module([node], []), "redo", "exec"), ns)
    src = open(os.path.join(HERE, "is_probe_depth_the_number_of_S0_or_the_gluing.py"), encoding="utf-8").read()
    src = src.replace("from redo_the_hollow_gates_with_search import klein_complex", "klein_complex = _KC")
    body = [n for n in ast.parse(src).body
            if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "main")]
    pns = {"_KC": ns["klein_complex"], "__name__": "probe_depth_lib", "__file__": os.path.join(HERE, "x.py")}
    exec(compile(ast.Module(body, []), "probe", "exec"), pns)
    return types.SimpleNamespace(**pns)


P = _load()

out = []


def say(s=""):
    print(s)
    out.append(s)


def split_pairs(factors):
    return P.sep_of(factors)


def show(obj, factors):
    return P.read_group(obj, factors)


def main():
    say(f"对象 {len(P.ALL)} 个，对 {len(P.ALL) * (len(P.ALL) - 1) // 2} 对")
    S = {m: split_pairs([m]) for m in (8, 16, 32, 9, 27, 81)}
    for m in S:
        say(f"sep(ℤ/{m}) = {len(S[m])}")
    for lo, hi in ((8, 16), (16, 32), (9, 27), (27, 81)):
        extra = sorted(S[hi] - S[lo])
        lost = sorted(S[lo] - S[hi])
        say(f"\nℤ/{hi} 分开而 ℤ/{lo} 不分开: {len(extra)} 对 · 反向 {len(lost)} 对")
        objs = dict(P.ALL)
        for a, b in extra:
            say(f"  {a} ／ {b}")
            for m in (lo, hi):
                say(f"     ℤ/{m}: {a} → {show(objs[a], [m])} · {b} → {show(objs[b], [m])}")
    with open(os.path.join(HERE, "which_pair_does_the_extra_probe_power_split_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
