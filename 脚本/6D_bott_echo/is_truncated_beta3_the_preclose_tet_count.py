# -*- coding: utf-8 -*-
"""
is_truncated_beta3_the_preclose_tet_count.py
============================================
算什么：栈模型 A/B/C（`stack_vs_accumulator.py`）的 K-close 是单锥（新顶点锥到全部顶点）。
推导：复形截到 3 维时，锥 cK 的 3-cycle 恰为 T + c*(-dT)，T 取闭合前复形 K 的任意 3-链
⟹ ker d3 ≅ C3(K)，无 d4 ⟹ β3(截断) ＝ 闭合前四面体数 Tet(K)。本脚本逐格核这条恒等式。

辖域：三个模型、各一条构建路径（源脚本的贪心选择），𝔽₃ 秩（源脚本 compute_betti）。
预注册：三格 β3(close) == Tet(pre-close) 全等 ⟹ PASS；任一格不等 ⟹ FAIL 照报。
证伪臂：把比较对象换成闭合前 β2（同一列表的相邻量）——预期至少 B、C 两格不等
（B 闭合前 β2 = 6 ≠ 18），确认闸能区分。
载入：源脚本顶层替换 sys.stdout（import 会关掉底层 buffer）⟹ 以 AST 删去该语句后执行，
只取函数与类；源脚本与其结果文件不动。
"""
import ast
import io
import os
import contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "stack_vs_accumulator.py")

tree = ast.parse(open(SRC, encoding="utf-8").read())
keep = []
for node in tree.body:
    if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Attribute) and getattr(t.value, "id", None) == "sys" and t.attr == "stdout"
            for t in node.targets):
        continue
    if isinstance(node, ast.If):  # if __name__ == "__main__"
        continue
    keep.append(node)
ns = {"__name__": "stack_src"}
exec(compile(ast.Module(body=keep, type_ignores=[]), SRC, "exec"), ns)

models = [
    ("A 3-cycle stack", ns["build_explicit_3cycle_stack"](), [100, 101, 102], 103),
    ("B induced stack", None, [110, 111, 112], 113),
    ("C accumulator", None, [200, 201, 202], 203),
]
full = ns["build_period1_closure_full"]()
models[1] = (models[1][0], ns["build_induced_stack"](full), models[1][2], models[1][3])
models[2] = (models[2][0], full, models[2][2], models[2][3])

out = []
ok_main, ok_ctrl = [], []
for name, sc, builds, close in models:
    with contextlib.redirect_stdout(io.StringIO()):
        hist = ns["run_cycle"](sc, builds, close, name, verbose=False)
    pre, post = hist[-2], hist[-1]
    tet_pre, b_pre, b3_post = pre[5], pre[1], post[1][3]
    eq = (b3_post == tet_pre)
    ok_main.append(eq)
    ok_ctrl.append(b3_post == b_pre[2])
    out.append(f"{name:18s} pre-close beta={tuple(b_pre)} Tet={tet_pre:3d} | close beta={tuple(post[1])} "
               f"| beta3(close)==Tet(pre): {eq}")

out.append("")
out.append(f"[{'PASS' if all(ok_main) else 'FAIL'}] beta3(截断, close) == Tet(pre-close) 三格: {sum(ok_main)}/3")
out.append(f"[{'PASS' if not all(ok_ctrl) else 'FAIL'}] 证伪臂 beta3(close) == beta2(pre-close) 应不全等: "
           f"相等 {sum(ok_ctrl)}/3")
txt = "\n".join(out)
print(txt)
with open(os.path.join(HERE, "is_truncated_beta3_the_preclose_tet_count_results.txt"), "w", encoding="utf-8") as f:
    f.write(txt + "\n")
