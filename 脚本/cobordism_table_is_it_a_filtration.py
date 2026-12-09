# -*- coding: utf-8 -*-
"""
辖域：`product/math/协边表·有限代数确定物理.md` 的主矩阵行（58 行）。

问：表头自称「行 := 推导步骤（协边滤子偏序）」。那个偏序是不是一个真滤过？

判据（标准定义）：设 F_p = 区块号 ≤ p 的全部行。偏序是滤过 ⟺ 每一行的**输入源**
都住在不高于自己的区块里，即 block(source) ≤ block(target) 对一切 `←` 边成立。
（等价于 ∂F_p ⊆ F_p：低区块的子复形在导出下封闭。）

同时输出 r-分级：r := block(target) − block(source)，按 `Epistropy T1` 的梯子
  r = −1 filtration only, no differential | r = 0 adjacent quotients
  r = 1 = the chain complex | r ≥ 2 crossing levels

读数：
  1. 违例行（block(source) > block(target)）—— 有一条即判否
  2. `←` 边的 r 直方图 —— r≥2 的那些是候选高阶微分
  3. `↪` 边单列 —— 按 v502 判读它是 r=−1（存在性/包含），不付跨级税
"""
import re
import collections

SRC = r"D:\AI thoery\.agent\memory\product\math\协边表·有限代数确定物理.md"

ROWID = r"\d+(?:\.\d+)*"
# 行首：| 0.1.1 |  或  | H*.1 |
ROW_HEAD = re.compile(r"^\|\s*(H\\?\*\.\d+|" + ROWID + r")\s*\|")
# 记号 + 行号。⊥ 常出现在散文里（如 1D⊥2D、序⊥产物面），只有后接行号才算引用
MARK = re.compile(r"([←⊥↪→⊗∂])\s*(" + ROWID + r")")
# 逗号续接：`↪1.3, 3.9` · `→3.10, 3.11` 里逗号后的行号同属前一个记号。
# MARK 只取第一个目标（被 do_the_cobordism_table_depth_readings_still_reproduce 等 import，
# 那些只读 `←`，而 `←` 后从不逗号续接 ⟹ 不受影响）；本脚本走 iter_marks 展开。
MARK_LIST = re.compile(r"([←⊥↪→⊗∂])\s*(" + ROWID + r"(?:\s*,\s*" + ROWID + r")*)")


def iter_marks(text):
    """(记号, 目标) 逐个产出；逗号续接的目标展开，各带同一记号。"""
    for m in MARK_LIST.finditer(text):
        for tgt in re.split(r"\s*,\s*", m.group(2)):
            yield m.group(1), tgt


def block_of(rid):
    """区块号 = 行号的整数部分。H* 行是多行组合 readout，单列。"""
    if rid.startswith("H"):
        return None
    return int(rid.split(".")[0])


def main():
    with open(SRC, encoding="utf-8") as f:
        lines = f.readlines()

    rows = {}          # rid -> 该行原文
    order = []
    for ln in lines:
        m = ROW_HEAD.match(ln)
        if not m:
            continue
        rid = m.group(1).replace("\\", "")
        rows[rid] = ln.rstrip("\n")
        order.append(rid)

    print("=" * 78)
    print("协边表 · 主矩阵行数 = %d" % len(order))
    print("区块分布：", dict(collections.Counter(
        ("H*" if block_of(r) is None else block_of(r)) for r in order)))
    print("=" * 78)

    edges = []   # (mark, src, dst)
    for rid in order:
        text = rows[rid]
        # 只扫「流」栏（第 2 个 | 与第 3 个 | 之间）以外也可能有引用，
        # 但记号引用集中在流栏；为不漏，全行扫描后剔除自引。
        prev_mark = None
        for mk, tgt in iter_marks(text):
            if mk == "⊗":
                # ⊗ 继承前一个记号的语义（`←A⊗B⊗C` 里 B、C 也是输入源）
                mk_eff = prev_mark if prev_mark else "⊗"
            else:
                mk_eff = mk
                prev_mark = mk
            if tgt == rid:
                continue
            if tgt not in rows:
                edges.append(("?" + mk_eff, rid, tgt))   # 指向不存在的行
                continue
            edges.append((mk_eff, rid, tgt))

    # `←`/`↪`/`⊥` 的方向语义：
    #   ←X 写在 Y 行 ⟹ X 是源，Y 是靶     (src=X, dst=Y)
    #   →X 写在 Y 行 ⟹ Y 是源，X 是靶     (src=Y, dst=X)
    #   ↪X 写在 Y 行 ⟹ Y 被 X 引用/包含   (src=Y, dst=X)
    #   ⊥X 写在 Y 行 ⟹ 无向正交约束
    directed = []
    for mk, owner, other in edges:
        base = mk.lstrip("?")
        miss = mk.startswith("?")
        if base in ("←",):
            directed.append(("←", other, owner, miss))
        elif base in ("→", "∂"):
            directed.append((base, owner, other, miss))
        elif base == "↪":
            directed.append(("↪", owner, other, miss))
        elif base == "⊥":
            directed.append(("⊥", owner, other, miss))

    print()
    print("### 1 · 滤过判定：`←` 输入源边，block(src) 必须 ≤ block(dst)")
    print()
    viol, ok, skipped = [], [], []
    for mk, s, d, miss in directed:
        if mk != "←":
            continue
        if miss:
            skipped.append((s, d, "源行不存在"))
            continue
        bs, bd = block_of(s), block_of(d)
        if bs is None or bd is None:
            skipped.append((s, d, "H* 行，区块未定义"))
            continue
        (viol if bs > bd else ok).append((s, d, bs, bd, bd - bs))

    print("  合规 %d 条 · 违例 %d 条 · 跳过 %d 条" % (len(ok), len(viol), len(skipped)))
    if viol:
        print("  ☠ 违例（输入源住在更高区块 ⟹ 不是滤过）：")
        for s, d, bs, bd, r in viol:
            print("     %-8s(块%s)  →  %-8s(块%s)   r = %d" % (s, bs, d, bd, r))
    else:
        print("  ✓ 零违例 ⟹ 区块编号在 `←` 边下是一个真滤过（∂F_p ⊆ F_p）")
    for s, d, why in skipped:
        print("     [跳过] %s → %s  （%s）" % (s, d, why))

    print()
    print("### 2 · `←` 边的 r-分级（r = block(dst) − block(src)）")
    print()
    hist = collections.Counter(r for _, _, _, _, r in ok)
    ladder = {-1: "filtration only, no differential",
              0: "adjacent quotients",
              1: "= the chain complex (∂)",
              2: "crossing 2 levels", 3: "crossing 3 levels", 4: "crossing 4 levels"}
    for r in sorted(hist):
        print("  r = %2d : %2d 条   %s" % (r, hist[r], ladder.get(r, "")))
    print()
    print("  r ≥ 2 的边（候选高阶微分，按 T1 no-skip 须逐级结清）：")
    hi = [(s, d, bs, bd, r) for s, d, bs, bd, r in ok if r >= 2]
    if not hi:
        print("     （无）")
    for s, d, bs, bd, r in sorted(hi, key=lambda t: -t[4]):
        # 该靶行有没有中间层的 ⊥/← 结清？
        mids = sorted({block_of(x) for m2, x, y, mi in directed
                       if y == d and not mi and m2 in ("←", "⊥")
                       and block_of(x) is not None and bs < block_of(x) < bd})
        print("     %-8s(块%d) → %-8s(块%d)  r=%d   中间层结清: %s"
              % (s, bs, d, bd, r, mids if mids else "无"))

    print()
    print("### 3 · `↪` 边（子结构包含/被引用）—— v502 判读为 r = −1，不付跨级税")
    print()
    inc = [(s, d) for mk, s, d, miss in directed if mk == "↪" and not miss]
    for s, d in inc:
        bs, bd = block_of(s), block_of(d)
        span = "块%s → 块%s" % (bs, bd)
        note = ""
        if bs is not None and bd is not None and bd - bs >= 2:
            note = "   ← 若按 `←` 读则为 r=%d，按 `↪` 读则 r=−1" % (bd - bs)
        print("     %-8s ↪ %-8s   %s%s" % (s, d, span, note))

    print()
    print("### 4 · 记号两端不一致的边（一端写 ↪、另一端写 ←）")
    print()
    pair = collections.defaultdict(set)
    for mk, s, d, miss in directed:
        if miss:
            continue
        pair[(s, d)].add(mk)
    incons = {k: v for k, v in pair.items() if len(v) > 1}
    if not incons:
        print("     （无）")
    for (s, d), ms in sorted(incons.items()):
        print("     %s → %s : %s" % (s, d, sorted(ms)))
    # 跨行对照：A 行写 ↪B，B 行写 ←A
    print()
    print("  同一条边被两行各记一次且记号不同：")
    found = False
    for (s, d), ms in pair.items():
        rev = pair.get((d, s))
        if rev and ms != rev:
            print("     %s→%s %s   /   %s→%s %s" % (s, d, sorted(ms), d, s, sorted(rev)))
            found = True
    if not found:
        print("     （无）")

    print()
    print("=" * 78)
    print("闸：以上四节任一节出现违例，「协边滤子偏序 = 真滤过」即判否。")
    print("=" * 78)


if __name__ == "__main__":
    main()
