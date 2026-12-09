# -*- coding: utf-8 -*-
"""
算什么：`协边表` 读表须知三「区块号不是滤子」表的四个读数全量现算——行数与环 · 最长路深度 L 层数 ·
区块号与 L 的不单调对数 · `←` 边的 r = ΔL 直方图；另报悬空来源（`←` 指向表中不存在的行）。
辖域：主矩阵全部行（含 H*）；`←` 边解析复用 cobordism_table_is_it_a_filtration.py 的 ROW_HEAD / MARK 与 ⊗ 继承；
H* 行的来源取其第 3 栏。不单调对 ＝ 有区块号的行对 (a,b)，block_a < block_b 且 L_a > L_b。
直方图两版：不含 H* 行（表中所引）· 含 H* 行。
读数见同名 _results.txt。
"""
import io, sys, collections
OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/do_the_cobordism_table_depth_readings_still_reproduce_results.txt"
LOG = []
def log(s=""):
    print(s); LOG.append(str(s))
sys.path.insert(0, "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽")
from cobordism_table_is_it_a_filtration import ROW_HEAD, MARK, SRC

lines = io.open(SRC, encoding="utf-8").read().splitlines()
rows, order, block = {}, [], {}
cur = None
for ln in lines:
    if ln.startswith("### C"):
        cur = "₀₁₂₃".index(ln[5])
    elif ln.startswith("### H"):
        cur = None
    m = ROW_HEAD.match(ln)
    if m:
        rid = m.group(1).replace("\\", "")
        rows[rid] = ln; order.append(rid); block[rid] = cur

src_of, dangling = collections.defaultdict(set), []
for rid in order:
    prev = None
    for m in MARK.finditer(rows[rid]):
        mk, tgt = m.group(1), m.group(2)
        if mk == "⊗":
            mk = prev or "⊗"
        else:
            prev = mk
        if mk == "←" and tgt != rid:
            if tgt in rows:
                src_of[rid].add(tgt)
            else:
                dangling.append((rid, tgt))
# H* 行的 ← 在第 3 栏（无「←」记号，直接写 2.5⊗3.2）
for rid in order:
    if rid.startswith("H"):
        cell = [c.strip() for c in rows[rid].split("|")[1:-1]][2]
        for t in cell.replace("⊗", " ").split():
            (src_of[rid].add(t) if t in rows else dangling.append((rid, t)))

L = {}
def depth(r, stack=()):
    if r in L: return L[r]
    if r in stack: log(f"环 at {r}"); raise SystemExit(1)
    L[r] = 1 + max((depth(s, stack + (r,)) for s in src_of[r]), default=-1)
    return L[r]
for r in order: depth(r)

hist = collections.Counter(L[d] - L[s] for d in order for s in src_of[d])
blk = [r for r in order if block[r] is not None]
conf = sum(1 for a in blk for b in blk if block[a] < block[b] and L[a] > L[b])
log(f"行数 {len(order)} · 区块分布 {collections.Counter(block[r] for r in order)}")
log(f"环 0 · L 层数 {len(set(L.values()))}")
log(f"悬空来源 {dangling}")
log(f"r=ΔL 直方图 {sorted(hist.items())} · 总 {sum(hist.values())}")
log(f"r=1: {hist[1]} · r=2: {hist[2]} · r=3: {hist[3]} · r=4: {hist[4]} · r≥5: {sum(v for k,v in hist.items() if k>=5)} (范围 {min([k for k in hist if k>=5], default=None)}–{max(hist)})")
log(f"区块/深度不单调对数 {conf}")
log(f"H* 行 ← : {{{', '.join(f'{r}: {sorted(src_of[r])}' for r in order if r.startswith('H'))}}}")
h2 = collections.Counter(L[d] - L[s] for d in order if not d.startswith("H") for s in src_of[d])
log(f"不含 H* 行：r=1: {h2[1]} · r=2: {h2[2]} · r=3: {h2[3]} · r≥5: {sum(v for k,v in h2.items() if k>=5)} · 总 {sum(h2.values())}")

io.open(OUT, "w", encoding="utf-8").write("\n".join(LOG) + "\n")
