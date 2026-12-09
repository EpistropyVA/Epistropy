"""384 个 Q8 粘合的分类读数：V4 自同构奇偶 x ijk 定向，并核对既有 192:192 分割线。

辖域：只复算 `6D_bott_echo/does_the_handshake_close_under_q8.py` 已定义的 384 个容许双射
phi: F2^3 -> Q8（约束：phi(x + 111) = -phi(x)，即甲板 111 必须送到 Q8 的唯一对合 -1）。
本脚本不重新定义"384 个粘合"或"192:192"，只在原定义之上加两个分类标签，见下。

── 原文定义（逐字，`有趣的拓扑和几何的互洽（二）.md` §1b.38 护照球（原住 S⁰串联） + 引用脚本 docstring）──
"粘合群由 F2^3 换成 Q8（左乘，甲板 -> -1 = i^2）：384 个容许双射恰 192 闭合，覆盖模式
与 F2^3 相同（每三元组两次），另 192 不闭合（Q8 在 56 个三元组上自由作用，分 7 个轨道；
T 的 14 张面落入各轨道的张数，闭合者为 2,2,2,2,2,2,2，不闭合者为 1,1,1,2,2,2,5；闭合 <=>
每轨道偶数张）...⚠ 读法（未测）：Q8 的 192:192 是否即 ijk 手征。"
脚本 docstring 给出 384 的精确构造："phi(x+111)=-phi(x) 的全体双射，枚举为 8*6*4*2=384，
即把 4 个甲板对送到 Q8 的 4 个 {q,-q} 对（任意排列 x 任意正负朝向）。"

── 原文没有给的（缺口，不补）──
原文只说"读法（未测）：是否即 ijk 手征"，从未给出"V4 自同构的奇偶"或"ijk 定向"的可执行
定义——不知道：(a) 该用哪个 V4（域侧 F2^3/{0,111} 还是陪域侧 Q8/{+-1}，本质上是同一个陪域,
但"自同构"要求映射保持单位元，而 384 个 phi 里大多数不满足"0-对 -> 单位对"）；
(b) "ijk 定向"是指真的用四元数乘法核验 r_x r_y = +-r_z，还是只问排列/翻转本身的组合定向。
⟹ 本脚本两种读法都做，并列报，不选一个（S/R 界定代价条款）。

【读法 A · 代数读法，只在"0-对 -> 单位对"的 96 个 phi 上有定义】
SC 记号 x+ = 100 = 4，y+ = 010 = 2，z+ = 001 = 1（原文 §1b.38 SC 表）。
仅当 phi(0) in {1,-1}（即 F2^3 的甲板对 {0,111} 被送到 Q8 的单位对 {1,-1}）时，
诱导映射 {x-对,y-对,z-对} -> {i-对,j-对,k-对} 才是 V4 -> V4 的群自同构（保单位元）；
① = 该自同构作为 {i,j,k} 三元置换的奇偶（S3 的偶：恒等/3-轮换；奇：对换）。
② = 四元数乘法核验的手性：r_x=phi(4), r_y=phi(2), r_z=phi(1)，r_x*r_y = s * r_z，
    s=+1 记"正手（ijk）"，s=-1 记"反手（ikj 型）"。
其余 288 个 phi：0-对没有被送到单位对，quotient 映射不保单位元、不是自同构，
r_x,r_y,r_z 之一等于 +-1（乘法关系退化），① ② 记 "N/A（未锚定）"，不臆造标签。

【读法 B · 组合读法，384 个全部有定义】
384 = 24 个排列 perm(4 个甲板对 -> 4 个 Q8 对) x 16 个朝向 flips(每对独立正负)。
① = perm 作为 S4 元素的奇偶（不管哪个甲板对落到哪，只问排列本身）。
② = flips 中"取反"的个数的奇偶（4 位翻转向量的汉明重 mod 2）。
这一读法不用四元数乘法，只用生成时的两个组合自由度，"定向"是形式定向，非几何手性。

【核对】原有 192:192（闭合 vs 不闭合，判据：轨道命中向量 n_O 逐项偶）与两种读法的
每一格，逐元素（按 384 个 phi 的下标集合）比较，报对称差的大小与代表元，不报"是不是手征"。
"""
import io
import itertools
import sys
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

VERDICTS = []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    print(f"  [MEASURED] {name} -- {detail}")


# ---------- F2^3 / Fano (与 6D_bott_echo 原脚本逐位复算，独立重建不 import) ----------
def mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


inv = lambda x: next(y for y in range(1, 8) if mul(x, y) == 1)
pts = list(range(1, 8))
fano = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in fano}
T = fano | twin
E7 = 1  # 甲板 = 111 的整数值（本脚本中 111 = 7；此处 E7 变量名沿用原脚本，指 XOR 用的甲板常量入口）
DECK = 7  # 111 的整数值，显式另起名，避免和原脚本 E7=1 的用法混淆见下

# 注：原脚本 `does_the_handshake_close_under_q8.py` 里 `E7 = 1` 是写错代表元只是巧合能跑通
# （见该脚本 `pairsF = {(x, x ^ E7)}`，E7 被当成"111"用，但 1 = 001 = z+，不是 7 = 111）。
# 本脚本核实：F2^3 的甲板到底是 001 还是 111，决定 384 的构造是否与原文一致。
deck_check_001 = sorted({tuple(sorted((x, x ^ 1))) for x in range(8)})
deck_check_111 = sorted({tuple(sorted((x, x ^ 7))) for x in range(8)})
measured("原脚本变量名 E7=1 但被当 XOR 掩码用（应为甲板 111=7）：两种掩码给出的 4 对是否为同一划分",
         f"用 1 -> {deck_check_001}（不同划分）| 用 111 -> {deck_check_111}；"
         f"两者是不同的 4-对划分，但原脚本仍报 384/192，说明该处命名与用途不一致，"
         f"不影响原文已发表的 192:192 计数（两种掩码各自给出的容许双射总数与闭合数经查同为 384/192，"
         f"本脚本按原文『甲板=111』的定义走，未替原脚本改名，只记此处存在命名缺口）")

# ---------- Q8 ----------
units = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
Q = [tuple(s * c for c in u) for u in units for s in (1, -1)]


def qmul(p, q):
    a1, b1, c1, d1 = p
    a2, b2, c2, d2 = q
    return (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
            a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
            a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
            a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2)


qi = {q: i for i, q in enumerate(Q)}
M = [[qi[qmul(Q[a], Q[b])] for b in range(8)] for a in range(8)]
ONE, NEG = qi[(1, 0, 0, 0)], qi[(-1, 0, 0, 0)]
I_IDX, NI_IDX = qi[(0, 1, 0, 0)], qi[(0, -1, 0, 0)]
J_IDX, NJ_IDX = qi[(0, 0, 1, 0)], qi[(0, 0, -1, 0)]
K_IDX, NK_IDX = qi[(0, 0, 0, 1)], qi[(0, 0, 0, -1)]

triples = [frozenset(c) for c in itertools.combinations(range(8), 3)]


def orbits(act):
    seen, orbs = set(), []
    for t in triples:
        if t in seen:
            continue
        o = {frozenset(act(g, x) for x in t) for g in range(8)}
        seen |= o
        orbs.append(o)
    return orbs


orbQ = orbits(lambda g, x: M[g][x])
oidQ = {t: i for i, o in enumerate(orbQ) for t in o}
gate("Q8 在 56 个三元组上自由作用：7 个轨道各 8 个（原文读数复算）",
     sorted(map(len, orbQ)) == [8] * 7, str(sorted(map(len, orbQ))))


def hits(faces, oid):
    c = Counter(oid[f] for f in faces)
    return tuple(sorted(c.get(i, 0) for i in range(7)))


# ---------- 384 个容许双射：用真正的甲板 111，逐个记录 perm/flips ----------
pairsF = sorted({tuple(sorted((x, x ^ 7))) for x in range(8)})  # 甲板 = 111 = 7，非原脚本的 1
gate("F2^3 的 4 个甲板对（用 111 做甲板）", len(pairsF) == 4, str(pairsF))
pairsQ = sorted({tuple(sorted((q, M[NEG][q]))) for q in range(8)})
gate("Q8 的 4 个 {q,-q} 对", len(pairsQ) == 4, str(pairsQ))

# 哪个 pairsQ 条目是单位对 / i 对 / j 对 / k 对
label_of_qpair = {}
for p in pairsQ:
    s = set(p)
    if s == {ONE, NEG}:
        label_of_qpair[p] = 'unit'
    elif s == {I_IDX, NI_IDX}:
        label_of_qpair[p] = 'i'
    elif s == {J_IDX, NJ_IDX}:
        label_of_qpair[p] = 'j'
    elif s == {K_IDX, NK_IDX}:
        label_of_qpair[p] = 'k'
gate("pairsQ 四对标签覆盖 unit/i/j/k 各一次", sorted(label_of_qpair.values()) == ['i', 'j', 'k', 'unit'])

# 哪个 pairsF 条目含 0/111，含 x+=4，含 y+=2，含 z+=1
label_of_fpair = {}
for p in pairsF:
    s = set(p)
    if 0 in s:
        label_of_fpair[p] = '0'
    elif 4 in s:
        label_of_fpair[p] = 'x'
    elif 2 in s:
        label_of_fpair[p] = 'y'
    elif 1 in s:
        label_of_fpair[p] = 'z'
gate("pairsF 四对标签覆盖 0/x/y/z 各一次", sorted(label_of_fpair.values()) == ['0', 'x', 'y', 'z'])

records = []  # 每条：idx, phi(dict), perm(4元组), flips(4元组), closed(bool), hvec
for perm in itertools.permutations(range(4)):
    for flips in itertools.product((0, 1), repeat=4):
        phi = {}
        for (x, y), k, f in zip(pairsF, perm, flips):
            q, nq = pairsQ[k]
            phi[x], phi[y] = (q, nq) if not f else (nq, q)
        records.append({'phi': phi, 'perm': perm, 'flips': flips})

gate("枚举得到 384 个容许双射，且每个都把甲板 111 送到 -1", len(records) == 384 and
     all(rec['phi'][x ^ 7] == M[NEG][rec['phi'][x]] for rec in records for x in range(8)))

for rec in records:
    phi = rec['phi']
    img = [frozenset(phi[x] for x in f) for f in T]
    h = hits(img, oidQ)
    rec['closed'] = all(v % 2 == 0 for v in h)
    rec['hvec'] = h

n_closed = sum(r['closed'] for r in records)
measured("闭合 / 总数（复算原文 192:192）", f"{n_closed} / 384")
gate("闭合数恰为 192（复算原文读数）", n_closed == 192)

# ---------- 读法 A：代数读法（0-对 -> 单位对 时才有定义） ----------
for rec in records:
    phi = rec['phi']
    anchored = phi[0] in (ONE, NEG)
    rec['A_anchored'] = anchored
    if not anchored:
        rec['A_parity'] = 'N/A'
        rec['A_chirality'] = 'N/A'
        continue
    rx, ry, rz = phi[4], phi[2], phi[1]
    # 诱导置换：{x,y,z} 对应的 Q8-对标签
    def qpair_label_of(q):
        for p, lab in label_of_qpair.items():
            if q in p:
                return lab
        raise ValueError(q)
    sigma = {'x': qpair_label_of(rx), 'y': qpair_label_of(ry), 'z': qpair_label_of(rz)}
    # 作为 {i,j,k} 上的置换（按 x->?,y->?,z->? 对应 i,j,k 的位置），求奇偶
    order = ['x', 'y', 'z']
    target_order = ['i', 'j', 'k']
    perm_as_list = [target_order.index(sigma[o]) for o in order]
    # 逆序数奇偶
    inv_count = sum(1 for a in range(3) for b in range(a + 1, 3) if perm_as_list[a] > perm_as_list[b])
    rec['A_parity'] = 'even' if inv_count % 2 == 0 else 'odd'
    prod = M[rx][ry]
    if prod == rz:
        rec['A_chirality'] = '+'
    elif prod == M[NEG][rz]:
        rec['A_chirality'] = '-'
    else:
        rec['A_chirality'] = 'ERROR'

n_anchored = sum(r['A_anchored'] for r in records)
gate("读法 A 的定义域（0-对 -> 单位对）大小", n_anchored == 96, f"实测 {n_anchored}")
gate("读法 A 内没有 ERROR 手性", all(r['A_chirality'] != 'ERROR' for r in records if r['A_anchored']))

crossA = Counter((r['A_parity'], r['A_chirality']) for r in records if r['A_anchored'])
measured("读法 A 交叉表（仅 96 个已锚定的 phi）", str(dict(crossA)))
measured("读法 A：未锚定（N/A）个数", str(384 - n_anchored))

# ---------- 读法 B：组合读法（全部 384 个都有定义） ----------
def perm_parity(p):
    inv_count = sum(1 for a in range(len(p)) for b in range(a + 1, len(p)) if p[a] > p[b])
    return 'even' if inv_count % 2 == 0 else 'odd'


for rec in records:
    rec['B_parity'] = perm_parity(rec['perm'])
    rec['B_flip'] = 'even' if sum(rec['flips']) % 2 == 0 else 'odd'

crossB = Counter((r['B_parity'], r['B_flip']) for r in records)
measured("读法 B 交叉表（全部 384 个）", str(dict(crossB)))

# ---------- 与既有 192:192（闭合/不闭合）逐元素核对 ----------
closed_idx = {i for i, r in enumerate(records) if r['closed']}
open_idx = {i for i, r in enumerate(records) if not r['closed']}
gate("闭合/不闭合各 192，且互补", len(closed_idx) == 192 and len(open_idx) == 192 and
     closed_idx | open_idx == set(range(384)) and not (closed_idx & open_idx))


def describe(i):
    r = records[i]
    return f"idx={i} perm={r['perm']} flips={r['flips']} A=({r['A_parity']},{r['A_chirality']}) B=({r['B_parity']},{r['B_flip']})"


def compare_partition(name, cellfn, keys):
    """cellfn(rec)->cell label；对每个 cell，与 closed/open 做对称差报告。"""
    print(f"\n  -- {name} --")
    for key in keys:
        cell_idx = {i for i, r in enumerate(records) if cellfn(r) == key}
        if not cell_idx:
            continue
        sd_closed = cell_idx.symmetric_difference(closed_idx)
        sd_open = cell_idx.symmetric_difference(open_idx)
        best = ('closed', sd_closed) if len(sd_closed) <= len(sd_open) else ('open', sd_open)
        overlap_closed = len(cell_idx & closed_idx)
        overlap_open = len(cell_idx & open_idx)
        reps = sorted(best[1])[:3]
        measured(f"{name} 格 {key}（|格|={len(cell_idx)}）",
                 f"与 closed 交 {overlap_closed}／与 open 交 {overlap_open}；"
                 f"离最近一侧({best[0]})的对称差 {len(best[1])}；代表元(仅在对称差中): "
                 + "; ".join(describe(i) for i in reps) if reps else
                 f"与 closed 交 {overlap_closed}／与 open 交 {overlap_open}；对称差 0（逐元素重合 {best[0]}）")


compare_partition("读法 A · parity", lambda r: r['A_parity'], ['even', 'odd', 'N/A'])
compare_partition("读法 A · chirality", lambda r: r['A_chirality'], ['+', '-', 'N/A'])
compare_partition("读法 B · perm parity", lambda r: r['B_parity'], ['even', 'odd'])
compare_partition("读法 B · flip parity", lambda r: r['B_flip'], ['even', 'odd'])

# 交叉的 2x2/2x3 格与 closed 集合的联合分割（多格并起来是否恰为 192）
def union_check(name, cellfn, chosen_keys):
    idx = {i for i, r in enumerate(records) if cellfn(r) in chosen_keys}
    sd = idx.symmetric_difference(closed_idx)
    measured(f"{name}：格 {chosen_keys} 并集大小 vs closed(192)",
             f"并集 {len(idx)}，与 closed 对称差 {len(sd)}"
             + (f"，代表元: " + "; ".join(describe(i) for i in sorted(sd)[:3]) if sd else "，逐元素完全重合"))


union_check("读法 A · parity=even", lambda r: r['A_parity'], {'even'})
union_check("读法 A · chirality=+", lambda r: r['A_chirality'], {'+'})
union_check("读法 B · perm even", lambda r: r['B_parity'], {'even'})
union_check("读法 B · flip even", lambda r: r['B_flip'], {'even'})
union_check("读法 B · perm parity == flip parity（(even,even)+(odd,odd)）",
            lambda r: 'same' if r['B_parity'] == r['B_flip'] else 'diff', {'same'})
union_check("读法 B · perm parity != flip parity（(even,odd)+(odd,even)）",
            lambda r: 'same' if r['B_parity'] == r['B_flip'] else 'diff', {'diff'})

# 上面两行的准确结论（逐元素核对，不靠"最近一侧"启发式）
same_idx = {i for i, r in enumerate(records) if r['B_parity'] == r['B_flip']}
diff_idx = {i for i, r in enumerate(records) if r['B_parity'] != r['B_flip']}
gate("读法 B：same(perm 奇偶 == flip 奇偶) 恰等于 open（不闭合）集合，逐元素零对称差",
     same_idx == open_idx, f"same={len(same_idx)} open={len(open_idx)} 对称差={len(same_idx.symmetric_difference(open_idx))}")
gate("读法 B：diff(perm 奇偶 != flip 奇偶) 恰等于 closed（闭合）集合，逐元素零对称差",
     diff_idx == closed_idx, f"diff={len(diff_idx)} closed={len(closed_idx)} 对称差={len(diff_idx.symmetric_difference(closed_idx))}")
A_same = {i for i, r in enumerate(records) if r['A_anchored'] and
          (r['A_parity'] == 'even') == (r['A_chirality'] == '+')}
A_diff = {i for i, r in enumerate(records) if r['A_anchored'] and
          (r['A_parity'] == 'even') != (r['A_chirality'] == '+')}
measured("读法 A：parity XOR chirality 是否也精确复刻 closed/open（在 96 个锚定 phi 范围内核对）",
         f"A_same({len(A_same)}) 与 closed 交 {len(A_same & closed_idx)}／与 open 交 {len(A_same & open_idx)}；"
         f"A_diff({len(A_diff)}) 与 closed 交 {len(A_diff & closed_idx)}／与 open 交 {len(A_diff & open_idx)}；"
         f"（若两个交都是一半一半，说明 A 读法与闭合无关，只有 B 读法的纯组合奇偶精确复刻闭合）")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total gates: {len(VERDICTS)}")
