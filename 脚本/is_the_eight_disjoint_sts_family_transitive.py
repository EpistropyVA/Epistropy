r"""Is the family of 8 block-disjoint STS(7) transitive under Aut(Fano) = GL(3,2)?

Open item taken from `（工具）同名登记·一名多物.md`, the "eight 8s" table, whose row
  "无公共块 STS(7) 的份数 —— 与一份固定 STS(7) 块不交的 STS(7) 恰 8 份"
carries the caveat, quoted verbatim:
  "「无公共块 STS(7)」那一行在 Aut(Fano) 下的传递性本节未验，登记为待验——它不传递则该行退出
   合并、独立成撞脸。"
That row is merged with three other 8s (Singer subgroups, 维度树 H.7 的 W² 拷贝数, P^1(F7))
on the strength of `§29`'s "transitive 8 is unique", and the merge is only licensed if this
row is transitive too.  This script settles the caveat.

Setting.  Points = the 7 nonzero vectors of F2^3.  F = the standard Fano plane (the 7 lines).
Aut(F) = GL(3,2), order 168, acting on the 7 points.  D = the set of STS(7) on those 7 points
sharing no block with F.  Stab_{GL(3,2)}(F) = GL(3,2) itself (it preserves F setwise), so
GL(3,2) acts on D; the question is whether that action is transitive.

Predictions registered BEFORE the run (named FAIL cells).
  F1 liveness: exactly 30 STS(7) on 7 points, and |GL(3,2)| = 168 acting faithfully on the
     7 points.  FAIL cell: either count off.
  F2 |D| = 8, reproducing the registered count.  FAIL cell: anything other than 8.
  F3 the multiplicative twin (the image of F under x -> x^{-1} in F8) lies in D.
     FAIL cell: the twin shares a block with F.
  F4 THE OPEN ITEM: GL(3,2) acts transitively on D.  Prediction: transitive, because the
     point stabiliser would then have order 168/8 = 21 = |N(C7)|, matching the other three
     8s in the table.  FAIL cell: two or more orbits -- in which case the registered row must
     leave the merge and stand as a 撞脸, exactly as the caveat says.
  F5 if transitive, report the stabiliser of one member and whether it is conjugate to the
     Singer normaliser N(C7) of order 21 (the merge's actual content, not just the orbit size).
     FAIL cell: stabiliser order != 21 while the action is transitive (impossible; acts as an
     internal consistency check on the orbit computation).
  F6 falsification arm that must react: the same orbit routine applied to the 30 STS(7) as a
     whole must return 1 orbit (GL(3,2) is NOT transitive on all 30 -- it fixes F -- so the
     expected answer there is 2+ orbits; if the routine returns 1, it is not discriminating).

Exact arithmetic; full enumeration, no sampling.
"""
import sys
import io
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


def f8mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


f8inv = lambda x: next(y for y in range(1, 8) if f8mul(x, y) == 1)
PTS = list(range(1, 8))
FANO = frozenset(frozenset((x, y, x ^ y)) for x in PTS for y in PTS if x < y)
TWIN = frozenset(frozenset(f8inv(x) for x in L) for L in FANO)
ALL3 = [frozenset(c) for c in itertools.combinations(PTS, 3)]


def is_sts(blocks):
    blocks = list(blocks)
    return (len(blocks) == 7
            and all(len(a & b) == 1 for a, b in itertools.combinations(blocks, 2))
            and all(sum(1 for b in blocks if {x, y} <= b) == 1
                    for x, y in itertools.combinations(PTS, 2)))


STS = [frozenset(S) for S in itertools.combinations(ALL3, 7) if is_sts(S)]

# GL(3,2) as the 168 invertible 3x3 matrices over F2, acting on 1..7 by matrix-vector product
def apply_mat(M, v):
    out = 0
    for i in range(3):
        if sum(M[i][j] * ((v >> j) & 1) for j in range(3)) % 2:
            out |= 1 << i
    return out


GL = []
for bits in itertools.product((0, 1), repeat=9):
    M = [list(bits[0:3]), list(bits[3:6]), list(bits[6:9])]
    img = [apply_mat(M, v) for v in PTS]
    if sorted(img) == PTS:
        GL.append(tuple(img))                  # permutation of 1..7, index v-1


def act_perm(g, v):
    return g[v - 1]


def act_sts(g, S):
    return frozenset(frozenset(act_perm(g, x) for x in B) for B in S)


print("\n[F1] liveness")
gate("F1 7 点上的 STS(7) 恰 30 个", len(STS) == 30, str(len(STS)))
gate("F1 GL(3,2) 阶 168 且在 7 点上忠实", len(GL) == 168 and len(set(GL)) == 168)
gate("F1 GL(3,2) 保住标准 Fano", all(act_sts(g, FANO) == FANO for g in GL))

print("\n[F2/F3] 与 F 无公共块的那一族")
D = [S for S in STS if not (S & FANO)]
gate("F2 |D| = 8（复现登记数）", len(D) == 8, str(len(D)))
gate("F3 乘法孪生落在 D 里", TWIN in D, f"与 F 共享块数 {len(TWIN & FANO)}")

print("\n[F4/F5] 待验项：GL(3,2) 在 D 上传递吗")


def orbits(elems, group, act):
    elems = set(elems)
    out = []
    while elems:
        s = next(iter(elems))
        o = {act(g, s) for g in group}
        out.append(o)
        elems -= o
    return out


orbD = orbits(D, GL, act_sts)
gate("F4 GL(3,2) 在 D 上传递（该行可留在合并里）", len(orbD) == 1,
     f"轨道数 {len(orbD)}，大小 {sorted(len(o) for o in orbD)}")
stab = [g for g in GL if act_sts(g, TWIN) == TWIN]
gate("F5 稳定子阶 = 168/8 = 21", len(stab) == 21, str(len(stab)))
# is the stabiliser conjugate to N(C7)?  N(C7) is the unique (up to conjugacy) subgroup of
# order 21 in GL(3,2); report its element-order multiset as the identifying datum.


def order_of(g):
    x, k = g, 1
    while x != tuple(PTS):
        x = tuple(act_perm(g, v) for v in x)
        k += 1
    return k


om = sorted(order_of(g) for g in stab)
measured("F5 孪生的稳定子：阶 ＋ 元素阶重集", f"{len(stab)} · {om}")
n7 = sum(1 for g in GL if order_of(g) == 7)
measured("F5 GL(3,2) 中 7 阶元个数（Sylow-7 个数 = 48/6 = 8）", f"{n7} 个 ⟹ Sylow-7 子群 {n7 // 6} 个")
gate("F5 稳定子含 7 阶元（⟹ 含一个 Sylow-7，阶 21 ⟹ 即 N(C₇)）", 7 in om)

print("\n[F6] 证伪臂：同一套轨道程序作用在全部 30 个 STS 上必须给 >1 个轨道")
orb30 = orbits(STS, GL, act_sts)
gate("F6 30 个 STS 上轨道数 > 1（程序有分辨力）", len(orb30) > 1,
     f"轨道数 {len(orb30)}，大小 {sorted(len(o) for o in orb30)}")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
