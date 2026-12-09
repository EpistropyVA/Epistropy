"""
canonical_is_zero_full_and_one_full_over_8factorial.py

算什么：对全部 8! = 40320 个 phi（全体拷贝同一个 phi，LOC[b][phi[x]]，复用
        `why_the_rigid_shell_cannot_close_orbit_reading.py` 的 loc_B/FANO_S/T/wt 与
        `is_sharing_only_through_the_origin_for_every_phi.py` 的 kind()/locked_phis()/preserves_fano()），
        在 T 面集（14 张/拷贝）下数重数 >= 2 的面，按 kind 分类为 (deg, org, real) 三个计数，
        并与 preserves_fano(phi) 交叉制表。另对典范 phi = identity，把重数 = 2 的面按
        "哪两份拷贝共享它" 分组，报每个拷贝对的面构成（org/deg 各几张）。

辖域：phi 取全部 8! = 40320 个（一次遍历同时算 P1 的交叉表），以及合锁的 720 个（P3）。
      整数精确算术（loc_B 输出整数三元组，kind() 用整数叉乘/点乘判定，无浮点）。

预注册（运行前写）：
  P1 (deg=12 且 org=12 且 real=0) 的 phi 在全部 8! 中恰为 24 个，且这 24 个全部 preserves_fano=True。
     FAIL 格：若该三元组对应的 phi 计数 != 24，或这 24 个（或更多个）里有任何一个 preserves_fano=False
     （"第 25 个" 就是这一格）。
  P2 典范 phi = identity 下，重数=2 的 24 张 T 面按拷贝对分组恰得 12 组，每组恰 2 张面且
     恰为 "1 张 org + 1 张 deg"。FAIL 格：若某组面数 != 2，或某组不是恰好一 org 一 deg，或分组数 != 12。
  P3 单独看 "deg 计数 == 12"（不管 org/real）这一档，限定在合锁 720 个 phi 内，应恰为 48 个
     （复现闸，读数抄自 `is_sharing_only_through_the_origin_for_every_phi_results.txt` 的
     "T 面集 (⇒) 零违反的合锁 phi：42 个" 一节之外的独立读数 —— 此处只看 deg=12 这一档，不要求
     org/real 同时满足）。FAIL 格：若合锁 720 内 deg=12 的计数 != 48。
  报全 8! 的 (deg,org,real,保Fano) 交叉表（只列出现过的组合）。

证伪臂：只对拷贝 b=3 换用另一个 phi'（其余拷贝仍用 phi=identity），P2 的 "每对恰一 org 一 deg"
        分组结构应被破坏（至少一组不再是 1 org + 1 deg，或分组数改变）。
"""
import io
import itertools
from collections import Counter, defaultdict

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/canonical_is_zero_full_and_one_full_over_8factorial_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, FANO_S, T, wt = ns["loc_B"], ns["FANO_S"], ns["T"], ns["wt"]

LOC = [[loc_B(b, x)[1:] for x in range(8)] for b in range(8)]
LINES_T = [sorted(L) for L in T]
FANO_SET = {frozenset(L) for L in FANO_S}


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


_cache = {}


def kind(f):
    """'deg' 退化 · 'org' 非退化且含原点 · 'real' 其余。（逐字复用 is_sharing_only… 的判定）"""
    if f in _cache:
        return _cache[f]
    p, q, r = sorted(f)
    n = cross(sub(q, p), sub(r, p))
    if n == (0, 0, 0):
        k = "deg"
    elif dot(n, p) != 0:
        k = "real"
    else:
        s = [dot(cross(sub(b, a), sub((0, 0, 0), a)), n) for a, b in ((p, q), (q, r), (r, p))]
        k = "org" if (all(x >= 0 for x in s) or all(x <= 0 for x in s)) else "real"
    _cache[f] = k
    return k


def preserves_fano(phi):
    return {frozenset(phi[x] for x in L) for L in FANO_SET} == FANO_SET


MIDS = [x for x in range(8) if wt(x) == 2]
REST = [x for x in range(8) if wt(x) != 2]


def locked_phis():
    for pm in itertools.permutations(MIDS):
        for pr in itertools.permutations(REST):
            phi = list(range(8))
            for a, b in zip(MIDS, pm):
                phi[a] = b
            for a, b in zip(REST, pr):
                phi[a] = b
            yield tuple(phi)


def classify(phi):
    """returns (deg, org, real) counts among faces with mult>=2 under phi (single shared phi for all copies)."""
    fc = Counter()
    for b in range(8):
        Lb = LOC[b]
        for L in LINES_T:
            fc[frozenset(Lb[phi[x]] for x in L)] += 1
    kc = Counter(kind(f) for f, m in fc.items() if m >= 2)
    return kc.get("deg", 0), kc.get("org", 0), kc.get("real", 0), fc


log("=" * 78)
log("canonical_is_zero_full_and_one_full_over_8factorial")
log("=" * 78)

# ---- full 8! sweep, cross-tab (deg,org,real,preserves_fano) ----
cross_tab = Counter()
count_121200 = 0
count_121200_pf_true = 0
for p in itertools.permutations(range(8)):
    d, o, r, _ = classify(p)
    pf = preserves_fano(p)
    cross_tab[(d, o, r, pf)] += 1
    if (d, o, r) == (12, 12, 0):
        count_121200 += 1
        if pf:
            count_121200_pf_true += 1

log(f"\n[全部 8! = 40320] 交叉表 (deg,org,real,保Fano) -> 计数（只列出现过的组合）：")
for k in sorted(cross_tab):
    log(f"   {k} : {cross_tab[k]}")

p1_ok = (count_121200 == 24) and (count_121200_pf_true == 24)
log(f"\nP1: (deg=12,org=12,real=0) 的 phi 总数 {count_121200}，其中 preserves_fano=True 的 {count_121200_pf_true}"
    f"  {'PASS' if p1_ok else 'FAIL'}")

# ---- canonical phi = identity: group mult=2 T-faces by which copy-pair shares them ----
ident = tuple(range(8))
_, _, _, fc_id = classify(ident)
pair_groups = defaultdict(list)
for f, m in fc_id.items():
    if m != 2:
        continue
    owners = [b for b in range(8) for L in LINES_T if frozenset(LOC[b][ident[x]] for x in L) == f]
    owners = sorted(set(owners))
    if len(owners) != 2:
        log(f"   ⚠ 面 {sorted(f)} 重数=2 但拥有者集合大小 {len(owners)}：{owners}")
        continue
    pair_groups[tuple(owners)].append((f, kind(f)))

n_groups = len(pair_groups)
all_pairs_ok = True
for pair, faces in pair_groups.items():
    kinds = sorted(k for _, k in faces)
    ok = (len(faces) == 2 and kinds == ["deg", "org"])
    all_pairs_ok &= ok
    log(f"   拷贝对 {pair}: {len(faces)} 张面，kind={kinds}  {'OK' if ok else 'MISMATCH'}")

p2_ok = (n_groups == 12) and all_pairs_ok
log(f"\nP2: 典范 phi 下 24 张重数=2 的面分成 {n_groups} 个拷贝对分组，全部恰 1 org+1 deg：{all_pairs_ok}"
    f"  {'PASS' if p2_ok else 'FAIL'}")

# ---- P3: deg==12 alone, restricted to locked 720 ----
deg12_count = 0
locked_total = 0
for p in locked_phis():
    locked_total += 1
    d, o, r, _ = classify(p)
    if d == 12:
        deg12_count += 1
p3_ok = (deg12_count == 48)
log(f"\nP3: 合锁 {locked_total} 个 phi 中 deg=12 的（不管 org/real）计数 {deg12_count}  {'PASS' if p3_ok else 'FAIL'}")

# ---- falsification arm: only copy b=3 gets a different phi ----
log("\n[证伪臂] 只对拷贝 b=3 换用另一个 phi'，其余拷贝仍用 identity")
phi_alt = [0, 2, 1, 3, 4, 5, 6, 7]  # swap two REST labels


def classify_mixed(phi_for_b3):
    fc = Counter()
    for b in range(8):
        Lb = LOC[b]
        ph = phi_for_b3 if b == 3 else list(range(8))
        for L in LINES_T:
            fc[frozenset(Lb[ph[x]] for x in L)] += 1
    return fc


fc_mixed = classify_mixed(phi_alt)
pair_groups2 = defaultdict(list)
for f, m in fc_mixed.items():
    if m != 2:
        continue
    owners = sorted(set(b for b in range(8) for L in LINES_T
                        if frozenset(LOC[b][(phi_alt if b == 3 else list(range(8)))[x]] for x in L) == f))
    if len(owners) == 2:
        pair_groups2[tuple(owners)].append((f, kind(f)))

broken = False
for pair, faces in pair_groups2.items():
    kinds = sorted(k for _, k in faces)
    if not (len(faces) == 2 and kinds == ["deg", "org"]):
        broken = True
log(f"   打乱后拷贝对分组数 {len(pair_groups2)}（原 12），结构被破坏：{broken}"
    f"  {'PASS(证伪臂应反应)' if broken or len(pair_groups2) != 12 else 'FAIL(证伪臂未反应)'}")

log(f"\n汇总：P1 {'PASS' if p1_ok else 'FAIL'} · P2 {'PASS' if p2_ok else 'FAIL'} · P3 {'PASS' if p3_ok else 'FAIL'}")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
