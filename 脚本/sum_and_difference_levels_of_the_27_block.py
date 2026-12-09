"""
sum_and_difference_levels_of_the_27_block.py

算什么：{-1,0,1}^3 的 27 个整点，按非零坐标数分级（0/1/2/3）；与 W3 的 14 个位置
        （从 `why_the_rigid_shell_cannot_close_orbit_reading.py` 的 loc_B 取，8 份拷贝合并去重后
        应恰为 14 个不同位置）比对"占用/空"；用 t1=(1,1,1), t2=(1,-1,-1), t3=(-1,1,-1),
        t4=(-1,-1,1)（和为 0，即 Z^4 的核 (1,1,1,1) 被商掉）写出：顶点 = ±t_i，
        面心 = (t_i+t_j)/2 (i<j)，棱中点 = (t_i-t_j)/2 (i != j)；逐点核对每个非原点的点
        恰有这样一种表示，并报它是"和型"（顶点/面心）还是"差型"（棱中点）；报每点坐标和的奇偶。

辖域：{-1,0,1}^3 全部 27 点，整数精确算术（分数用 fractions.Fraction 存半整数中间量，
      最终都化为整数比较，无浮点）。

预注册（运行前写）：
  S1 占用（= loc_B 的 14 个位置）恰为非零坐标数 1 与 3 的点集合，共 14 个，坐标和全为奇数。
     FAIL 格：若占用点集合与 {非零坐标数 in {1,3}} 不完全重合，或坐标和出现偶数。
  S2 空（= 补集）恰为非零坐标数 0 与 2 的点集合，共 13 个，坐标和全为偶数。
     FAIL 格：若空点集合与 {非零坐标数 in {0,2}} 不完全重合，或坐标和出现奇数。
  S3 26 个非原点点里，每点恰有一种表示：8 个顶点（±t_i）+ 6 个面心（(t_i+t_j)/2, i<j）+
     12 个棱中点（(t_i-t_j)/2, i!=j 有序对）= 26，且互不重复、互不遗漏；顶点/面心记"和型"，
     棱中点记"差型"。FAIL 格：若某点没有表示、有多种表示、或 26 个表示点数对不上。
  ⚠ 本项接近恒真（分级本身决定了结果，S1/S2 本质是重新描述"占用=奇权"这一定义），
     在结果文件头写明"核对，不作独立证据"。
证伪臂：把 t1..t4 换成不满足"和为 0"的四个向量（如四个标准基向量的±1组合但不来自同一分拆），
        重算顶点/面心/棱中点覆盖，预期不再恰好 26 点无重复无遗漏。
"""
import io
import itertools
from fractions import Fraction as Fr

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/sum_and_difference_levels_of_the_27_block_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


log("=" * 78)
log("sum_and_difference_levels_of_the_27_block")
log("⚠ 本项接近恒真（分级本身决定了结果），核对，不作独立证据")
log("=" * 78)

src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B = ns["loc_B"]

W3 = sorted({loc_B(b, x)[1:] for b in range(8) for x in range(8)})
log(f"\nW3 的 14 个位置（去重后）：{len(W3)} 个")
assert len(W3) == 14, f"⚠ 期望 14 个，实得 {len(W3)}"

ALL27 = list(itertools.product((-1, 0, 1), repeat=3))
assert len(ALL27) == 27

by_nz = {}
for p in ALL27:
    nz = sum(1 for c in p if c != 0)
    by_nz.setdefault(nz, []).append(p)

occupied_pred = set(by_nz.get(1, [])) | set(by_nz.get(3, []))
empty_pred = set(by_nz.get(0, [])) | set(by_nz.get(2, []))
occupied_actual = set(W3)
empty_actual = set(ALL27) - occupied_actual

log(f"\n非零坐标数分级：{{k: 点数}} = {{k: len(v) for k,v in by_nz.items()}}"
    .replace("{k: len(v) for k,v in by_nz.items()}", str({k: len(v) for k, v in sorted(by_nz.items())})))

s1_set_ok = (occupied_pred == occupied_actual)
s1_parity_ok = all(sum(p) % 2 != 0 for p in occupied_actual)
s1_ok = s1_set_ok and s1_parity_ok and len(occupied_actual) == 14
log(f"\nS1: 占用集合(来自 loc_B) == 非零坐标数{{1,3}}集合：{s1_set_ok}；"
    f"占用点数 {len(occupied_actual)}（预期14）；占用点坐标和全奇：{s1_parity_ok}  {'PASS' if s1_ok else 'FAIL'}")

s2_set_ok = (empty_pred == empty_actual)
s2_parity_ok = all(sum(p) % 2 == 0 for p in empty_actual)
s2_ok = s2_set_ok and s2_parity_ok and len(empty_actual) == 13
log(f"S2: 空集合 == 非零坐标数{{0,2}}集合：{s2_set_ok}；空点数 {len(empty_actual)}（预期13）；"
    f"空点坐标和全偶：{s2_parity_ok}  {'PASS' if s2_ok else 'FAIL'}")

# ---- t_i decomposition ----
T = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
NAMES = ["t1", "t2", "t3", "t4"]
assert tuple(sum(c[k] for c in T) for k in range(3)) == (0, 0, 0), "t_i 之和须为 0"


def half(v):
    """v 的各分量除以 2，若非整数则返回 None。"""
    out = []
    for c in v:
        fr = Fr(c, 2)
        if fr.denominator != 1:
            return None
        out.append(int(fr))
    return tuple(out)


reps = {}  # point -> list of (kind, label)
for i, (name, t) in enumerate(zip(NAMES, T)):
    for sign, label in ((1, f"+{name}"), (-1, f"-{name}")):
        v = tuple(sign * c for c in t)
        reps.setdefault(v, []).append(("和型·顶点", label))

for i in range(4):
    for j in range(i + 1, 4):
        s = tuple(a + b for a, b in zip(T[i], T[j]))
        v = half(s)
        reps.setdefault(v, []).append(("和型·面心", f"({NAMES[i]}+{NAMES[j]})/2"))

for i in range(4):
    for j in range(4):
        if i == j:
            continue
        d = tuple(a - b for a, b in zip(T[i], T[j]))
        v = half(d)
        reps.setdefault(v, []).append(("差型·棱中点", f"({NAMES[i]}-{NAMES[j]})/2"))

log(f"\n表示点总数（含重复计数前）：{sum(len(v) for v in reps.values())}（预期 8+6+12=26）")
multi = {p: labs for p, labs in reps.items() if len(labs) != 1}
missing = [p for p in ALL27 if p != (0, 0, 0) and p not in reps]
extra_at_origin = (0, 0, 0) in reps

s3_ok = (len(reps) == 26) and (not multi) and (not missing) and (not extra_at_origin)
log(f"S3: 26 个非原点点各恰一种表示：不重不漏={not multi and not missing}；"
    f"多重表示的点数={len(multi)}；遗漏点数={len(missing)}；原点被误纳入表示={extra_at_origin}"
    f"  {'PASS' if s3_ok else 'FAIL'}")
if multi:
    for p, labs in multi.items():
        log(f"   ⚠ 多重表示 {p}: {labs}")
if missing:
    log(f"   ⚠ 遗漏点：{missing}")

for p in sorted(reps):
    kind, label = reps[p][0]
    par = "奇" if sum(p) % 2 else "偶"
    log(f"   {p}: {kind} {label}  坐标和{par}")
log(f"   (0, 0, 0): 原点，不参与和/差表示（既非占用也非任一 t_i 组合），坐标和偶")

log(f"\n汇总：S1 {'PASS' if s1_ok else 'FAIL'} · S2 {'PASS' if s2_ok else 'FAIL'} · S3 {'PASS' if s3_ok else 'FAIL'}")

# ---- falsification arm ----
log("\n[证伪臂] 换用不满足'和为0'的四个向量重算覆盖")
T_bad = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]  # 和 != 0，且不是同一分拆出的四个体对角方向
reps_bad = {}
for i, t in enumerate(T_bad):
    for sign in (1, -1):
        v = tuple(sign * c for c in t)
        reps_bad.setdefault(v, []).append(f"vertex")
for i in range(4):
    for j in range(i + 1, 4):
        s = tuple(a + b for a, b in zip(T_bad[i], T_bad[j]))
        v = half(s)
        if v is not None:
            reps_bad.setdefault(v, []).append("facecenter")
for i in range(4):
    for j in range(4):
        if i == j:
            continue
        d = tuple(a - b for a, b in zip(T_bad[i], T_bad[j]))
        v = half(d)
        if v is not None:
            reps_bad.setdefault(v, []).append("edgemid")

multi_bad = {p: labs for p, labs in reps_bad.items() if len(labs) != 1}
covers_26 = (len(reps_bad) == 26) and (not multi_bad)
log(f"   换用 T_bad={T_bad}：覆盖点数 {len(reps_bad)}，有多重表示的点数 {len(multi_bad)}，"
    f"仍然'恰 26 点无重复'：{covers_26}  "
    f"{'FAIL(证伪臂未反应)' if covers_26 else 'PASS(证伪臂应反应=不再是干净覆盖)'}")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
