"""
does_pinning_the_rotations_free_the_orientation.py

算什么：W³ 8 份之并 K 上 −I 为唯一自由的循环对称（`does_the_quotient_record_one_digit_of_the_group.py`）。本脚本问其
        前提链：(A) 全部 720 个合角度锁的换标号 φ（`W³ ⟦锚:判死的真分母是720⟧`）下，原点是否被占、−I 是否为对称、
        是否自由（无棱 {v,−v} 穿原点）；(B) 恒等 φ 下 14 顶点在 T_h 中的轨道与稳定子（稳定子是否含转动、含 −I）；
        (C) 「合法」φ（每份拷贝面集在自身体对角 C₃ 下不变，即正规基相容，W³ G2 判据）与 −I 自由的关系。
辖域：面集 FANO ∪ 乘法孪生，位置 loc_B(b, φ(x))；带号坐标置换；全量 720。探索件（看过恒等 φ 读数后写），
      无预注册；(C) 的「合法 ⟹ 自由」为观察，机制未证。
读数（首跑）：(A) 原点被占 0/720 · −I 为对称 720/720 · 自由 288/720 · (B) 角点 8 轨道 8 Stab 3、轴点 6 轨道 6 Stab 4，
  Stab 含 −I 0/14 · (C) 合法 36 全自由 · 不合法 684 中自由 252。
  (D) 机制（读 (A)–(C) 后推出、运行前写预言）：−I 自由 ⟺ φ(000) ∈ {000, 111}，即缺席点落在本拷贝体对角上（720/720；
  计数 720·2/5 ＝ 288）；合法 ⟹ 缺席点为本拷贝 C₃ 不动点 ⟹ 在对角上（720/720）。证明：一拷贝内对径位置 ⟺ 两角位标号
  互补，角位标号 {000,100,010,001,111} 中唯一互补对为 000/111；K₇ 环面任二点有棱；C₃ 固定对角两端、轮换余三角。
"""
import runpy, itertools, io, math
from collections import Counter
m = runpy.run_path("D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/does_the_quotient_record_one_digit_of_the_group.py", run_name="lib")
src = io.open(m["SRC"], encoding="utf-8").read(); ns = {"itertools": itertools, "Counter": Counter}
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
exec(compile(src[src.index("def f8mul("):src.index(MARK)], m["SRC"], "exec"), ns)
loc_B, f8inv, FANO, lab = ns["loc_B"], ns["f8inv"], ns["FANO"], ns["lab"]
TWIN = {frozenset(f8inv(x) for x in L) for L in FANO}
act = m["act"]
NEG = ((0,1,2),(-1,-1,-1))
wt = lambda x: sum(lab[x])
mids = [x for x in range(1,8) if wt(x)==2]; others = [x for x in range(8) if wt(x)!=2]
# (A) 720 个合角度锁的 φ：K_φ 是否 −I 不变、−I 是否自由
res = Counter()
for pm in itertools.permutations(mids):
    for po in itertools.permutations(others):
        phi = dict(zip(mids, pm)); phi.update(zip(others, po))
        faces = set()
        for b in range(8):
            for L in FANO | TWIN:
                f = frozenset(loc_B(b, phi[x])[1:] for x in L)
                if len(f)==3: faces.add(f)
        inv = {frozenset(act(NEG,v) for v in f) for f in faces} == faces
        edges = {frozenset(e) for f in faces for e in itertools.combinations(f,2)}
        anti = sum(1 for e in edges if len(e)==2 and tuple(-c for c in next(iter(e))) in e)
        V = {v for f in faces for v in f}
        res[(len(V), (0,0,0) in V, inv, anti==0)] += 1
print("720 φ: (顶点数, 原点被占, −I 为对称, −I 自由) →", dict(res))
# (B) 恒等 φ 的 K：顶点在 T_h 下的轨道与稳定子
faces = {frozenset(loc_B(b,x)[1:] for x in L) for b in range(8) for L in FANO|TWIN}
faces = {f for f in faces if len(f)==3}
FT = {tuple(sorted(f)) for f in faces}
G = [(p,s) for p in itertools.permutations(range(3)) for s in itertools.product((1,-1),repeat=3)
     if {tuple(sorted(act((p,s),v) for v in f)) for f in FT}==FT]
V = sorted({v for f in faces for v in f})
E = ((0,1,2),(1,1,1))
rows = Counter()
for v in V:
    st = [g for g in G if act(g,v)==v]
    orb = {act(g,v) for g in G}
    rows[(sum(c*c for c in v), len(orb), len(st), NEG in st, sum(1 for g in st if g!=E))] += 1
print("顶点 (r², 轨道, |Stab|, Stab∋−I, 非单位稳定元数) →", dict(rows))
print("一般位置点 (1,2,3)·小 的轨道:", len({act(g,(1,2,5)) for g in G}), "· |G|", len(G))
print("命名一个点的位数 log2(轨道): 角点", round(math.log2(8),3), "· 轴点", round(math.log2(6),3), "· 一般", round(math.log2(24),3))
# (C) 合法性：每份拷贝面集在自身体对角 C₃ 下不变（正规基相容，W³ G2）
def diagC3(b):
    d = loc_B(b, next(x for x in range(8) if lab[x]==(0,0,0)))[1:]  # 该拷贝 (000) 所在角，取其轴
    # 绕 d 的 3 次转动：带号置换中阶 3 且固定 d 者
    for g in itertools.product(itertools.permutations(range(3)), itertools.product((1,-1),repeat=3)):
        if act(g,d)==d and g!=E:
            x, n = g, 1
            y = g
            while y != E:
                y = m["compose"](g, y); n += 1
            if n==3: return g
res2 = Counter()
for pm in itertools.permutations(mids):
    for po in itertools.permutations(others):
        phi = dict(zip(mids, pm)); phi.update(zip(others, po))
        legal = True
        faces = set()
        for b in range(8):
            Fb = {frozenset(loc_B(b, phi[x])[1:] for x in L) for L in FANO|TWIN}
            g = diagC3(b)
            legal &= {frozenset(act(g,v) for v in f) for f in Fb} == Fb
            faces |= {f for f in Fb if len(f)==3}
        edges = {frozenset(e) for f in faces for e in itertools.combinations(f,2)}
        anti = sum(1 for e in edges if tuple(-c for c in next(iter(e))) in e)
        res2[(legal, anti==0)] += 1
print("720 φ: (合法·C₃ 相容, −I 自由) →", dict(res2))
# (D) 机制核对（(A)–(C) 读数后推出，运行前写预言）：−I 自由 ⟺ φ(000) ∈ {000, 111}（缺席点落在本拷贝体对角上）；
#     合法 ⟹ φ(000) ∈ {000, 111}。预言：两条 720/720 无例外。
Z0 = next(x for x in range(8) if lab[x]==(0,0,0)); Z7 = next(x for x in range(8) if lab[x]==(1,1,1))
chk = Counter()
for pm in itertools.permutations(mids):
    for po in itertools.permutations(others):
        phi = dict(zip(mids, pm)); phi.update(zip(others, po))
        legal = True; faces = set()
        for b in range(8):
            Fb = {frozenset(loc_B(b, phi[x])[1:] for x in L) for L in FANO|TWIN}
            g = diagC3(b)
            legal &= {frozenset(act(g,v) for v in f) for f in Fb} == Fb
            faces |= {f for f in Fb if len(f)==3}
        edges = {frozenset(e) for f in faces for e in itertools.combinations(f,2)}
        free = not any(tuple(-c for c in next(iter(e))) in e for e in edges)
        ondiag = phi[Z0] in (Z0, Z7)
        chk[("自由⟺缺席点在对角", free == ondiag)] += 1
        chk[("合法⟹缺席点在对角", (not legal) or ondiag)] += 1
print("(D)", dict(chk))
