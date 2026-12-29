"""Q₃ 扫描、收胞对角、王冠切口、W³ 逐份换片的有限复盘。

运行 python -X utf8 -B 脚本/王冠/crown_scan.py
已见手算与旧读数，非盲测。只依赖标准库及 experiment，不读旧输出。
轴和点用掩码 1=100、2=010、4=001。点号、路序、𝔽₈ 多项式编号分列。
作用仅限标号及同一拷贝中的几何核对。c=0 为加法线，c=1 为乘法孪生。
"""
from collections import Counter
from fractions import Fraction
from functools import reduce
from itertools import combinations, pairwise, permutations, product
from operator import xor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Experiment, read_result

V = tuple(range(8))
P = V[1:]
AX = (1, 2, 4)
BASE = (0, 1, 3, 2, 6, 4, 5, 7)
PAIRS = tuple(combinations(V, 2))
EDGES = tuple(pair for pair in PAIRS if xor(*pair) in AX)
FULL = frozenset(V)
EMPTY = frozenset()


def digits(xs):
    return "".join(map(str, xs))


def lab(x):
    return digits(int(bool(x & i)) for i in AX)


def paths(q=(0,)):
    yield q
    for i in AX:
        y = q[-1] ^ i
        if y not in q:
            yield from paths(q+(y,))


def directions(q):
    return {x:sum(i for i in AX if x^i in q[:j]) for j,x in enumerate(q)}


def connected(rest):
    if not rest:
        return True
    seen = {min(rest)}
    while True:
        larger = seen | {x for x in rest if any((x^y).bit_count()==1 for y in seen)}
        if larger == seen:
            return seen == rest
        seen = larger


def cube():
    for pattern in product("01*", repeat=3):
        yield frozenset(x for x in V if all(a=="*" or a==b for a,b in zip(pattern,lab(x))))


def exact(cells):
    # 每个边界像空间按最高位消元。含空面对应 ε。
    bases = [[EMPTY]] + [[c for c in cells if len(c)==n] for n in (1,2,4,8)]
    ranks = [0]
    prev = [0]
    for low,high in pairwise(bases):
        cols = []
        piv = {}
        for c in high:
            hits = [i for i,b in enumerate(low) if b<c]
            if reduce(xor,(prev[i] for i in hits),0):
                return False
            w = sum(1<<i for i in hits)
            cols.append(w)
            while w:
                j = w.bit_length()
                if j not in piv:
                    piv[j] = w
                    break
                w ^= piv[j]
        prev = cols
        ranks.append(len(piv))
    ranks.append(0)
    return all(len(b)==ranks[i]+ranks[i+1] for i,b in enumerate(bases))


def batch(v, q):
    return {c for c in CELLS if v in c and c.issubset(q)}


def replay(x,y,had_face):
    # 只读当前点、下一点和一位。到7时已知它留末。
    if y==7:
        return {c for c in CELLS if 7 in c}
    out = {frozenset([y]),frozenset([x,y])}
    if (y in AX and x!=0) or (y.bit_count()==2 and had_face):
        out.add(frozenset([0 if y in AX else x^y,y]))
        out.add(frozenset([0,x,y,x^y]))
    return out


def convolve(a,b):
    counts = Counter(x^y for x in a for y in b)
    return frozenset(x for x,n in counts.items() if n%2)


def check_scan(e):
    simple = list(paths())
    # 另按位串距离枚举所有长度与终点。
    other = {(0,)+p for k in range(8) for p in permutations(P,k)
             if all(sum(a!=b for a,b in zip(lab(x),lab(y)))==1 for x,y in pairwise((0,)+p))}
    full = [q for q in simple if len(q)==8]
    ext = {q[:j] for q in full for j in range(1,9)}
    clean = {q for q in simple if len(set(directions(q).values()))==len(q)}
    free = {q for q in simple if all(connected(FULL-set(q[:j])) for j in range(1,len(q)+1))}
    e.observe("prefix",len(simple)==len(other)==112 and other==set(simple)
              and len(full)==18 and ext==clean==free and len(ext)==88,
              evidence={"按点数":sorted(Counter(map(len,simple)).items()),"可延":len(ext),
                        "不可延":sorted(digits(p) for p in set(simple)-ext),
                        "判别失配":sorted(digits(q) for q in (ext^clean)|(ext^free))})
    bad = (0,1,3,7,6)
    stages = [bad[:j] for j in range(1,6)]
    steps = [len(batch(q[-1],q)) for q in stages]
    ok = all(exact([c for c in CELLS if c.issubset(q)]) for q in stages)
    e.observe("dead",bad not in ext and ok and steps==[1,2,2,2,2]
              and digits(directions(bad).values())=="01241",
              evidence=[digits(bad),digits(directions(bad).values()),steps,ok,bad in ext])
    failed = []
    signature = Counter()
    square = {EMPTY}
    for x,y in combinations(P,2):
        z = convolve((0,x),(0,y))
        square |= {w^z for w in square}
    for path in full:
        d = directions(path)
        pairs = {x:frozenset([x,x^d[x]]) for x in P}
        signature[digits(v.bit_count() for v in d.values())] += 1
        if set(d.values())!=set(V):
            failed.append([digits(path),"方向重复"])
        for j,x in enumerate(path):
            known = path[:j+1]
            cells = [c for c in CELLS if c.issubset(known)]
            added = {c for c in cells if x in c}
            predicted = {frozenset(x^u for u in V if u&m==u) for m in V if m&d[x]==m}
            diag = reduce(xor,(c for c in added if len(c)>1),EMPTY)
            if added!=predicted or not exact(cells) or diag!=pairs.get(x,EMPTY) or (j and x^d[x] not in known[:-1]):
                failed.append([digits(known),"胞、正合或对角"])
        sums, zero_dir = set(),set()
        for n in range(8):
            for xs in combinations(P,n):
                w = reduce(xor,(pairs[x] for x in xs),EMPTY)
                sums.add(w)
                if not reduce(xor,(d[x] for x in xs),0):
                    zero_dir.add(w)
        if len(sums)!=128 or zero_dir!=square or len(square)!=16 or reduce(xor,pairs.values())!=FULL:
            failed.append([digits(path),"基、平方理想或总和"])
    e.observe("cells",not failed and Counter(map(len,CELLS))=={1:8,2:12,4:6,8:1},
              evidence={"满路前缀次数":8*len(full),"失配":failed,"新增棱序":signature,"平方理想":len(square)})
    opposing = {q for q in full if q[-1]==7}
    predicted = {(0,a,a^b,b,b^c,c,c^a,7):(0,a,b,a^b,c,b^c,c^a,7)
                 for a,b,c in permutations(AX)}
    observed = {q:tuple(directions(q).values()) for q in opposing}
    e.observe("opposite",observed==predicted,evidence={digits(p):digits(d) for p,d in sorted(observed.items())})
    totals,fail,erase = 0,[],[]
    for q in sorted(opposing):
        flag = False
        for j,(x,y) in enumerate(pairwise(q)):
            prev = batch(x,q[:j+1])
            want = batch(y,q[:j+2])
            if replay(x,y,flag)!=want:
                fail.append(digits(q[:j+2]))
            if replay(x,y,False)!=want:
                erase.append(digits(q[:j+2]))
            flag |= any(len(c)==4 for c in prev)
            totals += 1
    e.observe("onebit",totals==42 and not fail and len(erase)==6,
              evidence={"次数":totals,"失配":fail,"抹位失配":erase})
    w = [(0,1,3,2),(0,4,5,1,3,2)]
    old = [batch(2,q) for q in w]
    new = [batch(6,q+(6,)) for q in w]
    both = all(any(q+(6,)==p[:len(q)+1] for p in opposing) for q in w)
    e.observe("forget",both and old[0]==old[1] and new[0]!=new[1],
              evidence=[[digits(q),sorted(digits(sorted(c)) for c in a),sorted(digits(sorted(c)) for c in b)]
                        for q,a,b in zip(w,old,new)])
    base = directions(BASE)
    codes = [digits(sorted((x,x^base[x]))) for x in P]
    e.observe("sample",digits(base.values())=="01234657" and digits(base[x] for x in V)=="01326547"
              and codes=="01 12 13 24 05 26 07".split(),evidence=[digits(BASE),digits(base.values()),codes])
    return opposing


def products(e):
    hist = Counter()
    errors = []
    for n in (2,3):
        for subset in combinations(PAIRS,n):
            ds = [xor(*p) for p in subset]
            z = reduce(convolve,subset)
            zero = len(set(ds))<n or (n==3 and reduce(xor,ds)==0)
            hist[(n,len(z))]+=1
            if len(z)!=(0 if zero else 2**n):
                errors.append(subset)
    e.observe("product",not errors and sum(hist.values())==378+3276,
              evidence={"因子数、支撑大小":sorted(hist.items()),"失配":errors[:3]})
    # 全部四项组合为零即保证任意更多项也为零；重复同一因子由平方为零另核。
    fourth = Counter(len(reduce(convolve,t)) for t in combinations(PAIRS,4))
    squares = Counter(len(convolve(t,t)) for t in PAIRS)
    e.observe("nil",fourth=={0:20475} and squares=={0:28},evidence=[fourth,squares])


CELLS = tuple(cube())


def mul(a,b):
    v = 0
    while b:
        if b&1:
            v ^= a
        b >>= 1
        a <<= 1
        if a&8:
            a ^= 13   # θ³ + θ² + 1
    return v


def field():
    basis = (2,mul(2,2),mul(mul(2,2),mul(2,2)))
    raw = tuple(reduce(xor,(v for i,v in zip(AX,basis) if x&i),0) for x in V)
    F = tuple(raw.index(mul(a,a)) for a in raw)
    m = (0,)+tuple(next(y for y in P if mul(raw[x],raw[y])==1) for x in P)
    t = tuple(7^m[7^x] for x in V)
    lines = {tri for tri in combinations(P,3) if not reduce(xor,tri)}
    # m 与 t 的数组在缺席标号处补0，非 P¹ 上的求逆。
    return raw,F,m,t,lines


def image(p,lines):
    return {tuple(sorted(p[x] for x in tri)) for tri in lines}


def after_flip(q,edge):
    f = [0]*8
    for x,y in EDGES:
        early,late = sorted((x,y),key=q.index)
        f[early if edge==(x,y) else late] |= x^y
    return tuple(f)


def cuts(e,paths,m,t,lines):
    rows = {}
    sol = {}
    for q in sorted(paths):
        candidates = {}
        for edge in EDGES:
            f = after_flip(q,edge)
            if f[0] or set(f)!=set(V):
                continue
            inverse = tuple(f.index(i) for i in V)
            common = len(lines & image(inverse,lines))
            candidates[digits(edge)] = common
            if common==0:
                sol[q] = (edge,f)
        rows[digits(q)] = candidates
    ok = all(list(v.values()).count(0)==1 for v in rows.values())
    ok &= all(p in sol and set(sol[p][0])=={p[1],p[6]} for p in paths)
    baseI = tuple(directions(BASE)[x] for x in V)
    e.observe("flip",ok and image(baseI,lines)&lines=={(1,2,3)}
              and rows[digits(BASE)]=={"15":0,"23":3,"46":3,"57":3},evidence=rows)
    opposite = tuple(7^x for x in reversed(BASE))
    e.observe("partners",sol[BASE]==((1,5),t) and sol[opposite]==((2,6),m)
              and digits(opposite)=="02315467" and image(t,lines)&image(m,lines)=={(1,2,4)},
              evidence=[digits(BASE),digits(t),digits(opposite),digits(m)])
    supports = [frozenset((x,x^t[x])) for x in P]
    dependencies = [digits(group) for k in P for group in combinations(P,k)
                    if not reduce(xor,(supports[x-1] for x in group))]
    codes = [digits(sorted(z)) for z in supports]
    e.observe("relation",dependencies==["124"] and codes=="14 12 13 24 45 26 07".split(),
              evidence=[codes,dependencies])


def comp(p,q):
    return tuple(p[x] for x in q)


def cycle(e,F,m,t,lines):
    def perm(word):
        p = list(V)
        for x,y in pairwise(word+word[:1]):
            p[x] = y
        return tuple(p)
    def edges(p):
        return {tuple(sorted((x,p[x]))) for x in range(1,7)}
    def link(x):
        # 只取同一环面上标号7的链接。另一极由整体取补换位。
        return {tuple(y for y in tri if y!=x) for tri in lines|image(m,lines) if x in tri}
    a = (0,6,5,4,3,2,1,7)
    C = perm(BASE[1:7])
    H = perm((1,5,2,3,4,6))
    other = {tuple(sorted((7^u,7^v))) for u,v in link(7)}
    ok = (edges(C)==edges(m)|edges(t) and edges(H)==edges(t)|edges(a)==link(7)
          and edges(a)|edges(m)==edges(perm((1,6,2,5,4,3)))==other)
    ok &= comp(C,C)==comp(H,H)==F and comp(C,F)==a and comp(H,F)==m
    e.observe("cycles",ok,evidence={name:digits(p[1:7]) for name,p in
              (("C",C),("H",H),("F",F),("a",a),("m",m),("t",t))})
    return H


def loc(s,x):
    bits = tuple(map(int,lab(x)))
    k = 1 if x.bit_count()==2 else 2
    return tuple(a*(1-k*b) for a,b in zip(s,bits))


def dilate(s,p):
    return tuple(i-2*j for i,j in zip(s,p))


def norm2(x,y):
    return sum((a-b)**2 for a,b in zip(x,y))


def area2(points):
    a,b,c = points
    u = [x-y for x,y in zip(a,c)]
    v = [x-y for x,y in zip(b,c)]
    return Fraction(sum((u[i]*v[j]-v[i]*u[j])**2 for i,j in combinations(range(3),2)),4)


def geometry(e,F,lines,twin):
    codes = []
    coords = {}
    for b in V:
        s = tuple(1-2*int(i) for i in lab(b))
        pts = tuple(loc(s,x) for x in V)
        coords[lab(b)] = pts
        def turn(p):
            return tuple(s[i]*s[i-1]*p[i-1] for i in range(3))
        equiv = all(turn(p)==pts[F[x]] for x,p in enumerate(pts))
        for c,color in enumerate((lines,twin)):
            fixed = [tri for tri in color if {turn(pts[x]) for x in tri}=={pts[x] for x in tri}]
            tri, = fixed
            vertices = [pts[x] for x in tri]
            g = tuple(Fraction(sum(row),3) for row in zip(*vertices))
            rs = {norm2(p,g) for p in vertices}
            area = area2(vertices)
            read = digits(int(z<0) for z in g)+str(int(min(rs)>1))
            key = lab(b)+str(c)
            codes.append(read)
            ok = equiv and digits(tri)==("356","124")[c] and tuple(3*v for v in g)==s
            e.observe("centre",ok and rs=={Fraction((2,8)[c],3)} and area==(Fraction(3,4),12)[c]
                      and read==key,key=key,evidence=[digits(tri),list(map(str,g)),str(min(rs)),str(area),read])
        orbit = [(0,0,0)]
        for _ in range(3):
            orbit.append(dilate(s,orbit[-1]))
        mapped = [dilate(s,p) for p in pts]
        inside = {x:pts.index(p) for x,p in enumerate(mapped) if p in pts}
        outside = [x for x,p in enumerate(mapped) if max(map(abs,p))>1]
        faces = {frozenset(mapped[x] for x in tri) for tri in lines}
        target = {frozenset(pts[x] for x in tri) for tri in twin}
        e.observe("scale",orbit[1:]==[pts[0],pts[7],tuple(3*i for i in s)] and len(faces&target)==1
                  and inside=={0:7,3:4,5:2,6:1} and outside==[1,2,4,7],
                  key=lab(b),evidence=[orbit,inside,outside,len(faces&target)])
    e.observe("labels",len(set(codes))==16,evidence=sorted(codes))
    return coords


def period(e,F,m,H,lines,twin,coords):
    swaps = []
    count = aut = 0
    for seq in permutations(P):
        p = (0,)+seq
        count += 1
        a,b = image(p,lines),image(p,twin)
        aut += (a|b==lines|twin)
        if (a,b)==(twin,lines):
            swaps.append(p)
    pin = [p for p in swaps if p[7]==7]
    match = [p for p in pin if all(p[x]==7^x for x in (3,5,6))]
    inv = [p for p in pin if comp(p,p)==V]
    e.observe("swap",count==5040 and aut==42 and len(swaps)==21 and inv==[m] and match==[H]
              and set(pin)=={m,comp(m,F),comp(m,comp(F,F))},
              evidence=[count,aut,len(swaps),[digits(p[1:]) for p in pin]])
    powers = [V]
    for _ in range(6):
        powers.append(comp(H,powers[-1]))
    e.observe("same",powers[1:].index(V)==5,evidence=[digits(p[1:]) for p in powers])
    rev = tuple(H.index(j) for j in V)
    def step(c,x):
        return 1-c,(H,rev)[c][x]
    errors = []
    rigid = []
    for k,pts in coords.items():
        for c,x in product((0,1),P):
            a,y = step(c,x)
            if a==c or step(a,y)!=(c,x) or (x==7 and y!=7):
                errors.append([k,c,x])
        rigid.append(sum(all(norm2(pts[x],pts[y])==norm2(pts[p[x]],pts[p[y]])
                             for x,y in combinations(P,2)) for p in swaps))
    e.observe("phase",not errors and image(rev,twin)==lines and len(coords)==8,
              evidence={"输入":len(coords)*14,"失配":errors})
    e.observe("rigid",any(rigid),evidence=rigid)
    u,v = coords["000"],coords["011"]
    aa,bb = {u[p[7]] for p in pin},{v[p[1]] for p in pin}
    e.observe("glue",u[7]!=v[1] or bool(aa&bb),evidence=[u[7],v[1],sorted(aa),sorted(bb)])


def main():
    with Experiment(__file__,goal="逐点收胞到两片换色，区分路序、点号、方向与共享位置",
                    scope="Q₃ 起点0全部简单路、八份正规基刚性坐标和7!标号置换",
                    method="双枚举路径，模二消元与卷积，逐棱变异，有限域运算，精确有理坐标与反查") as e:
        e.register("prefix","112路中88路可延，等价于I不重及每步余点连通或空")
        e.register("dead","01376 逐步正合且每步只增一棱（首点除外），I 为 01241，不可遍访")
        e.register("cells","满路144次前缀的新增胞、正合、顶点和、七项基、方向商与总和")
        e.register("opposite","六种轴序给出对径六路及其方向集")
        e.register("onebit","42次转移用一位逐胞重放，抹位后六例不同")
        e.register("forget","两条对径满路的指定前缀同上一批、同下一点，所需下一批不同")
        e.register("sample","基准的方向双序和七对")
        e.register("product","28点对全二、三重组合乘积的重数由方向相关性分开")
        e.register("nil","28个点对各自平方与全部不同四对的乘积均为零")
        e.register("flip","6×12 单棱翻向各唯一补闭成零共线伙伴")
        e.register("partners","基准补闭取t，倒序取补后取m，恰共124")
        e.register("relation","改向后仅124三项形成非空零和")
        e.register("cycles","三种六圈，C与H平方同为F，半转不同")
        e.register("field","正规基、七线与孪生互不重面，均为三元系")
        e.register("centre","两色唯一不变面、重心、半径平方、面积平方及反读",keys=[lab(b)+str(c) for b,c in product(V,(0,1))])
        e.register("scale","八标号放缩与观察原点轨迹，七面中仅一面命中",keys=list(map(lab,V)))
        e.register("labels","标记面可区分16份地址")
        e.register("swap","5040个标号筛固定7换色、对合与三点配对条件")
        e.register("same","H不断重用首次六步逐点归")
        e.register("phase","逐份按色换片112个输入均两步归")
        e.register("rigid","存在保全21条棱长的换色",expect=False)
        e.register("glue","000的7与011的1能在逐份固定7换色后保持同位",expect=False)
        opposing = check_scan(e)
        products(e)
        raw,F,m,t,lines = field()
        twin = image(m,lines)
        def sts(L):
            return sorted(q for tri in L for q in combinations(tri,2))==list(combinations(P,2))
        e.observe("field",set(raw)==set(V) and raw[7]==1 and not (lines&twin) and sts(lines) and sts(twin),
                  evidence=[raw,sorted(map(digits,lines)),sorted(map(digits,twin))])
        cuts(e,opposing,m,t,lines)
        H = cycle(e,F,m,t,lines)
        coords = geometry(e,F,lines,twin)
        period(e,F,m,H,lines,twin,coords)
    result = read_result(e.path,run_id=e.run_id,sha256=e.sha256)
    print("回读",result["summary"])
    return e.exit_code


if __name__=="__main__":
    raise SystemExit(main())
