"""三层实腿登记与旧棱操作。运行 python -X utf8 -B leg_trace.py。
先由两邻面及共同邻点拼各条实圈，后验四圈公式。预报 21 个八圈闭合，
rank L=14，L 配 K 为20，配 D^t 为21。单侧三秩预报为11、17、18。
给定 z 第一批八条恰当选出的腿应足够；单侧不够。反预测
仅凭边差或仅凭面字即可生成实腿。枚举全部操作字与部分接收组。
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiment import Experiment

V = range(7)
Q = (1, 2, 4)
E = [(p, (p+d)%7) for p in V for d in Q]
F = [frozenset((v+j)%7 for v in tri) for j in V for tri in ((0,1,3),(0,2,3))]
sides = [1, -1]
legs = [(side, y, x) for side in sides for y in V for x in V if side*(y-x)%7 in Q]


def rows(cols, n):
    return [sum(((x>>i)&1)<<j for j,x in enumerate(cols)) for i in range(n)]


def rank(vecs):
    piv = {}
    for w in vecs:
        while w:
            i = w.bit_length()
            if i not in piv:
                piv[i] = w
                break
            w ^= piv[i]
    return len(piv)


def legname(i):
    s,y,x = legs[i]
    return ("上" if s==1 else "下")+str(y)+"-"+str(x)


def bits(x):
    while x:
        t = x & -x
        yield t.bit_length()-1
        x ^= t


def add(side, a, b):
    y, = [v for v in V if (side,v,a) in legs and (side,v,b) in legs]
    return y


def trace(p,q):
    # 先由实际面集找对边，选大号先走，选反向不改变模二腿字。
    x,y = sorted([next(iter(face-{p,q})) for face in F if {p,q}<=face],reverse=True)
    seq = [(0,p),(1,add(1,p,x)),(0,x),(-1,add(-1,x,q)),(0,q),
           (-1,add(-1,q,y)),(0,y),(1,add(1,y,p)),(0,p)]
    visit = 0
    pos = [0,0,0]
    for (h,a),(k,b) in zip(seq,seq[1:]):
        visit ^= 1 << legs.index((k,b,a) if h==0 else (h,a,b))
        sign = k-h
        pos[Q.index(((b-a)*sign)%7)] += sign
    return seq,visit,pos


def square(p,q):
    return sum(1<<legs.index((s,add(s,p,q),x)) for s in sides for x in (p,q))


def sample(P,L,order):
    current = P[:]
    keep = []
    for i in order:
        if rank(current+[L[i]]) > rank(current):
            current.append(L[i])
            keep.append(i)
    return keep


def mask_value(r, w):
    return sum(((v&w).bit_count()%2)<<i for i,v in enumerate(r))


def solve(e):
    seq, leg_cols, disp = zip(*(trace(*edge) for edge in E))
    e.observe("path", all(len(set(s))==8 and v.bit_count()==8 and t==[0,0,0]
              for s,v,t in zip(seq,leg_cols,disp)) and [u for _,u in seq[0]]==[0,2,5,4,1,6,3,4,0],
              evidence={"01":seq[0],"各净位移":dict(Counter(map(str,disp))),"列数":len(E)})
    # 下面另算因式分解，不用它构造 L。
    sq = [square(*edge) for edge in E]
    miss = []
    for j,(p,q) in enumerate(E):
        d=(q-p)%7
        m=[E.index(((p+r*d)%7,(p+(r+4)*d)%7)) for r in (3,1)]
        if leg_cols[j] != sq[j]^sq[m[0]]^sq[m[1]]:
            miss.append(j)
    e.observe("square", not miss and rank(sq)==20, evidence={"不符列":miss,"四圈秩":rank(sq)})
    # P = D^t。按原面成员给 D，用每个源面字求边界，不再调用 trace。
    P = [sum(1<<j for j,edge in enumerate(E) if set(edge)<=face) for face in F]
    D = rows(P,21)
    K = [mask_value(P,0)]*21
    for i,dual in enumerate(D):
        K[i] = mask_value(D,dual)
    L = rows(leg_cols,42)
    measured = {}
    for tag, mat in [("上",L[:21]), ("下",L[21:]), ("全",L)]:
        measured[tag] = [rank(mat),rank(K+mat),rank(P+mat)]
    e.observe("ranks", measured=={"上":[11,17,18],"下":[11,17,18],"全":[14,20,21]}
              and rank(P)==13 and rank(K)==12, evidence={"L KL PL":measured,"P K":[rank(P),rank(K)]})
    star = sum(1<<i for i,edge in enumerate(E) if 0 in edge)
    e.observe("late", mask_value(L,star)==0, evidence={"绕0六棱":star,
              "P":mask_value(P,star),"K":mask_value(K,star),
              "L":[legname(i) for i in bits(mask_value(L,star))]})
    m = (1<<21)-1
    assert mask_value(K,m)==mask_value(L,m)==0 and mask_value(P,m)==(1<<14)-1
    # 检查所有操作字的核及给定 P 时的擦除距离。
    s = p = k = r = 0
    cap = Counter()
    dist = Counter()
    shortest = None
    for t in range(1<<21):
        if t:
            i = (t&-t).bit_length()-1
            s ^= 1<<i
            p ^= D[i]
            k ^= K[i]
            r ^= leg_cols[i]
        if not r:
            cap["L"] += 1
            if not k:
                cap["K,L"] += 1
            if not p:
                cap["P,L"] += 1
        if not p and s:
            dist[r.bit_count()] += 1
            if shortest is None or r.bit_count()<shortest[0]:
                shortest=(r.bit_count(),s,r)
    e.observe("kernels", cap=={"L":128,"K,L":2,"P,L":1} and sum(dist.values())==255,
              evidence={"各核大小":cap, "给定P的非零码字重数":dict(sorted(dist.items())),
                        "最短失分操作":[E[i] for i in bits(shortest[1])],
                        "擦除":[legname(i) for i in bits(shortest[2])]})
    examples = []
    for order in (list(range(42)), [v for i in range(21) for v in (i,i+21)], list(range(41,-1,-1))):
        chosen = sample(P,L,order)
        examples.append({"上":sum(j<21 for j in chosen), "腿":[legname(j) for j in chosen],
                         "配P":rank(P+[L[j] for j in chosen]), "配K":rank(K+[L[j] for j in chosen])})
    e.observe("samples", all(item["配P"]==21 and item["配K"]==20 and len(item["腿"])==8
              for item in examples), evidence=examples)
    # 以中转点为组收三条腿，枚举所有位置子集。探索实际达标的最少位置数。
    bundles = []
    for n in range(15):
        sufficient = []
        for group in combinations(range(14),n):
            rr = [i for g in group for i in range(3*g,3*g+3)]
            if rank(P+[L[i] for i in rr])==21:
                sufficient.append(group)
        bundles.append([n,len(sufficient)])
        if sufficient:
            break
    e.note("按整组中转点的最小见证",evidence={"每组数的充分组数":bundles,
           "首例":[legname(3*g).split("-")[0] for g in sufficient[0]],
           "首例保留八条":[legname(i) for i in sample(P,L,[3*g+j for g in sufficient[0] for j in range(3)])]})
    e.note("全部实腿的重复行与零行检查",
           evidence={"唯一实腿行":len(set(L)),"零行":L.count(0),"行重":dict(Counter(x.bit_count() for x in L))})


def main():
    with Experiment(__file__, goal="三层同址实腿能否恢复棱字",
                    scope="T₇ 21 条旧棱，分上下中三层，42 腿，全部模二操作字",
                    method="逐源先走真实中转，另核三份方圈之和，模二列消元和 Gray 码全验") as e:
        e.register("path", "21条都是不重腿的八圈，提升到格上也闭合")
        e.register("square", "每列与三个方圈的和一致，方圈秩20")
        e.register("ranks", "整份三秩为14、20、21，单侧各11、17、18")
        e.register("late", "实腿可从面字或边差事后恢复，绕0的六棱读零", expect=False)
        e.register("kernels", "全部操作字逐一算三种核，大小为128、2、1")
        e.register("samples", "按三种顺序选八腿即够")
        solve(e)
    return e.exit_code


if __name__=="__main__":
    raise SystemExit(main())
