"""对旧底 T₇ 穷举实际三新顶闭边。运行 python -X utf8 -B fill_rules.py。
非盲。全部面字 16384 个。预报只补恰三新顶者逐单形等于最小下闭包。
放宽为同一骨架上所有四维候选，恰每个三邻全异的面增加一个独立 H4。
负对照单面翻动。全零起动一旧棱全过，动两异棱恰 42/210 失败。
若从维一开始所有缺面都补，预测恒为满联四骨架，H4 有 14 维。
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from experiment import Experiment

p, q, r = 128, 256, 512
new = p | q | r
F = [sum(1<<((i+k)%7) for i in f) for f in ((0,1,3),(0,2,3)) for k in range(7)]
E = [(1<<i)|(1<<j) for i,j in combinations(range(7),2)]
pairs = {a:sum(1<<i for i,f in enumerate(F) if a&f==a) for a in E}
around = [sum(1<<j for j,g in enumerate(F) if (g&f).bit_count()==2) for f in F]
assert all(t.bit_count()==3 for t in around)


def bits(x):
    while x:
        i=x & -x
        yield i
        x^=i


def close(f):
    c=1
    a=f
    while a:
        c |= 1 << a
        a = (a-1)&f
    return c


dn=[close(f) for f in range(1024)]
edge=[sum(1<<(f^i) for i in bits(f)) for f in range(1024)]
cand = [s for s in range(1024) if 2<=s.bit_count()<=5
        and any((s&127)&~f==0 for f in F)]
all4 = [s for s in cand if s.bit_count()==5]
three = [s for s in cand if s&new==new]
fixed = [dn[f|q|r] for f in F]
choices = [(dn[f|p|r],dn[f|p|q]) for f in F]


def fill(x, group):
    for s in group:  # 先按顶点数排序，等维内互不依赖
        if edge[s] & x == edge[s]:
            x |= 1<<s
    return x


def defects(x):
    # 全体增广边界消元，按重数给出非零约化同调维数及次数。
    ranks = [0]*7
    counts = [0]*6
    basis = {}
    for b in bits(x):
        t = b.bit_length()-1
        n = t.bit_count()
        counts[n] += 1
        col = edge[t]
        while col:
            i = col.bit_length()
            if i not in basis:
                basis[i]=col
                ranks[n]+=1
                break
            col ^= basis[i]
    return [counts[n]-ranks[n]-ranks[n+1] for n in range(6)]


def inspect(e):
    sort = lambda cells: sorted(cells, key=int.bit_count)
    seed = 0
    for u in fixed:
        seed |= u
    expected_all = fill(1 | sum(1 << (1<<i) for i in range(10)), sort(cand))
    e.observe("all", len(all4)==63 and defects(expected_all)==[0]*5+[14],
              evidence={"满联四单形":len(all4),"约化维数自负一次":defects(expected_all)})
    hist=[Counter(),Counter()]
    errors = {"restricted":[], "wide":[], "lower":[]}
    extras=[]
    for z in range(16384):
        start = seed
        for i,opts in enumerate(choices):
            start |= opts[(z>>i)&1]
        restricted = fill(start,sort(three))
        target = start
        for a,pair in pairs.items():
            if (z&pair).bit_count()==1:
                target |= dn[a|new]
        if restricted!=target or any(defects(restricted)):
            errors["restricted"].append(z)
        wide = fill(restricted,all4)
        isolated = [i for i,t in enumerate(around)
                    if (z&t).bit_count()==3*(1-((z>>i)&1))]
        predicted = sum(1 << (F[i] | p | (r if z>>i&1 else q)) for i in isolated)
        if (wide^restricted)!=predicted or defects(wide)!=[0]*5+[len(isolated)]:
            errors["wide"].append(z)
        extras.append((wide^restricted).bit_count())
        hist[z.bit_count()%2][extras[-1]]+=1
        if fill(start,sort(cand))!=expected_all:
            errors["lower"].append(z)
    for key,miss in errors.items():
        e.observe(key,not miss,evidence={"错误数":len(miss),"首例":miss[:1],
                  "偶字H4分布":dict(sorted(hist[0].items())), "奇字H4分布":dict(sorted(hist[1].items()))})
    e.observe("single_face", not extras[1], evidence={"翻面":"013","额外四胞":extras[1]})
    single = Counter(extras[pairs[a]] for a in E)
    double = Counter(extras[pairs[a]^pairs[b]] for a,b in combinations(E,2))
    w = pairs[3]^pairs[9]  # 01、03
    labels = lambda y: "".join(str(j.bit_length()-1) for j in bits(y))
    e.observe("single_edge",single=={0:21},evidence=dict(single))
    e.observe("double_edge", double=={0:168,2:42} and extras[w]==2,
              evidence={"双源H4分布":dict(double),"01和03所翻":[labels(F[i]) for i in range(14) if w>>i&1],
                        "该例H4":extras[w]})
    e.observe("extreme",extras[0]==0 and extras[127]==extras[16256]==14,
              evidence={"常字":extras[0],"A":extras[127],"B":extras[16256]})


def main():
    with Experiment(__file__,goal="核三新顶闭边的最小性与误添四圈",
                    scope="固定T，三顶两支14位全字，单棱与双棱",
                    method="直接检查每个候选的真边界，另按旧网算换色，增广模二边界消元") as e:
        e.register("all","满联四骨架63个四单形，恰14个四维类")
        e.register("restricted","只补含三新顶者逐字得最小下闭包且正合")
        e.register("wide","放宽同骨架四维候选后误添者恰三邻全异，独立且只留四维类")
        e.register("lower","连低维也一律添总得满联四骨架")
        e.register("single_face","翻一面放宽仍正合",expect=False)
        e.register("single_edge","单源均无误添")
        e.register("double_edge","双源有42种误添两胞，其余168种无误添")
        e.register("extreme","常字不添，棋盘色误添14个")
        inspect(e)
    return e.exit_code


if __name__=="__main__":
    raise SystemExit(main())
