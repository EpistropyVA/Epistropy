"""轮读脉冲的真实提升。已知预期，非盲。
P 每个源按真实三角网取两侧。由虚边两实步独立生成中转，16 支中预测
  9 个简单圈，内有 2 个模二齐、3 个七号齐、1 个双齐。二手互换上下必翻。
R 固定一接收棱时，上、下各有两种输入。出自同一平行方向者分别有上下。
  共端位足。广播同一位不足，另给三色相位可解；另求模二、七号的广播最小值。
B 所有同中心相邻输入按夹角分类。共一三角的两脉冲共用接收边但走向不同，
  逐边投到模二后该项消失。相邻两源的全程实棱异或与共点计数实记。
W 单脉冲不带时序，仅留实棱集合不能判去回，顺逆同读。固定沿有向边的一次
  相邻号读数，检验能否定出位置。无全宇宙时序假设。
"""
from collections import defaultdict,Counter
from itertools import combinations,product
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from experiment import Experiment
O=(0,0,0)
E=((1,0,0),(0,1,0),(0,0,1))
def plus(a,b):return tuple(x+y for x,y in zip(a,b))
def diff(a,b):return tuple(x-y for x,y in zip(a,b))
def norm(v):return sum(t*t for t in v)
def bit(p):return sum((x%2)<<i for i,x in enumerate(p))
def psi(p,hand=1):return (p[0]+(2 if hand==1 else 4)*p[1]+(4 if hand==1 else 2)*p[2])%7
def tri(p):return (p[1]+2*p[2])%3
def ax(p):return {plus(p,e) for e in E}|{diff(p,e) for e in E}
def horizontal(p):
    return {diff(plus(p,e),f) for e in E for f in E if e!=f}
def edge(p,q):return tuple(sorted((p,q)))
def around(source):
    p,q=source
    return {edge(a,b) for a in source for b in horizontal(p)&horizontal(q)}
def fac(e,f):
    v,=set(e)&set(f)
    return v
def route(side,hand=1):
    a,b=side
    return (a,b) if (psi(b,hand)-psi(a,hand))%7 in (1,2,4) else (b,a)
def midpoint(e,up):
    p,q=e
    return next(v for v in ax(p)&ax(q) if (sum(v)>sum(p))==up)
def code(source,hand=1):
    p,q=route(source,hand)
    return {e:fac(e,source)==p for e in around(source)}
def path_edges(P):return {edge(x,y) for x,y in zip(P,P[1:]+P[:1])}
def address(P):return ''.join(str(bit(v)) for v in P)
def walk(source,hand=1):
    a,b=route(source,hand)
    base={*source}
    c,d=sorted(horizontal(a)&horizontal(b),key=lambda p:bit(p))
    corners=[a,d,b,c]
    edges=[edge(v,w) for v,w in zip(corners,corners[1:]+corners[:1])]
    choices=[sorted(ax(v)&ax(w)) for v,w in edges]
    flags=Counter()
    winners=[]
    simple=[]
    for pts in product(*choices):
        P=[v for pair in zip(corners,pts) for v in pair]
        f=len(set(P))==8,len(set(map(bit,P)))==8,len({psi(p,hand) for p in P})==7
        flags[f]+=1
        if f[0]:simple.append(P)
        if all(f):
            winners.append((P,{e:sum(p)>sum(a) for e,p in zip(edges,pts)}))
    stat=[sum(flags.values())]+[sum(k for f,k in flags.items() if f[0] and f[i]) for i in range(3)]+[len(winners)]
    return stat,winners,simple,flags
def family(s):
    # 两端标签均已知时的接收关系。
    fs=list(around(s))
    return {a:b for a,b in combinations(fs,2) if fac(a,s)!=fac(b,s)}
def colorid(e,g):
    return tuple(sorted(map(g,e)))
def tag(src):
    r,={0,1,2}-set(map(tri,src))
    return r
def channels(r,g):
    f=sorted(around(r))
    return [(colorid(a,g),colorid(b,g)) for a,b in combinations(f,2) if fac(a,r)!=fac(b,r)]
def chromatic(conflicts):
    nb=defaultdict(set)
    for a,b in conflicts:
        if a==b:return -1,[]
        nb[a].add(b)
        nb[b].add(a)
    known={}
    def solve(k):
        if len(known)==len(nb):return True
        v=max((p for p in nb if p not in known),
              key=lambda p:(len({known[y] for y in nb[p] if y in known}),len(nb[p]),p))
        avoid={known[y] for y in nb[v] if y in known}
        for x in range(min(k,max(known.values(),default=-1)+2)):
            if x not in avoid:
                known[v]=x
                if solve(k):return True
                del known[v]
        return False
    for k in range(1,len(nb)+1):
        if solve(k):
            assert all(known[x]!=known[y] for x,y in conflicts)
            return k,sorted(known.items())
def star_report(r):
    C=code(r)
    sources=sorted(around(r))
    values=[(address(list(f)),code(f)[r],fac(f,r)==route(r)[1]) for f in sources]
    dirs=defaultdict(set)
    for f in sources:dirs[diff(*f)].add(code(f)[r])
    return all(b==c for a,b,c in values) and len(dirs)==2 and all(len(t)==2 for t in dirs.values()),values
def loop(f):
    c=code(f)
    return {edge(v,midpoint(e,up)) for e,up in c.items() for v in e}
def batch(s):
    signatures=Counter()
    for p in s:
        for q in horizontal(p)-set(s):
            t=edge(p,q)
            dot=sum(a*b for a,b in zip(diff(next(iter(set(s)-{p})),p),diff(q,p)))
            l,k=code(s),code(t)
            shared=set(l)&set(k)
            opposite=sum(l[e]!=k[e] for e in shared)
            used,other=loop(s),loop(t)
            pts={v for e in used for v in e}&{v for e in other for v in e}
            signatures[dot,len(shared),opposite,len(used&other),len(pts),len(used^other)]+=1
    return signatures

def run():
    anchors=[edge(E[i],E[(i+1)%3]) for i in range(3)]
    source=anchors[0]
    with Experiment(__file__,goal='正负两手的 K 首圈实提升和固定收听规则，非盲',
        scope='同层格点，三个正轴对，模二及七址；广播约束另计模三和模七周期',
        method='真实共同邻点生成四圈和两步路径，逐支取剩余实点和两种地址。冲突染色精确求解') as e:
        e.register('P','走法、双齐、上下面向及校准',keys=list(range(3)))
        e.register('R','固定上/下或仅看源平行类不够，共端一位充分',keys=list(range(3)))
        e.register('B','共享三角形时两源反号，不能在共享接收棱上共用一次提升')
        e.register('C','真三色传递可判共端；模二商和七址商的各自消息数独立记录')
        e.register('W','一处静态实棱周界可辨去回',expect=False)
        e.register('Z','所有完整层的手性与翻向规则，共 196×3 个接收位置')
        for i,s in enumerate(anchors):
            a,win,simple,f=walk(s)
            b,neg,_,_=walk(s,-1)
            P,c=win[0];Q,d=neg[0]
            ok=(a==b==[16,9,2,3,1] and code(s)==c and code(s,-1)==d
                and all(c[r]!=d[r] for r in c) and (i or address(P)=='13762045'))
            e.observe('P',bool(ok),key=i,evidence={'flags':sorted(f.items()),'positive':P,'negative':Q,
               'path':address(P),'simple':[address(t) for t in simple]})
            ok,z=star_report(s)
            e.observe('R',ok,key=i,evidence={'receiver':address(s),'demands':z})
        b=batch(source)
        e.observe('B',sum(n for k,n in b.items() if k[:3]==(1,1,1))==4,
                 evidence={'dot_shared_conflicts_real_edges_vertices_xor':sorted(b.items())})
        reports={}
        for name,mod,func in [('mod2',2,bit),('mod7',7,psi),('mod3',3,tri)]:
            conflicts=[]
            for i,j in product(range(mod),repeat=2):
                for s in anchors:
                    r=edge(*(plus(p,(i,j,-i-j)) for p in s))
                    conflicts.extend(channels(r,func))
            k,c=chromatic(conflicts)
            reports[name]={'minimum':k,'colors':c}
            if name=='mod3':
                reports[name]['rule']=all(set(a)!=set(b) for a,b in conflicts)
        e.observe('C',reports['mod3']['rule'] and reports['mod3']['minimum']==3,evidence=reports)
        P=walk(source)[1][0][0]
        rev=P[:1]+P[:0:-1]
        e.observe('W',path_edges(P)!=path_edges(rev),evidence={'forward':address(P),'reverse':address(rev)})
        err=[]
        for i,j in product(range(14),repeat=2):
            for s in anchors:
                r=edge(*(plus(p,(i,j,-i-j)) for p in s))
                if not star_report(r)[0]:err.append(r)
                for hand in (1,-1):
                    if walk(r,hand)[1]!=[(walk(r,hand)[1][0][0],code(r,hand))]:err.append(r)
        e.observe('Z',not err,evidence={'positions':588,'hands':2,'errors':err[:3]})
    return e.exit_code
if __name__=='__main__':
    raise SystemExit(run())
