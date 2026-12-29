"""三维主例的联读。按实际四子做现存剖分和退役记录，再试两种合验。
从面关联直接消元，几何另用四顶行列式。只测文中的小例与放宽分支。
从仓库根运行 python -B -X utf8 脚本/系统论/period_handoff.py。
"""
from fractions import Fraction as Q
from itertools import combinations, product, permutations
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from experiment import Experiment


def closed(simplices):
    return {frozenset(f) for s in simplices for k in range(len(s)+1) for f in combinations(s,k)}


def extend(base, link, new):
    return base | {s | {new} for s in link}


def homology(k):
    # 模二增广，按边界列最高位作主元
    vs = sorted(k, key=lambda x: (len(x),sorted(x)))
    idx = {s:i for i,s in enumerate(vs)}
    ranks = [0]*7
    dims = [0]*6
    pivots = {}
    for s in vs:
        dims[len(s)] += 1
        col = sum(1 << idx[s-{j}] for j in s)
        while col:
            lead = col.bit_length()
            if lead not in pivots:
                pivots[lead] = col
                ranks[len(s)] += 1
                break
            col ^= pivots[lead]
    return [d-ranks[j]-ranks[j+1] for j,d in enumerate(dims)]


def volume(s, pos):
    a,b,c,d = (pos[v] for v in sorted(s))
    mat = [tuple(i-j for i,j in zip(v,a)) for v in (b,c,d)]
    return abs(sum((-1)**sum(i>j for i,j in combinations(p,2)) *
                   mat[0][p[0]]*mat[1][p[1]]*mat[2][p[2]]
                   for p in permutations(range(3))))/6


def build(word, skew=False):
    T = frozenset((0,1,2))
    tips = [T|{3},T|{4}]
    pos = [tuple(Q(i == j) for i in range(3)) for j in range(3)] + [(Q(1),)*3,(Q(0),)*3]
    x = set(tips)
    r = y = closed(x)
    for n,side in enumerate(word,1):
        f = tips[int(side)]
        z = len(pos)
        pt = tuple(sum(a)/4 for a in zip(*(pos[i] for i in f)))
        if skew and n==1:
            pt = Q(5,8), Q(7,16), Q(7,16)
        pos.append(pt)
        children = {f-{i}|{z} for i in f}
        ratios = sorted(volume(child,pos)/volume(f,pos) for child in children)
        x = x-{f}|children
        y = extend(y,closed([f]),z)
        temp = extend(r,r,z)
        doubled = temp | y
        local = extend(r,closed([f]),z)
        # 只重填先前的四单形边界及本次实剖父体
        previous = [s for s in y if len(s)==5 and z not in s]
        support = {s for s in closed(previous) if len(s)==4} | {f}
        selected = closed(support)
        if not selected <= r:
            raise ValueError("链接越出旧史")
        partial = extend(r,selected,z)
        tips[int(side)] = T|{z}
        r = r | closed(children)
    return dict(x=x,r=r,y=y,temp=temp,local=local,partial=partial,doubled=doubled,
                selected=len(support),ratios=ratios,pos=pos,tips=tips,
                volumes=[volume(f,pos) for f in tips])


def main():
    words = [''.join(w) for n in range(1,5) for w in product('01',repeat=n)]
    with Experiment(__file__, goal="同一批四子在临时验收与累积验收中的交付",
                    scope="两侧任取 1..4 次的全部 30 个非空前缀；另有一次首顶扰动",
                    method="从单形子集构造增广边界消元，从实点行列式量体积，逐一删掉强制旧体") as e:
        e.register("coherence","实心和两种合验正合，累积三骨架为历史，三圈与体积计次", keys=words)
        e.register("local","只接实剖父体的临时验收保留此前全部三圈",keys=words)
        e.register("coverage","接旧四单形的面和实剖父体通过，逐删非父体顶项均失败",keys=words)
        e.register("overlap","旧四链全部保留再把旧三维历史整体锥起，第四同调秩为此前替换数",keys=words)
        e.register("extra","首期包含最小合格链接就合格",expect=False)
        e.register("traces","第二次替换后分别检查实际交付、累计验收和临时整锥三骨架")
        e.register("trim","第二次临时验收的整个三骨架就是交付的三维历史",expect=False)
        e.register("free","自由接连两次剖同侧仍须全接旧两侧",expect=False)
        e.register("fault","同一拓扑与活动体积计次能保证等权重心",expect=False)
        zero = [0]*6
        for w in words:
            n = len(w)
            case = build(w)
            a,b = case["volumes"]
            x,r,y = case["x"],case["r"],case["y"]
            sig = [homology(k) for k in (closed(x),case['temp'],y,r)]
            passed = (sig == [zero,zero,zero,[0,0,0,0,n,0]]
                      and {s for s in y if len(s)<=4}==r and Q(1,18)/(a*b)==4**n
                      and sum(volume(f,case["pos"]) for f in x)==Q(1,2)
                      and case["ratios"] == [Q(1,4)]*4)
            e.observe("coherence",passed,key=w,evidence=[sig,str(a),str(b)])
            beta = homology(case["local"])
            e.observe("local",beta == [0,0,0,0,n-1,0],key=w,evidence=beta)
            doubled = homology(case["doubled"])
            e.observe("overlap",doubled==[0,0,0,0,0,n-1],key=w,evidence=doubled)
            part = case["partial"]
            # 实剖父体按定义不能删；删其余每个顶维链接项，保留所有低度面。
            without = [homology(part-{s}) for s in part-case["local"] if len(s)==5]
            e.observe("coverage",homology(part)==zero and all(h==[0,0,0,0,1,0] for h in without)
                      and len(without)==case["selected"]-1,key=w,
                      evidence=[case["selected"],len(without),homology(part)])
        # 已有合法的首步选择，增接一个原本未选的孤顶。
        init = closed([(0,1,2,3),(0,1,2,4)])
        enlarged = extend(init,closed([(0,1,2,3),(4,)]),5)
        e.observe("extra",homology(enlarged)==zero,evidence=homology(enlarged))
        second=build("01")
        top = lambda k: sum(len(s)==4 for s in k)
        temp3={s for s in second["temp"] if len(s)<=4}
        counts = [len(second['x']),top(second['r']),top(temp3),homology(second["r"])[4],homology(temp3)[4]]
        e.observe("traces",counts==[8,10,19,2,6] and
                  homology(enlarged)==[0,0,1,0,0,0],evidence={"交付与核验":counts,"多接孤顶":homology(enlarged)})
        e.observe("trim",temp3==second["r"],evidence=[top(temp3),top(second["r"]),homology(temp3),homology(second["r"])])
        same=build("00")
        e.observe("free",same["selected"]==top(build("0")["r"]) or homology(same["partial"])!=zero,
                  evidence=[same["selected"],top(build("0")["r"]),homology(same["partial"])])
        ok,bad=build("0"),build("0",True)
        collision=all(ok[k]==bad[k] for k in ("x","r","y","volumes")) and ok["ratios"]!=bad["ratios"]
        e.observe("fault",not collision,evidence={"四子":[[str(v) for v in a["ratios"]] for a in (ok,bad)],
                  "前缀数":len(words),"扰动点":list(map(str,bad["pos"][-1]))})
    return e.exit_code


if __name__ == '__main__':
    sys.exit(main())
