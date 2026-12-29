"""沿棱满路的径向扩层。仓根用 python -B -X utf8 脚本/系统论/radial_history.py 。

半棱按 2、4、8 取，整数行列式。在外面可见性逐片造体，另以每条立方棱
的有序端点构造梯形剖分，比较全部四面体。用完工的胞表重取径向链接。
给定角号与层号。只核这个坐标构造，不使用外来路线作读者的输入。
"""
from itertools import combinations, permutations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Experiment

V = tuple(range(8))
axis = (1, 2, 4)
origin = (0, 0, 0)
edges = tuple((i, j) for i, j in combinations(V, 2) if i ^ j in axis)


def p(i, r):
    return tuple(-r if i & k else r for k in axis)


def poles(i, r):
    return {tuple(v if j == a else 0 for j, v in enumerate(p(i, r))) for a in range(3)}


def tetra(*v):
    assert len(set(v)) == 4
    return tuple(sorted(v))


def det(face, q):
    (a,b,c),(d,e,f),(g,h,i) = [tuple(x-y for x,y in zip(v,q)) for v in face]
    return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)


def outer(mesh):
    faces = {}
    for t in mesh:
        for i, x in enumerate(t):
            faces.setdefault(t[:i]+t[i+1:], []).append(x)
    for f, ends in faces.items():
        assert len(ends) <= 2 and det(f,ends[0])
        if len(ends) == 2:
            assert det(f,ends[0])*det(f,ends[1]) < 0
    return {f:e[0] for f,e in faces.items() if len(e)==1}


def insert(mesh, boundary, point):
    base = [f for f,x in boundary.items() if det(f,x)*det(f,point)<0]
    assert base
    for f in base:
        del boundary[f]
        t = tetra(*f,point)
        assert t not in mesh
        mesh.add(t)
        for i in range(3):
            g = tuple(sorted((*f[:i],*f[i+1:],point)))
            if g in boundary:
                assert det(g,boundary.pop(g))*det(g,f[i])<0
            else:
                boundary[g] = f[i]
    return frozenset(base)


def fan(r):
    return {tuple(sorted((p(i,r),p(j,r),v))) for i,j in edges for v in poles(i,r)&poles(j,r)}


def seed():
    return {tetra(v,*poles(i,2)) for i in V for v in (origin,p(i,1))}


def grow(old, r, order):
    mesh = old.copy()
    front = outer(mesh)
    if r>2:
        assert set(front)==fan(r//2)
        for a in sorted(set.union(*(poles(i,r) for i in V))):
            assert len(insert(mesh,front,a))==4
    bases = {i:insert(mesh,front,p(i,r)) for i in order}
    assert set(front)==fan(r) and outer(mesh)==front
    assert sum(abs(det(t[:3],t[-1])) for t in mesh)==6*(2*r)**3
    return mesh,bases


def by_edge(earlier,r):
    halves = set()
    s = r//2
    for i,j in edges:
        # 每条梯形的两端与一条斜线，分别向两轴端作锥。
        b,c = (i,j) if i in earlier[j] else (j,i)
        u,v,x,y = p(b,s),p(c,s),p(b,r),p(c,r)
        for a in poles(i,r)&poles(j,r):
            unit = tuple(0 if z==0 else z//2 for z in a)
            halves.add(tetra(a,u,v,unit))
            halves.add(tetra(a,u,v,x))
            halves.add(tetra(a,x,v,y))
    return halves

def read(mesh,r):
    rows, sizes = [],[]
    for b in V:
        e = {p(b,r//2),p(b,r)}
        lk = [set(t)-e for t in mesh if e.issubset(t)]
        vertices = set.union(*lk)
        rows.append({c for c in V if p(c,r) in vertices})
        sizes.append(len(lk))
    return rows,sizes


def recover(rows):
    left = set(V)
    path = []
    while left:
        i, = (a for a in left if not left&rows[a])
        left.remove(i)
        path.append(i)
    return tuple(path)


def immediate(i,j):
    return (i^j) in axis


def digits(seq):
    return ''.join(map(str,seq))


def main():
    with Experiment(__file__,goal="沿棱实序、可见面、交接与回读",
         scope="八角满路全体，初层半棱2，另续两层，对径接任条件另列",
         method="三维行列式可见性造体，旧早邻沿补位造梯形分片，独立比胞集与径向链接") as e:
        e.register("ROOT","全144路的首层各64体，外皮相同，逐层链接判序")
        e.register("HAND","每路各接两次均增72体、14点，旧体保留，两种造法同交，三层可读")
        e.register("ENDS","旧末为新首批六体的唯一共有旧角当且仅当首末对径，48路可反复承接")
        e.register("LENGTH","第二层仅用八根链接的边数能辨实序",expect=False)
        e.register("STALE","01326457 的后七角都可沿用初始旧角名单",expect=False)
        e.register("TURN","在相同点号下，对径接任也能倒序交出",expect=False)
        orders = [s for s in permutations(V) if all(immediate(a,b) for a,b in zip(s,s[1:]))]
        heads,lengths,traces,repeat = set(),set(),[],[]
        kept=0
        for s in orders:
            x,_ = grow(seed(),2,s)
            rows,_ = read(x,2)
            heads.add(recover(rows))
            assert len(x)==64 and len(set.union(*map(set,x)))==23 and recover(rows)==s
            t = tuple(a^7 for a in recover(rows))
            if t==s[::-1]:
                repeat.append(digits(s))
            y,base = grow(x,4,t)
            rows2,count = read(y,4)
            lengths.add(tuple(count))
            assert len(y)==136 and len(set.union(*map(set,y)))==37
            assert x<y and y-x==by_edge([{c^7 for c in rows[i^7]} for i in V],4)
            assert recover(rows2)==t
            assert all(len(b)==6 for b in base.values())
            common = set.intersection(*(set(f) for f in base[t[0]])) & {p(i,2) for i in V}
            assert len(common)==1
            ok = common=={p(s[-1],2)}
            assert ok==(s[0]^s[-1]==7)
            kept+=ok
            nxt=tuple(i^7 for i in recover(rows2))
            z,bases=grow(y,8,nxt)
            common = set.intersection(*(set(f) for f in bases[nxt[0]])) & {p(i,4) for i in V}
            assert (common=={p(t[-1],4)})==ok
            assert y<z and z-y==by_edge([{c^7 for c in rows2[i^7]} for i in V],8)
            assert len(z)==208 and len(set.union(*map(set,z)))==51
            assert all(recover(read(z,r)[0])==w for r,w in ((2,s),(4,t),(8,s)))
            if digits(s)=="01326457":
                lost=[]
                for i in t:
                    start = {tuple(sorted((p(i,2),p(j,2),a))) for j in V if immediate(i,j)
                             for a in poles(i,4)&poles(j,4)}
                    lost.append(len(start-base[i]))
                traces=[digits(s),digits(t),digits(nxt)]
        e.observe("ROOT",len(heads)==len(orders)==144,evidence={"路数":len(heads),"初层体数":64})
        e.observe("HAND",len(orders)==144 and traces==["01326457","76451320","01326457"],
                  evidence={"每路两次":len(orders)*2,"路例":traces,"点":[23,37,51],"体":[64,136,208],"新增体":72})
        e.observe("ENDS",kept==48,evidence={"首末对径":kept,"其余":len(orders)-kept})
        e.observe("LENGTH",len(lengths)==len(orders),evidence={"第二层边数列":sorted(lengths)})
        e.observe("STALE",not any(lost),evidence={"应换面数":lost})
        e.observe("TURN",bool(repeat),evidence={"相同的路":repeat,"路数":len(orders)})
    return e.exit_code


if __name__=="__main__":
    sys.exit(main())
