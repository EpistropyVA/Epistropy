"""复核已知读数，非盲。运行 python -X utf8 -B 脚本/系统论/有限模型/cube_pair_recheck.py
独立生可达联合前缀图、从完成态倒推；预期 16645 中 16229 可完。
删胞签后，用可达关系反读两个有序列，预期 2080 对全辨。接口位数另探。
"""
from collections import Counter, defaultdict, deque
from itertools import permutations, pairwise
from pathlib import Path
import sys
scripts = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(scripts))
from experiment import Experiment, read_result


def show(a):
    return "".join(format(x,"x") for x in a)


def face(a):
    return tuple(x for x in a if 4<=x<8)


def local(offset):
    children, possible = defaultdict(set), defaultdict(set)
    for p in permutations(range(8)):
        if all((x^y).bit_count()==1 for x,y in pairwise(p)):
            h = tuple(x+offset for x in p)
            for i in range(9):
                possible[h[:i]].add(face(h))
                if i<8:
                    children[h[:i]].add(h[i])
    return children, possible


def graph(left,right):
    edges,queue = {},deque([((),())])
    while queue:
        a,b = queue.popleft()
        if (a,b) in edges:
            continue
        dst = ([(a+(v,),b) for v in left[a] if v<4] +
               [(a,b+(v,)) for v in right[b] if v>=8] +
               [(a+(v,),b+(v,)) for v in left[a]&right[b]])
        edges[a,b] = dst
        queue.extend(dst)
    ways = {}
    for p in sorted(edges,key=lambda k:len(k[0])+len(k[1]),reverse=True):
        ways[p] = 1 if len(p[0])==len(p[1])==8 else sum(ways[d] for d in edges[p])
    return edges,ways


def recover(full):
    results,errors = set(),[]
    for a,b in full:
        reach = [set() for _ in range(12)]
        for u,v in set(pairwise(a))|set(pairwise(b)):
            reach[u].add(v)
        for k in range(12):
            for u in range(12):
                if k in reach[u]:
                    reach[u].update(reach[k])
        results.add(tuple(map(frozenset,reach)))
        for i,p in ((0,a),(4,b)):
            cell = set(range(i,i+8))
            score = {u:len(reach[u]&cell) for u in cell}
            if set(score.values())!=set(range(8)) or tuple(sorted(cell,key=score.get,reverse=True))!=p:
                errors.append([show(a),show(b)])
    return len(results),errors


def main():
    with Experiment(__file__,goal="共享点可执行性、来源可读性与接口位数复核",
                    scope="双胞 0..7 与 4..b，面址 4..7，任意起点，含空前缀",
                    method="全排列取局部候选，联合推进与倒推，关系闭包，消息行分型") as e:
        e.register("graph","16645 个可达联合前缀，16229 个可完，最早失败在六点，交错 22064 条")
        e.register("left","共享序及本侧已访集和末点足以重算全部余序，候选交非空恰可完")
        e.register("read","取消胞签，仅凭关系及两胞顶点归属仍取回 2080 对路")
        e.register("probe","01 对 9ba8 在六点排除，9ba8 只可向 4，01 可私下继续")
        left,tl = local(0)
        right,tr = local(4)
        g,ways = graph(left,right)
        pos = {p for p in g if ways[p]}
        full = [p for p in g if len(p[0])==len(p[1])==8]
        dead = set(g)-pos
        occupied = lambda k:len(set(k[0])|set(k[1]))
        traps = [p for p in dead if not g[p]]
        e.observe("graph",len(g)==16645 and len(pos)==16229 and len(full)==2080
                  and min(map(occupied,dead))==6 and ways[(),()]==22064,
                  evidence={"all":len(g),"pass":len(pos),"terminal":len(full),
                            "stuck":len(traps),"stuck_at":sorted(Counter(map(occupied,traps)).items()),
                            "edges":sum(map(len,g.values())),
                            "lost":sum(q in dead for p in pos for q in g[p]),"linear":ways[(),()]})
        bad,rows = [],defaultdict(set)
        for a,b in g:
            if bool(tl[a]&tr[b]) != bool(ways[a,b]):
                bad.append([show(a),show(b)])
            if ways[a,b]:
                rows[a].add(b)
        cache,conflicts,lean,thin = {},[],{},[]
        for a in tl:
            key = (face(a),frozenset(a),a[-1:])
            if cache.setdefault(key,tl[a])!=tl[a]:
                conflicts.append(show(a))
            for x in sorted(left[a]):
                k=(face(a),frozenset(tl[a]),x)
                old=lean.setdefault(k,a)
                if tl[old+(x,)]!=tl[a+(x,)]:
                    thin.append([show(old),show(a),show((x,))])
        counts = {}
        for k in range(5):
            blocks = defaultdict(set)
            for a in tl:
                if len(face(a))==k:
                    blocks[face(a)].add(a)
            m = max(len({frozenset(rows[a]) for a in b}) for b in blocks.values())
            q = max(len({frozenset(tl[a]) for a in b}) for b in blocks.values())
            counts[str(k)]=[m,(m-1).bit_length(),q]
        e.observe("left",not bad and not conflicts and len(g)==sum(face(a)==face(b) for a in tl for b in tr),
                  evidence={"mismatch":len(bad),"local_mismatch":len(conflicts),
                            "length_to_profiles_bits_languages":counts,
                            "language_only_conflicts":len(thin),"language_only_example":thin[:1]})
        number,errors = recover(full)
        e.observe("read",number==2080 and not errors,evidence={"closures":number,"failures":len(errors)})
        a,b=(0,1),(9,11,10,8)
        e.observe("probe",(a,b) in dead and right[b]=={4} and 4 not in {w[0] for w in tl[a]}
                  and bool(g[a,b]),evidence={"left_next":sorted(left[a]),"right_next":sorted(right[b]),
                                             "left_orders":sorted(map(show,tl[a])),
                                             "right_orders":sorted(map(show,tr[b]))})
    print(read_result(e.path,run_id=e.run_id,sha256=e.sha256)["summary"])
    return e.exit_code


if __name__=="__main__":
    sys.exit(main())
