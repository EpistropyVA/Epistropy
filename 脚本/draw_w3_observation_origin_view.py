"""
draw_w3_observation_origin_view.py — 绘图工具（不产读数）

画什么：W³ 刚性八卦限摆法（W³ §1.6，典范标号），以观察原点为 (0,0,0)。
  点：14 个位置（8 角点 (±1,±1,±1) 按宇称分色 · 6 轴点 ±eᵢ）＋ 观察原点。每个位置记下被哪几份拷贝的哪个标号占用。
  面：T 面集 88 张，按型分层：缺陷八面体（8 孤面）· 两个四面体大面（8，乘法孪生）· 退化面（12，画成线段）·
      穿心面（12，落在 σ_d 镜面上）· 其余真面（48）。每张面记下属于哪几份拷贝。
  两种模式：平面（刚性坐标原样）· 球面（面径向投到以原点为心、半径 √3 的球上；穿心面与退化面在此模式下不画）。
产出：同目录 w3_view.html（交互）· w3_view.png（静态三联）· w3_geogebra_commands.txt（GeoGebra 输入栏指令）。
读数出处：`what_closes_around_the_observation_origin.py` · `observation_origin_five_followups.py`。
"""
import io
import json
import itertools
from collections import Counter, defaultdict

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"

src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, FANO, T, lab, wt = ns["loc_B"], ns["FANO"], ns["T"], ns["lab"], ns["wt"]
ROLE = {0: "(000)", 1: "基", 2: "中点", 3: "e7"}


def bits(b):
    return "".join(str(c) for c in lab[b])


def sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


# ── 点 ──
occ = defaultdict(list)
for b in range(8):
    for x in range(8):
        occ[loc_B(b, x)[1:]].append(f"拷贝{bits(b)}:{ROLE[wt(x)]}")
points = []
for p, who in sorted(occ.items()):
    if all(c != 0 for c in p):
        kind = "角+" if p[0] * p[1] * p[2] > 0 else "角−"
    else:
        kind = "轴"
    points.append({"p": p, "kind": kind, "who": who})

# ── 面 ──
fano_set = {frozenset(L) for L in FANO}
faces = defaultdict(lambda: {"copies": [], "fano": False})
for b in range(8):
    for L in T:
        f = frozenset(loc_B(b, x)[1:] for x in L)
        faces[f]["copies"].append(bits(b))
        if frozenset(L) in fano_set:
            faces[f]["fano"] = True


def ftype(f, mult):
    vs = sorted(f)
    n = cross(sub(vs[1], vs[0]), sub(vs[2], vs[0]))
    ncorner = sum(1 for v in vs if all(c != 0 for c in v))
    if n == (0, 0, 0):
        return "退化"
    if dot(n, vs[0]) == 0:
        s = [dot(cross(sub(q, p), sub((0, 0, 0), p)), n) for p, q in ((vs[0], vs[1]), (vs[1], vs[2]), (vs[2], vs[0]))]
        if all(x >= 0 for x in s) or all(x <= 0 for x in s):
            return "穿心"
    if ncorner == 0:
        return "八面体"
    if ncorner == 3:
        par = vs[0][0] * vs[0][1] * vs[0][2]
        return "四面体+" if par > 0 else "四面体−"
    return "其余"


face_list = []
for f, d in faces.items():
    t = ftype(f, len(d["copies"]))
    face_list.append({"v": sorted(f), "type": t, "copies": d["copies"], "fano": d["fano"]})
tc = Counter(f["type"] for f in face_list)
assert len(face_list) == 88, len(face_list)
assert tc == Counter({"八面体": 8, "四面体+": 4, "四面体−": 4, "退化": 12, "穿心": 12, "其余": 48}), tc
print("面型计数（与读数脚本对账）:", dict(tc))

# ── 单卦限（按 V 的草图）：每份拷贝的 circle 1/8 球面 · 远角握手点 · 三条经 circle 点的退化线 ──
octant = {}
for b in range(8):
    mids = [loc_B(b, x)[1:] for x in range(8) if wt(x) == 2]
    far = loc_B(b, 0)[1:]
    partner = next(c for c in range(8) if tuple(1 - t for t in lab[c]) == tuple(lab[b]))
    lines = []
    for m in mids:
        other = tuple(2 * m[i] - far[i] for i in range(3))
        f = frozenset([far, m, other])
        cps = faces[f]["copies"] if f in faces else []
        n = cross(far, other)
        lines.append({"a": far, "m": m, "c": other, "copies": cps,
                      "mirror": "x=y" if n[2] == 0 else "y=z" if n[0] == 0 else "x=z"})
    octant[bits(b)] = {"mids": mids, "far": far, "partner": bits(partner),
                       "farWho": occ[far], "lines": lines}

DATA = {"points": points, "faces": face_list, "copies": [bits(b) for b in range(8)], "octant": octant}

# ── HTML ──
HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>W³ · 观察原点视图</title>
<style>body{margin:0;font:13px sans-serif;background:#111;color:#ddd;display:flex}
#side{width:270px;padding:10px;overflow:auto;height:100vh;box-sizing:border-box;background:#1b1b1b}
#side label{display:block;margin:3px 0}canvas{flex:1}h3{margin:6px 0}small{color:#999}</style></head>
<body><div id="side"><h3>W³ · 观察原点 (0,0,0)</h3>
<small>拖动旋转 · 滚轮缩放 · 刚性八卦限摆法（典范标号）</small>
<h3>图层</h3>
<label><input type=checkbox id=L_pts checked> 14 个位置 ＋ 观察原点</label>
<label><input type=checkbox id=L_oct checked> 缺陷八面体（8 孤面·circle）</label>
<label><input type=checkbox id=L_tp> 四面体 T+（乘法孪生大面）</label>
<label><input type=checkbox id=L_tm> 四面体 T−（乘法孪生大面）</label>
<label><input type=checkbox id=L_deg checked> 退化面（基·基·中，画成线段）</label>
<label><input type=checkbox id=L_org> 穿心面（基·中·e7，σ_d 镜面上）</label>
<label><input type=checkbox id=L_rest> 其余真面（48）</label>
<label><input type=checkbox id=L_cube checked> 参考立方体（不在复形里）</label>
<h3>模式</h3>
<label><input type=radio name=m id=M_flat checked> 平面（刚性坐标）</label>
<label><input type=radio name=m id=M_sph> 球面（径向投到 r=√3）</label>
<label><input type=radio name=m id=M_oct> 单卦限（按草图，用下方拷贝，缺省 000）</label>
<h3>按拷贝高亮</h3>
<select id=cp><option value="">（全部）</option></select>
<label><input type=checkbox id=L_fanoonly> 只看 FANO 面（2-胞层）</label>
<div id=info style="margin-top:10px;white-space:pre-wrap;color:#bbb"></div>
</div><canvas id=c></canvas>
<script>
const D=__DATA__;
const cv=document.getElementById('c'),cx=cv.getContext('2d');
let yaw=0.6,pitch=0.35,S=160;
function rs(){cv.width=innerWidth-270;cv.height=innerHeight;draw();}
addEventListener('resize',rs);
let drag=null;cv.onmousedown=e=>drag=[e.clientX,e.clientY];onmouseup=()=>drag=null;
onmousemove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*0.01;pitch+=(e.clientY-drag[1])*0.01;drag=[e.clientX,e.clientY];draw();};
cv.onwheel=e=>{S*=e.deltaY<0?1.1:0.9;e.preventDefault();draw();};
const sel=document.getElementById('cp');D.copies.forEach(c=>{const o=document.createElement('option');o.value=c;o.text='拷贝 '+c;sel.add(o);});
document.querySelectorAll('input,select').forEach(el=>el.onchange=draw);
function P(p){const[x,y,z]=p,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 const x1=cy*x-sy*y,y1=sy*x+cy*y,y2=cp*y1-sp*z,z2=sp*y1+cp*z;return[cv.width/2+S*x1,cv.height/2-S*z2,y2];}
const R=Math.sqrt(3);
function nrm(p){const l=Math.hypot(...p);return p.map(c=>c*R/l);}
function subdiv(v,n){const out=[];const L=(a,b,t)=>a.map((c,i)=>c+(b[i]-c)*t);
 for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){const A=(i,j)=>{const a=i/n,b=j/n;return v[0].map((c,k)=>c*(1-a-b)+v[1][k]*a+v[2][k]*b);};
  out.push([A(i,j),A(i+1,j),A(i,j+1)]);if(i+j<n-1)out.push([A(i+1,j),A(i+1,j+1),A(i,j+1)]);}return out;}
const COL={'八面体':'230,120,60','四面体+':'90,160,255','四面体−':'255,90,160','穿心':'120,220,120','其余':'170,170,170','退化':'255,230,90'};
const on=id=>document.getElementById(id).checked;
function drawOct(){const c=sel.value||'000',O=D.octant[c],prims=[];
 const unit=p=>{const l=Math.hypot(...p);return p.map(x=>x/l);};
 for(const t of subdiv(O.mids,10))prims.push({k:'t',v:t.map(unit),c:'230,120,60',al:0.4});
 for(const a of [[1,0,0],[0,1,0],[0,0,1]])prims.push({k:'l',a:[0,0,0],b:a.map(x=>x*1.9),c:'150,150,150',al:0.7,d:1});
 const mc={'x=y':'120,220,120','y=z':'90,160,255','x=z':'255,90,160'};
 for(const L of O.lines){prims.push({k:'l',a:L.a,b:L.c,c:mc[L.mirror],al:1});prims.push({k:'txt',p:L.c,t:'拷贝 '+L.copies.join('+')+' · 镜面 '+L.mirror});}
 for(const m of O.mids){prims.push({k:'p',p:m,kind:'轴',al:1});}
 prims.push({k:'p',p:O.far,kind:'角+',al:1});
 prims.push({k:'txt',p:O.far,t:'远角：拷贝'+c+'的(000) ＝ 伙伴'+O.partner+'的e7'});
 prims.push({k:'o'});
 for(const pr of prims){if(pr.k==='t')pr.z=pr.v.reduce((s,v)=>s+P(v)[2],0)/3;else if(pr.k==='l')pr.z=(P(pr.a)[2]+P(pr.b)[2])/2;
  else if(pr.k==='p'||pr.k==='txt')pr.z=P(pr.p)[2]-1;else pr.z=P([0,0,0])[2];}
 prims.sort((a,b)=>b.z-a.z);
 for(const pr of prims){if(pr.k==='t'){const q=pr.v.map(P);cx.beginPath();cx.moveTo(q[0][0],q[0][1]);cx.lineTo(q[1][0],q[1][1]);cx.lineTo(q[2][0],q[2][1]);cx.closePath();cx.fillStyle=`rgba(${pr.c},${pr.al})`;cx.fill();}
  else if(pr.k==='l'){const a=P(pr.a),b=P(pr.b);cx.setLineDash(pr.d?[4,4]:[]);cx.strokeStyle=`rgba(${pr.c},${pr.al})`;cx.lineWidth=pr.d?1:2.5;cx.beginPath();cx.moveTo(a[0],a[1]);cx.lineTo(b[0],b[1]);cx.stroke();cx.setLineDash([]);}
  else if(pr.k==='p'){const q=P(pr.p);cx.fillStyle=pr.kind==='轴'?'rgb(230,120,60)':'rgb(90,160,255)';cx.beginPath();cx.arc(q[0],q[1],6,0,7);cx.fill();cx.fillStyle='#ddd';cx.fillText('('+pr.p.join(',')+')',q[0]+8,q[1]-6);}
  else if(pr.k==='txt'){const q=P(pr.p);cx.fillStyle='#eee';cx.fillText(pr.t,q[0]+8,q[1]+12);}
  else{const q=P([0,0,0]);cx.fillStyle='#fff';cx.beginPath();cx.arc(q[0],q[1],7,0,7);cx.fill();cx.fillText('观察原点',q[0]+9,q[1]+14);}}
 document.getElementById('info').textContent='单卦限 · 拷贝 '+c+'\ncircle（半径 1 的 1/8 球面）：'+O.mids.map(m=>'('+m+')').join(' ')+
  '\n远角 ('+O.far+') 上：'+O.farWho.join('、')+'\n三条线：刚性坐标里是直线（退化面，重数 2），各落在一面 C3v 镜子上';}
function draw(){cx.fillStyle='#111';cx.fillRect(0,0,cv.width,cv.height);
 if(on('M_oct')){drawOct();return;}
 const sph=on('M_sph'),cp=sel.value,prims=[];
 const vis={'八面体':on('L_oct'),'四面体+':on('L_tp'),'四面体−':on('L_tm'),'退化':on('L_deg'),'穿心':on('L_org'),'其余':on('L_rest')};
 for(const f of D.faces){if(!vis[f.type])continue;if(on('L_fanoonly')&&!f.fano)continue;
  const hi=!cp||f.copies.includes(cp);const a=hi?0.45:0.06;
  if(f.type==='退化'){if(sph)continue;const vs=f.v;prims.push({k:'l',a:vs[0],b:vs[2],c:COL['退化'],al:hi?1:0.15});continue;}
  if(sph&&f.type==='穿心')continue;
  const tris=sph?subdiv(f.v,6).map(t=>t.map(nrm)):[f.v];
  for(const t of tris)prims.push({k:'t',v:t,c:COL[f.type],al:a,e:!sph});}
 if(on('L_cube')){for(const a of [-1,1])for(const b of [-1,1]){prims.push({k:'l',a:[a,b,-1],b:[a,b,1],c:'90,90,90',al:0.5,d:1});
  prims.push({k:'l',a:[a,-1,b],b:[a,1,b],c:'90,90,90',al:0.5,d:1});prims.push({k:'l',a:[-1,a,b],b:[1,a,b],c:'90,90,90',al:0.5,d:1});}}
 if(on('L_pts')){for(const p of D.points){const hi=!cp||p.who.some(w=>w.startsWith('拷贝'+cp));
   const q=sph?nrm(p.p):p.p;prims.push({k:'p',p:q,kind:p.kind,al:hi?1:0.2,who:p.who});}
  prims.push({k:'o'});}
 for(const pr of prims){if(pr.k==='t')pr.z=pr.v.reduce((s,v)=>s+P(v)[2],0)/3;else if(pr.k==='l')pr.z=(P(pr.a)[2]+P(pr.b)[2])/2;
  else if(pr.k==='p')pr.z=P(pr.p)[2];else pr.z=P([0,0,0])[2];}
 prims.sort((a,b)=>b.z-a.z);
 for(const pr of prims){if(pr.k==='t'){const q=pr.v.map(P);cx.beginPath();cx.moveTo(q[0][0],q[0][1]);cx.lineTo(q[1][0],q[1][1]);cx.lineTo(q[2][0],q[2][1]);cx.closePath();
   cx.fillStyle=`rgba(${pr.c},${pr.al})`;cx.fill();if(pr.e){cx.strokeStyle=`rgba(${pr.c},${Math.min(1,pr.al*2)})`;cx.lineWidth=1;cx.stroke();}}
  else if(pr.k==='l'){const a=P(pr.a),b=P(pr.b);cx.setLineDash(pr.d?[4,4]:[]);cx.strokeStyle=`rgba(${pr.c},${pr.al})`;cx.lineWidth=pr.d?1:2.5;
   cx.beginPath();cx.moveTo(a[0],a[1]);cx.lineTo(b[0],b[1]);cx.stroke();cx.setLineDash([]);}
  else if(pr.k==='p'){const q=P(pr.p);cx.fillStyle=pr.kind==='角+'?`rgba(90,160,255,${pr.al})`:pr.kind==='角−'?`rgba(255,90,160,${pr.al})`:`rgba(230,120,60,${pr.al})`;
   cx.beginPath();cx.arc(q[0],q[1],6,0,7);cx.fill();cx.fillStyle=`rgba(220,220,220,${pr.al})`;cx.fillText(`(${pr.p.map(c=>+c.toFixed(2)).join(',')})`,q[0]+8,q[1]-6);}
  else{const q=P([0,0,0]);cx.fillStyle='#fff';cx.beginPath();cx.arc(q[0],q[1],7,0,7);cx.fill();cx.fillStyle='#fff';cx.fillText('观察原点',q[0]+9,q[1]+14);}}
 const info=document.getElementById('info');
 info.textContent=cp?('拷贝 '+cp+' 占用的位置：\n'+D.points.filter(p=>p.who.some(w=>w.startsWith('拷贝'+cp))).map(p=>'('+p.p.join(',')+') '+p.who.filter(w=>w.startsWith('拷贝'+cp)).map(w=>w.split(':')[1]).join('/')).join('\n'))
  :'点色：蓝＝角+ · 粉＝角− · 橙＝轴\n面色：橙＝八面体 · 蓝/粉＝四面体 · 黄线＝退化 · 绿＝穿心 · 灰＝其余';}
rs();
</script></body></html>"""
out_html = BASE + "/w3_view.html"
io.open(out_html, "w", encoding="utf-8").write(HTML.replace("__DATA__", json.dumps(DATA, ensure_ascii=False)))

# ── GeoGebra 指令 ──
gg = []
names = {}
for i, p in enumerate(points):
    n = f"W3P{i}"
    names[tuple(p["p"])] = n
    gg.append(f"{n}=({p['p'][0]},{p['p'][1]},{p['p'][2]})")
gg.append("W3O=(0,0,0)")
k = 0
for f in face_list:
    if f["type"] in ("八面体", "四面体+", "四面体−", "穿心"):
        a, b, c = (names[tuple(v)] for v in f["v"])
        tag = {"八面体": "Oct", "四面体+": "Tp", "四面体−": "Tm", "穿心": "Org"}[f["type"]]
        gg.append(f"W3{tag}{k}=Polygon({a},{b},{c})")
        k += 1
    elif f["type"] == "退化":
        vs = [names[tuple(v)] for v in f["v"]]
        gg.append(f"W3Deg{k}=Segment({vs[0]},{vs[2]})")
        k += 1
io.open(BASE + "/w3_geogebra_commands.txt", "w", encoding="utf-8").write("\n".join(gg) + "\n")

# ── 静态 PNG ──
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C = {"八面体": (0.9, 0.47, 0.24), "四面体+": (0.35, 0.63, 1.0), "四面体−": (1.0, 0.35, 0.63),
     "穿心": (0.47, 0.86, 0.47), "其余": (0.67, 0.67, 0.67), "退化": (1.0, 0.9, 0.35)}
fig = plt.figure(figsize=(18, 6.2))
panels = [("缺陷八面体 ＋ 两个四面体（原点的全部闭合）", ["八面体", "四面体+", "四面体−"], False),
          ("退化线段 ＋ 穿心面（σ_d 镜面）", ["退化", "穿心"], False),
          ("球面模式：8 个 circle 铺满 r=√3 球面", ["八面体"], True)]
for i, (title, types, sph) in enumerate(panels):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    for f in face_list:
        if f["type"] not in types:
            continue
        V = np.array(f["v"], float)
        if f["type"] == "退化":
            ax.plot(*V[[0, 2]].T, color=C["退化"], lw=2.5)
            continue
        if sph:
            tris = []
            n = 8
            for a in range(n):
                for b2 in range(n - a):
                    def A(i_, j_):
                        p = V[0] * (1 - i_ / n - j_ / n) + V[1] * (i_ / n) + V[2] * (j_ / n)
                        return p / np.linalg.norm(p) * np.sqrt(3)
                    tris.append([A(a, b2), A(a + 1, b2), A(a, b2 + 1)])
                    if a + b2 < n - 1:
                        tris.append([A(a + 1, b2), A(a + 1, b2 + 1), A(a, b2 + 1)])
            ax.add_collection3d(Poly3DCollection(tris, facecolor=C[f["type"]], alpha=0.35, edgecolor="none"))
        else:
            alpha = 0.18 if f["type"].startswith("四面体") else 0.45
            ax.add_collection3d(Poly3DCollection([V], facecolor=C[f["type"]], alpha=alpha, edgecolor=C[f["type"]]))
    for p in points:
        q = np.array(p["p"], float)
        if sph:
            q = q / np.linalg.norm(q) * np.sqrt(3)
        col = (0.35, 0.63, 1.0) if p["kind"] == "角+" else (1.0, 0.35, 0.63) if p["kind"] == "角−" else (0.9, 0.47, 0.24)
        ax.scatter(*q, color=col, s=40)
    ax.scatter(0, 0, 0, color="k", s=60)
    ax.text(0, 0, -0.25, "观察原点", fontsize=9)
    for a in (-1, 1):
        for b2 in (-1, 1):
            for seg in (([a, b2, -1], [a, b2, 1]), ([a, -1, b2], [a, 1, b2]), ([-1, a, b2], [1, a, b2])):
                ax.plot(*np.array(seg, float).T, color="0.75", lw=0.6, ls="--")
    ax.set_title(title, fontsize=11)
    ax.set_box_aspect((1, 1, 1))
    lim = 1.8
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.view_init(elev=20, azim=35)
plt.tight_layout()
plt.savefig(BASE + "/w3_view.png", dpi=110)
print("写出：w3_view.html · w3_view.png · w3_geogebra_commands.txt")
