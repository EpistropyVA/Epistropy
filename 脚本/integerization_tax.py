import sys; sys.stdout.reconfigure(encoding='utf-8')
import math
objs=[("S⁰ 两点",2,"θ₃ 首次区分"),
      ("Fano 点数 PG(2,F₂)",7,"F₂³ 去原点"),
      ("F₂³ 全体",8,"含原点"),
      ("Fano 线数",7,"自对偶"),
      ("|P²(F₄)|",21,"=|E(K₇)|"),
      ("O_h 阶",48,"轨道筛母群"),
      ("W³ 点数",57,"1+8×7"),
      ("GL(3,F₂)=PSL(2,7)",168,"Fano 自同构"),
      ("Singer ℤ/7",7,"循环"),
      ("48 条对径哈密顿路",48,"torsor"),
      ("Θ₇ = ℤ₂₈",28,"外来球"),
      ("ζ 平凡零点间距",2,"—")]
print("对象                          n      log2 n     k=⌈log2 n⌉   整数化税(bit)   税(nat)   空转地址数 2^k−n")
print("-"*112)
for name,n,note in objs:
    l=math.log2(n); k=math.ceil(l-1e-12); tax=k-l
    print("%-28s %4d   %8.5f      %2d        %8.5f     %8.5f      %3d"%(name,n,l,k,tax,tax*math.log(2),2**k-n))
print()
print("=== 零税的充要条件 ===")
print("税=0 ⟺ n 是 2 的幂 ⟺ 该集合能被 k 个 S⁰ 恰好寻址（无空转）")
pw=[n for _,n,_ in objs if (n&(n-1))==0]
print("上表中零税者:",sorted(set(pw)))
print()
print("=== Fano 那一格单独看 ===")
print("  F₂³ 地址空间 = 8 = 2³  ⟹ 3 个 S⁰，零税")
print("  Fano 只用 7 个        ⟹ log2 7 = %.6f bit，需 k=3 ⟹ 税 = %.6f bit = %.6f nat"%(math.log2(7),3-math.log2(7),(3-math.log2(7))*math.log(2)))
print("  空转地址数 = 8 − 7 = 1  ⟹ **那一个空转地址就是原点 000**")
print("  ⟹ 税的几何实体可指名: 原点。选原点 = 付这笔税。")
print()
print("=== 与 ln2 的关系 ===")
print("  税 = k − log2 n ∈ [0,1) bit ⟹ 严格小于一个 S⁰")
print("  ⟹ 税永远付不满一位，但永远不为零（除非 n=2^k）")
print("  ⟹ ln2 是刻度不是量子: 量子要求所有量是它的整数倍，这里反例遍地")
print()
print("=== e 与 ln2 在 H⁰ 的分工（数值核对）===")
print("  ln2 = %.10f nat  = 1 bit"%math.log(2))
print("  1/ln2 = %.10f     = 1 nat 值几个 bit"%(1/math.log(2)))
print("  e 的自指性: d/dx e^x = e^x ⟹ 连续侧唯一不动刻度")
print("  2 的自指性: |S⁰| = |∂(1)| = 2 ⟹ 离散侧唯一最小分支")
print("  ⟹ ln2 = 两个『唯一』之间的换算，两侧各自天然，换算不天然")
