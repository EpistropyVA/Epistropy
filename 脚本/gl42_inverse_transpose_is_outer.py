"""GL(4,2) 逆转置是否内自同构：穷举 20160 个 g，看有无 g 使 X^{-T} = g X g^{-1} 对两个生成元同时成立。
辖域：𝔽₂ 上 4×4 可逆阵全量；生成元 A（Singer 型）＋ B（初等转移），先验其生成全群。阳性对照：取一个真共轭，应恰命中 1（中心平凡）。
结果并排：gl42_inverse_transpose_is_outer_results.txt"""
import itertools, numpy as np
def inv2(M):
    n=len(M); A=np.concatenate([M%2,np.eye(n,dtype=int)],1)
    for c in range(n):
        p=next(r for r in range(c,n) if A[r,c]); A[[c,p]]=A[[p,c]]
        for r in range(n):
            if r!=c and A[r,c]: A[r]^=A[c]
    return A[:,n:]


def main():
    G=[]
    for bits in itertools.product((0,1),repeat=16):
        M=np.array(bits).reshape(4,4)
        if round(np.linalg.det(M))%2: G.append(M)
    assert len(G)==20160
    # 生成元：Singer 型循环 ＋ 一个初等转移（足以生成 GL(4,2)）
    A=np.array([[0,0,0,1],[1,0,0,1],[0,1,0,0],[0,0,1,0]]); B=np.eye(4,dtype=int); B[0,1]=1
    def gen_order(gens):
        seen={tuple(np.eye(4,dtype=int).flatten())}; fr=[np.eye(4,dtype=int)]
        while fr:
            nf=[]
            for X in fr:
                for g in gens:
                    Y=(X@g)%2; k=tuple(Y.flatten())
                    if k not in seen: seen.add(k); nf.append(Y)
            fr=nf
        return len(seen)
    print("<A,B> 阶", gen_order([A,B]))
    tgt=[inv2(X).T for X in (A,B)]
    hits=sum(all(np.array_equal((g@X@inv2(g))%2,T) for X,T in zip((A,B),tgt)) for g in G)
    print("满足 X^{-T}=gXg^{-1} 的 g 个数:", hits, "⟹", "外" if hits==0 else "内")
    # 阳性对照：取 h 的共轭本身，应恰中 |Z(GL)|=1 个
    h=G[777]; tgt2=[(h@X@inv2(h))%2 for X in (A,B)]
    print("阳性对照（共轭 h）命中:", sum(all(np.array_equal((g@X@inv2(g))%2,T) for X,T in zip((A,B),tgt2)) for g in G))


if __name__ == "__main__":
    main()
