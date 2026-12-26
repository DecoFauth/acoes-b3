import numpy as np, pandas as pd
import testar as T
from testar import nw
U=pd.read_pickle("/tmp/U.pkl"); fins=T.fins; full=T.TR.ffill()
def precos_atraso(k):   # negocia k pregões depois do sinal
    ix=full.index.get_indexer(fins); return full.iloc[np.minimum(ix+k,len(full)-1)].set_axis(fins)
def pr_(d): return d.rank(pct=True)
U["pos"]=U.groupby("data").nota.rank(pct=True)
G={t:g.set_index("papel") for t,g in U.groupby("data")}
def simular(compra,mantem,custo=T.CUSTO,atraso=1,ini="2012-06",nmin=5,sinal=1,aluguel=0.,col="pos",maxn=None):
    M=precos_atraso(atraso); w=pd.Series(dtype=float); R=[];ns=[];tv=[]
    for a,b in zip(fins[:-1],fins[1:]):
        if a<pd.Timestamp(ini): continue
        g=G[a]; c=g.index[compra(g)]; k=[p for p in w.index if p in g.index and mantem(g).get(p,False)]
        n=list(dict.fromkeys(list(k)+list(c)))
        if maxn: n=list(g.loc[n].sort_values(col,ascending=sinal<0).index[:maxn])
        cx=T.CD[b]/T.CD[a]-1
        if len(n)==0: novo=pd.Series(dtype=float)
        else: novo=pd.Series(1/max(len(n),nmin),index=n)
        giro=novo.sub(w,fill_value=0).abs().sum(); ret=(M.loc[b,novo.index]/M.loc[a,novo.index]-1).fillna(0) if len(n) else pd.Series(dtype=float)
        if sinal>0: x=(novo*ret).sum()+(1-novo.sum())*cx-giro*custo
        else: x=(novo*(-ret)).sum()-giro*custo-novo.sum()*aluguel/12      # resultado do short, sem contar CDI da garantia
        R.append((b,x)); ns.append(len(n)); tv.append(giro/2); w=novo*(1+ret) if len(n) else novo; w=w/w.sum()*novo.sum() if len(w) and w.sum()>0 else w
    s=pd.Series(dict(R)); s.attrs=dict(n=np.mean(ns),giro=np.mean(tv)*12); return s
def univ(atraso=1,ini="2012-06"):
    M=precos_atraso(atraso); return pd.Series({b:(M.loc[b,G[a].index]/M.loc[a,G[a].index]-1).mean() for a,b in zip(fins[:-1],fins[1:]) if a>=pd.Timestamp(ini)})
def idx(S): return pd.Series({b:S[b]/S[a]-1 for a,b in zip(fins[:-1],fins[1:]) if a>=pd.Timestamp("2012-06")})
def linha(nm,s,bench=None):
    c=(1+s).cumprod(); a=c.iloc[-1]**(12/len(s))-1; dd=(c/c.cummax().clip(lower=1)-1).min(); t=""
    if bench is not None:
        e=s-bench; m=e.index<pd.Timestamp("2019-07-01"); t=f" | sobre a média {e.mean()*1200:+5.1f}pp (t {nw(e,3):+.1f}) metades {e[m].mean()*1200:+.1f}/{e[~m].mean()*1200:+.1f}"
    print(f"{nm:34} {a*100:6.1f}%aa vol {s.std()*12**.5*100:4.0f}% queda {dd*100:4.0f}%{t}"+(f" | n {s.attrs['n']:.0f} giro {s.attrs['giro']:.1f}x" if s.attrs else ""))
top=lambda g:g.pos>.9; m40=lambda g:g.pos>.6
decl=lambda g:(g.pos>.9)&(g.valor>.5)&(g.qualidade>.5)&(g.mm200>-.2); mdecl=lambda g:(g.pos>.6)&(g.desc.fillna(0)>0)
short=lambda g:(g.pos<=.1)&(g.valor<.5)&(g.melhora<.5)&(g.mm200<0)&(g.liq1>5*g.minliq); mshort=lambda g:(g.pos<=.4)&(g.liq1>5*g.minliq)
if __name__=="__main__":
    u=univ(); I=idx(T.IB); C=idx(T.CD)
    linha("CDI",C); linha("Ibovespa",I,u); linha("Média do universo",u)
    A=simular(top,m40); B=simular(decl,mdecl); linha("A) top 10%, sai do top 40%",A,u); linha("B) regra completa que descrevi",B,u)
    linha("Site hoje (subvalorizadas)",simular(lambda g:g["sub"],lambda g:g["sub"]),u); linha("Só preço justo: 10% mais barato",simular(lambda g:pr_(g.desc)>.9,lambda g:pr_(g.desc)>.6),u); linha("Só tendência top 10%",simular(lambda g:pr_(g.tendencia)>.9,lambda g:pr_(g.tendencia)>.6),u)
    linha("piores 10% (comprado)",simular(lambda g:g.pos<=.1,lambda g:g.pos<=.4,custo=0),u)
    print("\nSHORT (resultado sobre o valor vendido)"); 
    for al in(.0,.06,.15):
        s=simular(short,mshort,sinal=-1,aluguel=al,nmin=5); linha(f"short completo, aluguel {al:.0%}",s)
    S=simular(short,mshort,sinal=-1,aluguel=.06); 
    q=simular(lambda g:(g.pos<=.1)&(g.liq1>5*g.minliq),mshort,sinal=-1,aluguel=.06); linha("short só 10% piores líquidas",q)
    print("  meses positivos",(S>0).mean().round(2),"pior mês",S.min().round(3)); linha("A + 30% short",A+.3*S,u)
    hedge=lambda s:s+I.reindex(s.index)   # short da ação + comprado em Ibovespa = habilidade pura
    h=hedge(S); print(f"  short descontado o mercado: {h.mean()*1200:+.1f}pp/ano t {nw(h,3):+.1f}")
    print("\nTENTANDO DERRUBAR (A)")
    for k in(0,1,5,21): x=simular(top,m40,atraso=k); linha(f"negocia {k} pregões depois",x,univ(k))
    for c in(.006,.01): linha(f"custo {c:.1%} por operação",simular(top,m40,custo=c),u)
    big=lambda f:(lambda g:f(g)&(g.liq1>10*g.minliq)); ub=pd.Series({b:(precos_atraso(1).loc[b,x]/precos_atraso(1).loc[a,x]-1).mean() for a,b in zip(fins[:-1],fins[1:]) if a>=pd.Timestamp("2012-06") for x in [G[a].index[G[a].liq1>10*G[a].minliq]]}); 
    for g in G.values(): m=g.liq1>10*g.minliq; g["posb"]=g.nota.where(m).rank(pct=True)
    linha("só ações > R$20 mi/dia",simular(lambda g:g.posb>.9,lambda g:g.posb>.6),ub)
    rng=np.random.default_rng(0); 
    for g in G.values(): g["rnd"]=rng.random(len(g))
    linha("placebo: nota sorteada",simular(lambda g:g.rnd>.9,lambda g:g.rnd>.6),u)
    e=A-u; print("\npor ano, A − média:",(e.groupby(e.index.year).sum()*100).round(0).to_dict()); print("A − Ibov:",((A-I).groupby(A.index.year).sum()*100).round(0).to_dict())
    print("concentração: sem os 5 melhores meses",round((e.sum()-e.nlargest(5).sum())/len(e)*1200,1),"pp/ano")
    t=fins[-1]; g=G[t].sort_values("pos",ascending=False); print("\nHOJE",t.date(),"compra:",g.index[top(g)].tolist(),"\nshort:",g.index[short(g)].tolist())
