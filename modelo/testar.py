"""Testes com regras definidas antes de olhar o resultado. Nenhum peso foi ajustado aos dados."""
import numpy as np, pandas as pd, sys
from painel import D
P=pd.read_pickle("/tmp/painel.pkl"); pr=pd.read_pickle("/tmp/precos.pkl"); TR,ibov=pr["TR"],pr["ibov"]
CUSTO=.003; ALUGUEL=.06
fins=sorted(P.data.unique()); M=TR.ffill().reindex(fins)     # depois da última negociação fica parado (caixa)
cd=pd.read_parquet(D/"cdi.parquet"); cdi=pd.Series(cd.valor.astype(float).values/100,index=pd.to_datetime(cd.data,dayfirst=True)).sort_index(); cdi=cdi[~cdi.index.duplicated()]
CD=(1+cdi).cumprod().reindex(fins,method="ffill"); IB=ibov.reindex(fins,method="ffill")
P["minliq"]=2e6/1.055**((pd.Timestamp("2026-12-01")-P.data).dt.days/365.25)
U=P[P.lucro12.notna()&P.mom.notna()&np.isfinite(P.mom)&(P.liq1>=P.minliq)&(P.pl>0)&P.vol.notna()&P.mom.notna()&(P.mcap/P.pl).between(.03,100)].copy()
pc=lambda s:s.replace([np.inf,-np.inf],np.nan).rank(pct=True)
def comb(*x):
    d=pd.concat(x,axis=1); return (.5+(d.mean(axis=1)-.5)*np.sqrt(d.notna().sum(axis=1)/d.shape[1])).fillna(.5)
def mes(d):
    d=d.copy(); nf=~d.fin; ev=(d.mcap+d.divida.fillna(0)-d.caixa.fillna(0)).clip(lower=d.mcap*.1)
    d["ep"]=d.lucro12/d.mcap; d["bp"]=d.pl/d.mcap; d["ey"]=(d.ebit12/ev).where(nf); d["roe"]=d.lucro12/d.pl; d["pvp"]=1/d.bp; d["dpl"]=(d.divida/d.pl).where(nf)
    d["valor"]=comb(pc(d.ep),pc(d.ey),pc(d.bp))
    d["qualidade"]=comb(pc(d.roe.clip(-1,.6)),pc(((d.cfo12-d.lucro12)/d.ativo).where(nf)),pc(-d.dpl))
    d["tendencia"]=comb(pc(d.mom),pc(d.mm200))
    d["melhora"]=comb(pc((d.lucro12-d.lucro12_1a)/d.ativo),pc(((d.receita12/d.receita12_1a)-1).where(d.receita12_1a>0)))
    d["nota"]=d[["valor","qualidade","tendencia","melhora"]].mean(axis=1)
    # preço justo: as mesmas 4 contas do site, expressas como justo/preço
    y=np.log(d.pvp.clip(.1,20)); cr=((d.receita12/d.receita12_3a).where(d.receita12_3a>0)**(1/3)-1).replace([np.inf,-np.inf],np.nan).fillna(0).clip(-.1,.3)
    X=np.column_stack([np.ones(len(d)),d.roe.clip(-.2,.4),cr]); w=np.ones(len(d))
    for _ in range(20):
        b=np.linalg.lstsq(X*w[:,None]**.5,y*w**.5,rcond=None)[0]; e=(y-X@b).values; w=np.minimum(1,1.345*1.4826*np.median(np.abs(e))/np.maximum(np.abs(e),1e-9))
    e=pd.DataFrame(index=d.index); e["pares"]=np.exp(X@b)/d.pvp if b[1]>0 else np.nan
    al=((d.roe.clip(upper=.4)+.16)/2-.06)/.10; e["rent"]=al.where(al>0)/d.pvp
    pe=(1/d.ep).where(d.ep>0); ee=(1/d.ey).where(d.ey>0); md=lambda s:s.groupby(d.fin).transform("median")
    e["lucro"]=pd.concat([md(pe)/pe,md(ee)/ee],axis=1).mean(axis=1).where(pe.notna()); e["graham"]=np.sqrt(22.5/(pe*d.pvp))
    bas=e.notna().sum(axis=1)>=3; j=e.median(axis=1).where(bas); d["desc"]=1-1/j; d["afavor"]=(e>1).sum(axis=1)
    d["barata"]=(d.desc>=.25)&(d.afavor>=3); liqc=(d.ac/d.pc).where(nf)
    d["motivo"]=(d.roe<.08)|(cr<0)|(pe<3)|(d.mm200<-.2)|(d.vol>.65)|(d.dpl>2)|(liqc<.8)|((d.lucro12>d.ebit12)&nf&(d.ebit12>0))
    d["sub"]=d.barata&~d.motivo; d["armad"]=d.barata&d.motivo; return d
U=pd.concat([mes(g) for _,g in U.groupby("data")])
ix={t:i for i,t in enumerate(fins)}; A=M.to_numpy(); col={c:i for i,c in enumerate(M.columns)}
ci=U.papel.map(col).to_numpy(); ti=U.data.map(ix).to_numpy()
for h in(1,3,6,12):
    k=np.minimum(ti+h,len(fins)-1); r=A[k,ci]/A[ti,ci]-1; U[f"f{h}"]=np.where(ti+h<len(fins),r,np.nan); U[f"x{h}"]=U[f"f{h}"]-U.groupby("data")[f"f{h}"].transform("mean")
U.to_pickle("/tmp/U.pkl")
def nw(s,l):
    s=pd.Series(s).dropna(); n=len(s); e=s-s.mean(); v=(e@e)/n
    for k in range(1,l+1): v+=2*(1-k/(l+1))*(e.values[k:]@e.values[:-k])/n
    return s.mean()/np.sqrt(v/n)
if __name__=="__main__":
    print("universo por mês",U.groupby(U.data.dt.year).size().div(12).round().to_dict())
    print("\n1) PODER DE ORDENAR (correlação de postos média; t corrigido)")
    for s in("desc","valor","qualidade","tendencia","melhora","nota"):
        l=[]
        for h in(1,3,6,12):
            c=U.dropna(subset=[s,f"f{h}"]).groupby("data").apply(lambda g:g[s].corr(g[f"f{h}"],method="spearman"),include_groups=False); m=c.index<pd.Timestamp("2019-07-01")
            l.append(f"{h}m {c.mean():+.3f} (t {nw(c,h):+.1f}; {c[m].mean():+.3f}/{c[~m].mean():+.3f})")
        print(f"{s:10}"," | ".join(l))
    print("\n2) FAIXAS por nota: excesso anualizado sobre a média, 1 mês"); 
    for s in("nota","desc"):
        q=U.dropna(subset=[s]).copy(); q["dz"]=q.groupby("data")[s].transform(lambda x:pd.qcut(x.rank(method="first"),10,labels=False)); print(s,(q.groupby(["data","dz"]).x1.mean().groupby("dz").mean()*1200).round(1).tolist())
    print("\n3) REGRAS DO SITE (excesso sobre a média do universo)")
    for s in("sub","armad","barata"):
        for h in(3,6,12):
            c=U[U[s]].groupby("data")[f"x{h}"].mean().dropna(); print(s,f"{h}m: {c.mean()*100:+.1f}% (t {nw(c,h):+.1f}), meses {len(c)}, n médio {U[U[s]].groupby('data').size().mean():.0f}, 1ª/2ª metade {c[c.index<'2019-07-01'].mean()*100:+.1f}/{c[c.index>='2019-07-01'].mean()*100:+.1f}")
