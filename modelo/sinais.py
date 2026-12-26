"""Refaz a simulação completa da regra buy/manter/sell e grava os sinais do mês para o site."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import carteiras as K
from testar import nw
def detalhar(compra,mantem):
    tem=set(); hist=[]
    for t in K.fins:
        if t<pd.Timestamp("2012-06") or t not in K.G: continue
        g=K.G[t]; c=set(g.index[compra(g)]); m={p for p in tem if p in g.index and mantem(g)[p]}
        hist.append((t,c,m-c,tem-c-m)); tem=c|m
    return hist
def motivo(p,g):
    if p not in g.index: return "saiu da lista (pouca negociação ou sem balanço recente)"
    l=g.loc[p]
    if l.pos<=.6: return "nota caiu para fora das 40% melhores"
    if not l.desc>0: return "não está mais abaixo do preço justo"
    return "saiu da regra"
if __name__=="__main__":
    u=K.univ(); I=K.idx(K.T.IB); C=K.idx(K.T.CD); B=K.simular(K.decl,K.mdecl)
    K.linha("modelo",B,u)
    for k in(5,21): K.linha(f"atraso {k}",K.simular(K.decl,K.mdecl,atraso=k),K.univ(k))
    K.linha("custo 1%",K.simular(K.decl,K.mdecl,custo=.01),u); d=lambda f:(lambda g:f(g)&(g.liq1>10*g.minliq)); K.linha("só líquidas",K.simular(d(K.decl),d(K.mdecl)),u)
    ei=B-I; ec=B-C; print("vs Ibov",round(ei.mean()*1200,1),"t",round(nw(ei,3),1),"| vs CDI",round(ec.mean()*1200,1),"t",round(nw(ec,3),1)); an=pd.DataFrame(dict(m=B,u=u,i=I,c=C)); print(((1+an).groupby(an.index.year).prod()-1).mul(100).round(0).T.to_string())
    h=detalhar(K.decl,K.mdecl); t,c,m,s=h[-1]; g=K.G[t]
    if len(g)<100 or (pd.Timestamp.today()-t).days>45: sys.exit(f"dados insuficientes: {len(g)} ações em {t.date()}")
    L=lambda p:dict(papel=p,nome=str(g.nome.get(p,"")).title(),pos=round(float(g.pos[p])*100) if p in g.index else None,**{k:round(float(g[k][p])*100) if p in g.index else None for k in("valor","qualidade","tendencia","melhora")})
    ordem=lambda x:sorted(x,key=lambda p:-(g.pos.get(p,0)))
    r=lambda s:dict(ganho=float((1+s).prod()**(12/len(s))-1),vol=float(s.std()*12**.5),queda=float(((1+s).cumprod()/(1+s).cumprod().cummax().clip(lower=1)-1).min()))
    ex=B-u; S=dict(Modelo=B,**{"Média das ações":u,"Ibovespa":I,"CDI":C})
    J=dict(data=str(t.date()),universo=len(g),buy=[L(p) for p in ordem(c)],manter=[L(p) for p in ordem(m)],sell=[dict(papel=p,motivo=motivo(p,g)) for p in sorted(s)],
      resumo={k:r(v) for k,v in S.items()},curva=dict(d=[str(K.fins[K.fins.index(B.index[0])-1])[:10]]+[str(x)[:10] for x in B.index],s={k:[100]+((1+v).cumprod()*100).round(1).tolist() for k,v in S.items()}),
      exc=float(ex.mean()*12),t=float(nw(ex,3)),exc_ibov=float(ei.mean()*12),t_ibov=float(nw(ei,3)),meses=len(B),anos_acima=int(((1+B).groupby(B.index.year).prod()>(1+I).groupby(I.index.year).prod()).sum()),anos=int(B.index.year.nunique()))
    out=Path(__file__).parents[1]/"docs"/"sinais.json"; out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(J,ensure_ascii=False))
    print(t.date(),"BUY",[x["papel"] for x in J["buy"]],"\nMANTER",[x["papel"] for x in J["manter"]],"\nSELL",[(x["papel"],x["motivo"]) for x in J["sell"]]); print({k:v for k,v in J.items() if k in("exc","t","exc_ibov","t_ibov","anos_acima","anos")})
