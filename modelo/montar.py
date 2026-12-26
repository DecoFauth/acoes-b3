import numpy as np, pandas as pd
from painel import *
FIN=("Bancos","Seguradoras","Intermediação Financeira","Bolsas de Valores","Crédito Imobiliário","Arrendamento","Securitização","Factoring")
def escala_acoes(a,docs):
    """Muita empresa informa ações em milhares. Corrige comparando com lucro ÷ lucro por ação e com a mediana da própria empresa."""
    a=a.copy(); a["tot"]=a.ON+a.PN
    e=docs[docs.lpa.notna()&(docs.lpa.abs()>1e-6)&(docs.lucro.abs()>0)].assign(imp=lambda d:(d.lucro/d.lpa)); e=e[e.imp>1e5]
    # LPA às vezes vem por mil ações: mediana por empresa em janelas
    a=pd.merge_asof(a.sort_values("receb"),e[["CNPJ_CIA","receb","imp"]].sort_values("receb"),on="receb",by="CNPJ_CIA",direction="nearest")
    fre=a[a.fonte=="fre"].groupby("CNPJ_CIA").tot.median(); ref=a.CNPJ_CIA.map(fre).fillna(a.imp)
    k=np.round(np.log10(ref/a.tot)/3); k=k.where(a.fonte=="cap",0).fillna(0).clip(-2,2); mult=10.0**(3*k)
    a["ON"]*=mult; a["PN"]*=mult; a["tot"]*=mult
    # descarta valor que destoa (>1,5x) tanto do anterior quanto do seguinte: erro de digitação na fonte
    a=a.sort_values(["CNPJ_CIA","receb"])
    for _ in range(3):
        l=np.log(a.tot); g=l.groupby(a.CNPJ_CIA); x=(l-g.shift(1)); z=(l-g.shift(-1))
        a=a[~((x.abs()>.4)&(z.abs()>.4)&(np.sign(x)==np.sign(z)))]
    return a
def main():
    docs=pd.read_pickle("/tmp/docs.pkl"); a=escala_acoes(pd.read_pickle("/tmp/acoes.pkl"),docs)
    m,nome=mapa_codigos(); cad=pd.read_parquet(D/"cadastro.parquet").drop_duplicates("CNPJ_CIA",keep="last").set_index("CNPJ_CIA").SETOR_ATIV
    b,v,y,ibov,f,sp=precos()
    b=b[[c for c in b if c[:4] in m]]; v=v[b.columns]; f=f[b.columns]
    bf=b.ffill(limit=10)
    # fator de desdobramento acumulado: Yahoo quando existe, senão detecção
    F=f.copy(); temy=set(sp.papel)|set(y.columns)
    for p in b.columns:
        if p in temy and p in y.columns:
            F[p]=1.0
            for r in sp[sp.papel==p].itertuples():
                i=b.index.searchsorted(r.data)
                if i<len(b): F.iloc[i,F.columns.get_loc(p)]*=r.fator
    CF=F.cumprod()
    # preço ajustado: Yahoo (com dividendos) onde há; senão bruto × desdobramentos
    adj=(bf*f.cumprod())
    ry=y.ffill(limit=10).pct_change(fill_method=None); rb=adj.pct_change(fill_method=None)
    r=ry.reindex(columns=b.columns)
    # Yahoo sem o ajuste de um desdobramento/grupamento, ou com ajuste no dia errado: fica com a B3
    dif=(r-rb).abs(); ruim=(dif>.35)
    print("dias em que o Yahoo destoa da B3:",int(ruim.sum().sum())); r=r.where(r.notna()&~ruim,rb)
    r=r.where((r<2)&(r>-.9),rb.where((rb<2)&(rb>-.9),0.0)).where(bf.notna())
    TR=(1+r.fillna(0)).cumprod().where(bf.notna())
    # mês corrente só entra depois de 10 pregões
    u=b.index[-1]; n=(b.index.to_period("M")==u.to_period("M")).sum()
    if n<10: b,v,f,bf,F,CF,r,rb,TR=[x.iloc[:-n] for x in(b,v,f,bf,F,CF,r,rb,TR)]
    fins=pd.Series(b.index,index=b.index).groupby(b.index.to_period("M")).last().tolist()
    vm=v.fillna(0).rolling(60,min_periods=40).median(); vol=r.rolling(252,min_periods=200).std()*252**.5
    mm=TR.rolling(200,min_periods=180).mean()
    cn=pd.Series({c:m[c[:4]] for c in b}); out=[]
    docs=docs[docs.pl.notna()].sort_values(["disp","ref"]); docs["ref_n"]=docs.ref
    ag={k:g for k,g in a.groupby("CNPJ_CIA")}; dg={k:g for k,g in docs.groupby("CNPJ_CIA")}
    for t in fins:
        if t<pd.Timestamp("2011-12-01"): continue
        i=b.index.get_loc(t); px=bf.iloc[i]; ok=px.index[px.notna()&(vm.iloc[i]>0)]
        for c,ps in pd.Series(ok).groupby(cn[ok].values):
            g=dg.get(c); s=ag.get(c)
            if g is None or s is None: continue
            g=g[g.disp<=t]
            if g.empty: continue
            d=g.sort_values("ref").iloc[-1]
            if (t-d.ref).days>300: continue
            s=s[s.receb<=t]
            if s.empty: continue
            s=s.iloc[-1]; ps=list(ps); liq=max(ps,key=lambda p:vm.iloc[i][p])
            on=[p for p in ps if p[4:]=="3"]; pn=sorted([p for p in ps if p[4:] in("4","5","6","7","8")],key=lambda p:-vm.iloc[i][p])
            base=(on or pn)
            if not base: continue
            po=px[on[0]] if on else px[pn[0]]; pp=px[pn[0]] if pn else po
            if on and pn and vm.iloc[i][on[0]]<vm.iloc[i][pn[0]]*.02: po=pp
            j=b.index.searchsorted(s.receb); aj=CF.iloc[i][base[0]]/CF.iloc[min(j,i)][base[0]]
            mc=(s.ON*po+s.PN*pp)*aj
            if mc/abs(d.pl or 1)<.004: mc*=1000
            out.append(dict(data=t,papel=liq,cnpj=c,mcap=mc,aj=aj,liq=sum(vm.iloc[i][p] for p in ps),liq1=vm.iloc[i][liq],preco=px[liq],vol=vol.iloc[i][liq],
              mom=TR.iloc[i-21][liq]/TR.iloc[i-252][liq]-1 if i>=252 else np.nan, mm200=TR.iloc[i][liq]/mm.iloc[i][liq]-1, rev1=TR.iloc[i][liq]/TR.iloc[i-21][liq]-1,
              **{k:d[k] for k in("ref","lucro12","receita12","ebit12","cfo12","pl","ativo","divida","caixa","ac","pc","lucro12_1a","receita12_1a","receita12_3a")}))
    P=pd.DataFrame(out); P["setor"]=P.cnpj.map(cad); P["fin"]=P.setor.fillna("").str.contains("|".join(FIN)); P["nome"]=P.cnpj.map(nome).str.split(" / ").str[-1].str[:40]
    P.to_pickle("/tmp/painel.pkl"); pd.to_pickle(dict(TR=TR,bf=bf,vm=vm,cn=cn,ibov=ibov,b=b,fins=fins),"/tmp/precos.pkl"); print(P.shape,P.groupby(P.data.dt.year).papel.nunique().to_dict())
if __name__=="__main__": main()
