"""Monta o painel mensal ponto-no-tempo: cada linha usa só o que já era público naquele fim de mês."""
import re
from pathlib import Path
import numpy as np, pandas as pd
D=Path(__file__).parent/"dados"
MANUAL={"BBTG":"30.306.294/0001-45","BPAC":"30.306.294/0001-45","CSNA":"33.042.730/0001-04","AMAR":"61.189.288/0001-89",
"KROT":"02.800.026/0001-40","TBLE":"02.474.103/0001-19","IMCH":"17.314.329/0001-20","PARC":"42.278.473/0001-03","CMIN":"08.902.291/0001-15",
"BPNM":"59.285.411/0001-13","HRTP":"10.629.105/0001-68","LLXL":"08.741.499/0001-08","MBRF":"03.853.896/0001-40","GETI":"02.998.609/0001-27",
"AEDU":"04.310.392/0001-46","AMBV":"02.808.708/0001-07","AMIL":"36.461.242/0001-20","ARTR":"02.919.555/0001-67","OHLB":"02.919.555/0001-67",
"AUTM":"59.104.513/0001-95","BEMA":"82.373.077/0001-71","BISA":"07.700.557/0001-84","CNFB":"60.882.628/0001-90","CRUZ":"33.009.911/0001-39",
"CTIP":"09.358.105/0001-91","DAYC":"62.232.889/0001-90","DMMO":"08.926.302/0001-05","OGXP":"08.926.302/0001-05","DROG":"61.585.865/0001-51",
"MPXE":"04.423.567/0001-21","RAIA":"60.605.664/0001-06","RDCD":"01.425.787/0001-04","RUMO":"02.387.241/0001-60","SMLE":"15.912.764/0001-20",
"TAMM":"01.832.635/0001-18","TCSL":"02.558.115/0001-21","TMAR":"33.000.118/0001-79","VIVO":"02.558.074/0001-73"}
POR_NOME={"BRPR":"^BR PROPERTIES","BRIN":"BRASIL INSURANCE|ALPER","ALLL":"^ALL.*AM[EÉ]RICA LATINA|RUMO LOG.*OPERADORA","ABRE":"^ABRIL EDUC|SOMOS EDUC","BICB":"IND(USTRIAL)? E? ?COM.*BANCO|BCO IND.*COM|CHINA CONSTRUCTION","ECOD":"VANGUARDA AGRO|^TERRA SANTA","VAGR":"VANGUARDA AGRO|^TERRA SANTA","FFTL":"VALE FERTILIZ","BRTO":"^OI S","TLPP":"TELEF[OÔ]NICA BRASIL","PRTX":"^PORTX","CCIM":"CAMARGO CORR[EÊ]A DESENV","UOLL":"UNIVERSO ONLINE","TNLP":"TELE NORTE LESTE"}
def mapa_codigos(verboso=False):
    c=pd.read_parquet(D/"codigos.parquet").dropna(subset="Codigo_Negociacao")
    c["p"]=c.Codigo_Negociacao.str.upper().str.replace(r"[^A-Z0-9]","",regex=True); c=c[c.p.str.match(r"^[A-Z][A-Z0-9]{3}\d")]
    m=c.groupby(c.p.str[:4]).CNPJ_Companhia.agg(lambda s:s.mode()[0]).to_dict()
    i=pd.read_parquet(D/"indice.parquet"); i=i.groupby("CNPJ_CIA").DENOM_CIA.agg(lambda s:" / ".join(sorted(set(s)))); nome=i
    m.update(MANUAL)
    for p,r in POR_NOME.items():
        a=[k for k,v in i.items() if any(re.search(r,n) for n in v.split(" / "))]
        if verboso: print(p,[(k,i[k][:50]) for k in a])
        if a and p not in m: m[p]=a[0]
    if verboso:
        for p,k in MANUAL.items(): print(p,k,str(i.get(k))[:60])
    return m,nome
# ───────── balanços → indicadores por documento
def documentos():
    x=pd.read_parquet(D/"contas.parquet")
    for c in("CNPJ_CIA","DT_REFER","VERSAO","doc","dem","ORDEM_EXERC","DT_INI_EXERC","DT_FIM_EXERC","CD_CONTA","DS_CONTA"): x[c]=x[c].astype(object)
    i=pd.read_parquet(D/"indice.parquet"); i=i.groupby(["CNPJ_CIA","DT_REFER","doc","VERSAO"]).DT_RECEB.min().rename("receb").reset_index()
    K=["CNPJ_CIA","DT_REFER","doc"]; at=x.ORDEM_EXERC.str.startswith("ÚL")
    v=x.groupby(K).VERSAO.max().reset_index().merge(i,on=K+["VERSAO"],how="left").set_index(K)
    bp=x[x.dem.isin(["BPA","BPP"])]
    def conta(d,c): return d[d.CD_CONTA==c].drop_duplicates(K,keep="last").set_index(K).VL_CONTA
    o=pd.DataFrame(index=v.index); o["receb"]=pd.to_datetime(v.receb)
    o["ativo"]=conta(bp,"1"); o["caixa"]=conta(bp,"1.01.01").fillna(0).add(conta(bp,"1.01.02"),fill_value=0)
    o["ac"]=conta(bp,"1.01"); o["pc"]=conta(bp,"2.01")
    o["divida"]=conta(bp,"2.01.04").add(conta(bp,"2.02.01"),fill_value=0)
    pl=bp[(bp.dem=="BPP")&bp.CD_CONTA.str.match(r"^2\.\d\d$")&bp.DS_CONTA.str.contains("Patrim[oô]nio L[ií]quido",case=False,regex=True)]
    o["pl"]=pl.drop_duplicates(K,keep="last").set_index(K).VL_CONTA
    dre=x[x.dem=="DRE"].copy(); dre["ini"]=pd.to_datetime(dre.DT_INI_EXERC); dre["fim"]=pd.to_datetime(dre.DT_FIM_EXERC)
    dre["atual"]=dre.ORDEM_EXERC.str.startswith("ÚL"); dre["dias"]=(dre.fim-dre.ini).dt.days
    n1=dre.CD_CONTA.str.match(r"^3\.\d\d$")&(dre.CD_CONTA!="3.99")
    luc=dre[n1&dre.DS_CONTA.str.contains(r"Lucro.*(?:Per[ií]odo|Exerc[ií]cio)|Preju[ií]zo.*Per[ií]odo",case=False,regex=True)].sort_values("CD_CONTA")
    dfc=x[x.dem.isin(["DFC_MI","DFC_MD"])&(x.CD_CONTA=="6.01")].copy(); dfc["ini"]=pd.to_datetime(dfc.DT_INI_EXERC); dfc["fim"]=pd.to_datetime(dfc.DT_FIM_EXERC); dfc["atual"]=dfc.ORDEM_EXERC.str.startswith("ÚL"); dfc["dias"]=(dfc.fim-dfc.ini).dt.days
    lpa=dre[dre.CD_CONTA.str.startswith("3.99.01.")&(dre.VL_CONTA!=0)]
    for nome,d in dict(lucro=luc,receita=dre[dre.CD_CONTA=="3.01"],ebit=dre[dre.CD_CONTA=="3.05"],cfo=dfc,lpa=lpa).items():
        for a,s in((True,""),(False,"_ant")):
            e=d[d.atual==a].sort_values("dias").drop_duplicates(K,keep="last").set_index(K)   # acumulado do ano = período mais longo
            o[nome+s]=e.VL_CONTA
            if nome=="receita" and a: o["ini"]=e.ini; o["dias"]=e.dias
            if nome=="lucro" and a: o["ini"]=o.get("ini",pd.Series(index=o.index,dtype="datetime64[ns]")).fillna(e.ini) if "ini" in o else e.ini; o["dias"]=o["dias"].fillna(e.dias) if "dias" in o else e.dias
    o=o.reset_index(); o["ref"]=pd.to_datetime(o.DT_REFER); o=o[o.receb.notna()]
    # 12 meses = acumulado + último ano fechado − mesmo acumulado do ano anterior
    an=o[(o.doc=="DFP")&(o.dias>300)][["CNPJ_CIA","ref","receb","lucro","receita","ebit","cfo"]].rename(columns=lambda c:"a_"+c if c not in("CNPJ_CIA",) else c)
    o["fecha"]=o.ini-pd.Timedelta(days=1)
    o=o.merge(an,left_on=["CNPJ_CIA","fecha"],right_on=["CNPJ_CIA","a_ref"],how="left")
    anual=(o.dias>300)
    for c in("lucro","receita","ebit","cfo"): o[c+"12"]=np.where(anual,o[c],o[c]+o["a_"+c]-o[c+"_ant"])
    o["disp"]=np.where(anual,o.receb,np.maximum(o.receb,o.a_receb.fillna(o.receb))); o["disp"]=pd.to_datetime(o.disp)
    o=o.sort_values(["CNPJ_CIA","ref","doc"])
    # um ano antes: comparação de lucro e receita, com o que era conhecido
    p=o[["CNPJ_CIA","ref","lucro12","receita12","disp"]].copy(); 
    for k in(1,3):
        q=p.copy(); q["ref"]=(q.ref+pd.DateOffset(years=k))+pd.offsets.MonthEnd(0); q=q.drop_duplicates(["CNPJ_CIA","ref"],keep="last")
        q=q.rename(columns={"lucro12":f"lucro12_{k}a","receita12":f"receita12_{k}a","disp":f"disp_{k}a"})
        o["refm"]=o.ref+pd.offsets.MonthEnd(0); o=o.merge(q,left_on=["CNPJ_CIA","refm"],right_on=["CNPJ_CIA","ref"],how="left",suffixes=("","_x")).drop(columns=["ref_x"])
        atras=o[f"disp_{k}a"]>o.disp; o.loc[atras,[f"lucro12_{k}a",f"receita12_{k}a"]]=np.nan
    return o
# ───────── número de ações
def acoes(docs):
    f=pd.read_parquet(D/"fre.parquet"); i=f[f.arquivo=="fre_cia_aberta"][["ID_DOC","DT_RECEB"]].drop_duplicates("ID_DOC")
    c=f[f.arquivo=="fre_cia_aberta_capital_social"].merge(i.rename(columns={"ID_DOC":"ID_Documento","DT_RECEB":"receb"}),on="ID_Documento",how="left",suffixes=("_v",""))
    c=c[c.Tipo_Capital.isin(["Capital Integralizado","Capital Emitido","Capital Subscrito"])]
    c["ON"]=pd.to_numeric(c.Quantidade_Acoes_Ordinarias); c["PN"]=pd.to_numeric(c.Quantidade_Acoes_Preferenciais).fillna(0)
    c=c[(c.ON+c.PN)>0].sort_values("Data_Autorizacao_Aprovacao").drop_duplicates("ID_Documento",keep="last")
    a=c[["CNPJ_Companhia","receb","ON","PN"]].rename(columns={"CNPJ_Companhia":"CNPJ_CIA"}); a["fonte"]="fre"
    k=pd.read_parquet(D/"capital.parquet"); ix=pd.read_parquet(D/"indice.parquet")[["CNPJ_CIA","DT_REFER","VERSAO","doc","DT_RECEB"]]
    k=k.merge(ix,on=["CNPJ_CIA","DT_REFER","VERSAO","doc"]); k["ON"]=pd.to_numeric(k.QT_ACAO_ORDIN_CAP_INTEGR); k["PN"]=pd.to_numeric(k.QT_ACAO_PREF_CAP_INTEGR).fillna(0)
    k=k[["CNPJ_CIA","DT_RECEB","ON","PN"]].rename(columns={"DT_RECEB":"receb"}); k["fonte"]="cap"
    a=pd.concat([a,k[(k.ON+k.PN)>0]]); a["receb"]=pd.to_datetime(a.receb); return a.dropna(subset="receb").sort_values("receb")
# ───────── preços
def juntar_renomeadas(q):
    """KROT3 -> COGN3: mesma empresa e classe, uma termina quando a outra começa, preço contínuo."""
    m,_=mapa_codigos(); g=q.sort_values("data").groupby("papel").agg(a=("data","min"),b=("data","max"),p0=("preco","first"),p1=("preco","last"),n=("data","size"))
    g["cn"]=[m.get(p[:4]) for p in g.index]; g["cl"]=[p[4:] for p in g.index]; novo={}
    for (_,_),h in g.dropna(subset="cn").groupby(["cn","cl"]):
        h=h.sort_values("a")
        for o in h.index:
            c=h[(h.a>h.b[o])&(h.a<=h.b[o]+pd.Timedelta(days=12))&(h.p0/h.p1[o]).between(.75,1.33)]
            if len(c): novo[o]=c.index[0]
    def fim(p):
        while p in novo: p=novo[p]
        return p
    r={p:fim(p) for p in novo}; print("renomeadas",len(r),r); q["papel"]=q.papel.replace(r); return q
def precos():
    q=pd.read_parquet(D/"cotacoes.parquet"); q["papel"]=q.papel.astype(str)
    q=juntar_renomeadas(q)
    b=q.pivot_table(index="data",columns="papel",values="preco",aggfunc="last").astype(float); v=q.pivot_table(index="data",columns="papel",values="volume",aggfunc="sum")
    dis=q.pivot_table(index="data",columns="papel",values="dis",aggfunc="last"); 
    y=pd.read_parquet(D/"yahoo_adj.parquet").astype(float); y.columns=[c.replace(".SA","") for c in y.columns]; y.index=pd.to_datetime(y.index).tz_localize(None); ibov=y.pop("^BVSP").dropna()
    sp=pd.read_parquet(D/"yahoo_splits.parquet"); sp.columns=["data","papel","fator"]; sp["papel"]=sp.papel.str.replace(".SA",""); sp["data"]=pd.to_datetime(sp.data).dt.tz_localize(None)
    y=y[[c for c in y if c in b]].reindex(b.index)
    # desdobramentos: salto grande de preço no mesmo dia em que a B3 muda o número de distribuição
    bf=b.ffill(); r=bf/bf.shift(1); mud=(dis.ffill()!=dis.ffill().shift(1))&b.notna()
    salto=((r<0.67)|(r>1.7))&mud
    extremo=((r<0.15)|(r>5))
    f=(1/r).where(salto|extremo,1.0).fillna(1.0)
    return b,v,y,ibov,f,sp
if __name__=="__main__":
    mapa_codigos(True); d=documentos(); d.to_pickle("/tmp/docs.pkl"); print(d.shape)
    s=d[d.CNPJ_CIA=="33.000.167/0001-01"][["ref","doc","receb","disp","lucro12","receita12","ebit12","cfo12","pl","divida","caixa","lucro12_1a"]].tail(6); print(s.to_string())
    for k,n in(("60.872.504/0001-23","ITUB"),("84.429.695/0001-11","WEGE")): print(n,d[d.CNPJ_CIA==k][["ref","receb","lucro12","receita12","ebit12","pl"]].tail(3).to_string())
    print(d[["lucro12","receita12","ebit12","cfo12","pl","lpa"]].notna().mean())
    a=acoes(d); a.to_pickle("/tmp/acoes.pkl"); print(a.fonte.value_counts())
    # consistência ações x lucro por ação
    m=pd.merge_asof(d[d.lpa.notna()&(d.dias>300)].sort_values("receb"),a.sort_values("receb"),on="receb",by="CNPJ_CIA"); rz=(m.lucro/m.lpa)/(m.ON+m.PN)
    print("razão lucro/LPA ÷ ações",rz.abs().describe(percentiles=[.05,.1,.25,.5,.75,.9,.95]).to_string())
