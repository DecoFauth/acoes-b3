"""Baixa CVM (balanços + data de entrega + códigos), B3 (cotações, inclui deslistadas) e CDI; grava versões compactas."""
import io, re, sys, zipfile, time
from datetime import date
from pathlib import Path
import pandas as pd, requests
OUT=Path(__file__).parent/"dados"; OUT.mkdir(exist_ok=True)
CVM="https://dados.cvm.gov.br/dados/CIA_ABERTA/"
H={"User-Agent":"Mozilla/5.0"}
def baixar(u,t=4):
    for k in range(t):
        try:
            r=requests.get(u,headers=H,timeout=300)
            if r.status_code==404: print("404",u); return None
            r.raise_for_status(); return r.content
        except Exception as e: print("tentativa",k,type(e).__name__,u); time.sleep(10*(k+1))
    return None
def csv(z,n): return pd.read_csv(z.open(n),sep=";",encoding="latin1",dtype=str,quoting=3)
ANO=date.today().year
def prof(c): return c.count(".")
def balancos():
    idx,cts,cap=[],[],[]
    for doc in("DFP","ITR"):
        for a in range(2010,ANO+1):
            b=baixar(f"{CVM}DOC/{doc}/DADOS/{doc.lower()}_cia_aberta_{a}.zip")
            if not b: continue
            z=zipfile.ZipFile(io.BytesIO(b)); ns=z.namelist()
            if a in(2011,2024): print(doc,a,ns)
            i=csv(z,f"{doc.lower()}_cia_aberta_{a}.csv"); i["doc"]=doc; idx.append(i.drop(columns=["LINK_DOC"],errors="ignore"))
            for n in ns:
                if "composicao_capital" in n: c=csv(z,n); c["doc"]=doc; cap.append(c)
                m=re.search(r"_(BPA|BPP|DRE|DFC_MI|DFC_MD)_(con|ind)_",n)
                if not m: continue
                d=csv(z,n)
                if a==2024 and m[1]=="DRE": print(d.columns.tolist())
                p=d.CD_CONTA.map(prof); dem=m[1]
                if dem.startswith("BP"): d=d[(p<=1)|d.CD_CONTA.isin(["1.01.01","1.01.02","2.01.04","2.02.01"])]; d=d[d.ORDEM_EXERC.str.startswith("ÚL")]
                elif dem=="DRE": d=d[(p<=1)|d.CD_CONTA.str.startswith("3.99")]
                else: d=d[p<=1]
                d=d.assign(doc=doc,dem=dem,tipo=m[2])
                k=[c for c in["CNPJ_CIA","DT_REFER","VERSAO","doc","dem","tipo","ESCALA_MOEDA","ORDEM_EXERC","DT_INI_EXERC","DT_FIM_EXERC","CD_CONTA","DS_CONTA","VL_CONTA"] if c in d]
                cts.append(d[k])
            print(doc,a,"ok",flush=True)
    x=pd.concat(cts,ignore_index=True); x["VL_CONTA"]=pd.to_numeric(x.VL_CONTA)
    # ind só para quem não tem consolidado naquele documento
    con=set(map(tuple,x.loc[x.tipo=="con",["CNPJ_CIA","DT_REFER","doc"]].drop_duplicates().values))
    x=x[(x.tipo=="con")|pd.Series([t not in con for t in zip(x.CNPJ_CIA,x.DT_REFER,x.doc)],index=x.index)].copy()
    x.loc[x.ESCALA_MOEDA.str.upper().str.startswith("MIL")&~x.CD_CONTA.str.startswith("3.99"),"VL_CONTA"]*=1000
    for c in x.columns.drop("VL_CONTA"): x[c]=x[c].astype("category")
    x.drop(columns="ESCALA_MOEDA").to_parquet(OUT/"contas.parquet",compression="zstd",index=False)
    pd.concat(idx).to_parquet(OUT/"indice.parquet",compression="zstd",index=False)
    if cap: pd.concat(cap).to_parquet(OUT/"capital.parquet",compression="zstd",index=False)
def capital_fre():
    o=[]
    for a in range(2010,ANO+1):
        b=baixar(f"{CVM}DOC/FRE/DADOS/fre_cia_aberta_{a}.zip")
        if not b: continue
        z=zipfile.ZipFile(io.BytesIO(b))
        for n in z.namelist():
            if re.search(r"fre_cia_aberta_(capital_social|capital_social_desdobramento)_\d{4}\.csv",n) or n==f"fre_cia_aberta_{a}.csv":
                d=csv(z,n); d["arquivo"]=re.sub(r"_?\d{4}\.csv","",n)
                if a==2020: print(n,d.columns.tolist())
                o.append(d.drop(columns=["LINK_DOC"],errors="ignore"))
    pd.concat(o).to_parquet(OUT/"fre.parquet",compression="zstd",index=False)
def codigos():
    o=[]
    for a in range(2010,ANO+1):
        b=baixar(f"{CVM}DOC/FCA/DADOS/fca_cia_aberta_{a}.zip")
        if not b: continue
        z=zipfile.ZipFile(io.BytesIO(b))
        for n in z.namelist():
            if "valor_mobiliario" in n:
                d=csv(z,n); d["ano"]=a; o.append(d)
                if a==2024: print(d.columns.tolist())
    pd.concat(o).to_parquet(OUT/"codigos.parquet",compression="zstd",index=False)
    b=baixar(f"{CVM}CAD/DADOS/cad_cia_aberta.csv")
    pd.read_csv(io.BytesIO(b),sep=";",encoding="latin1",dtype=str,quoting=3).to_parquet(OUT/"cadastro.parquet",compression="zstd",index=False)
def cotacoes():
    esp=[(2,10),(10,12),(12,24),(24,27),(27,39),(39,49),(108,121),(152,170),(170,188),(210,217),(230,242),(242,245)]
    nm=["data","bdi","papel","mercado","nome","especi","preco","qtd","volume","fat","isin","dis"]; o=[]
    for a in range(2010,ANO+1):
        b=baixar(f"https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A{a}.ZIP")
        if not b: continue
        z=zipfile.ZipFile(io.BytesIO(b)); L=[]
        for l in io.TextIOWrapper(z.open(z.namelist()[0]),encoding="latin1"):
            if l[:2]=="01" and l[24:27]=="010" and l[10:12] in("02","05","06","07","08"):
                L.append([l[i:j].strip() for i,j in esp])
        d=pd.DataFrame(L,columns=nm); d=d[d.papel.str.match(r"^[A-Z0-9]{4}([3-8]|11)$")]
        for c in("preco","qtd","volume","fat","dis"): d[c]=pd.to_numeric(d[c])
        d["preco"]=d.preco/100/d.fat.clip(lower=1); d["volume"]/=100; d["data"]=pd.to_datetime(d.data)
        o.append(d.drop(columns=["mercado"])); print("B3",a,len(d),d.papel.nunique(),flush=True)
    d=pd.concat(o,ignore_index=True)
    for c in("bdi","papel","nome","especi","isin"): d[c]=d[c].astype("category")
    d["preco"]=d.preco.astype("float32"); d["volume"]=d.volume.astype("float32"); d["qtd"]=d.qtd.astype("float32")
    d.to_parquet(OUT/"cotacoes.parquet",compression="zstd",index=False)
    return sorted(d.papel.unique())
def yahoo(papeis):
    import yfinance as yf
    y=yf.download([p+".SA" for p in papeis]+["^BVSP"],start="2010-01-01",auto_adjust=False,actions=True,progress=False)
    y["Adj Close"].dropna(axis=1,how="all").astype("float32").to_parquet(OUT/"yahoo_adj.parquet",compression="zstd")
    s=y["Stock Splits"].stack(); s[s>0].rename("fator").reset_index().to_parquet(OUT/"yahoo_splits.parquet",index=False)
    print("yahoo",y["Adj Close"].notna().any().sum(),"de",len(papeis))
def cdi():
    o=[]
    for a in range(2010,ANO+1,5):
        r=requests.get("https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados",params={"formato":"json","dataInicial":f"01/01/{a}","dataFinal":f"31/12/{a+4}"},timeout=60); r.raise_for_status(); o+=r.json()
    pd.DataFrame(o).to_parquet(OUT/"cdi.parquet",index=False)

if __name__=="__main__":
    import traceback
    ps=None
    for f in(codigos,cdi,capital_fre,balancos,cotacoes):
        try: r=f(); ps=r or ps
        except Exception: traceback.print_exc()
    try: yahoo(ps)
    except Exception: traceback.print_exc()
    faltou=[n for n in("codigos","cadastro","cdi","fre","contas","indice","capital","cotacoes","yahoo_adj","yahoo_splits") if not (OUT/f"{n}.parquet").exists()]
    if faltou: sys.exit(f"faltaram: {faltou}")
    for p in OUT.iterdir(): print(p.name,round(p.stat().st_size/1e6,1),"MB")
