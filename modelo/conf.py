import pandas as pd,numpy as np
P=pd.read_pickle("/tmp/painel.pkl")
s=pd.read_csv("/tmp/site.csv",sep=";",decimal=",",index_col=0); u=P[P.data==P.data.max()].set_index("papel").join(s[["preco","pl","pvp","evebit"]],rsuffix="_f",how="inner")
u["r_pvp"]=(u.mcap/u.pl)/u.pvp; u["r_pl"]=(u.mcap/u.lucro12)/u.pl_f.where(u.pl_f!=0); u["r_ev"]=((u.mcap+u.divida-u.caixa)/u.ebit12)/u.evebit.where(u.evebit!=0)
print(len(u),u[["r_pvp","r_pl","r_ev"]].describe(percentiles=[.05,.1,.25,.5,.75,.9,.95]).round(2).to_string()); print("faltam",sorted(set(s.index)-set(u.index)))
print(u[(u.r_pvp<.75)|(u.r_pvp>1.33)][["nome","mcap","aj","pvp","r_pvp","r_pl"]].round(2).to_string())
# saltos de valor de mercado que o preço não explica = erro de nº de ações
P=P.sort_values(["cnpj","data"]); g=P.groupby("cnpj"); j=np.log(P.mcap/g.mcap.shift())-np.log1p(P.rev1)
x=P[j.abs()>.7].assign(j=j); print("saltos",len(x),"de",len(P)); print(x[x.liq>3e6][["data","papel","j","aj","mcap","liq"]].round(2).tail(60).to_string())
pr=pd.read_pickle("/tmp/precos.pkl"); TR=pr["TR"]; print("inf",np.isinf(TR).any()[lambda s:s].index.tolist()); print(P.rev1.describe(percentiles=[.001,.01,.99,.999]).to_string()); print(P[P.rev1.abs()>1][["data","papel","rev1","liq"]].to_string()[:3000])
