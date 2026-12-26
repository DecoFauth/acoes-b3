#!/usr/bin/env python3
"""
ANALISADOR DE AÇÕES DA B3
=========================
Procura ações SUBVALORIZADAS: estima um preço justo por 4 métodos, separa as
baratas com fundamento das baratas com motivo (possíveis armadilhas), dá uma
nota de 0 a 100 para cada ação, aponta alertas, monta uma carteira-modelo diversificada, testa no
passado a parte da nota que usa preços e gera um relatório HTML.

Uso:
    pip install yfinance pandas numpy requests lxml
    python analisador_acoes.py
    python analisador_acoes.py --perfil dividendos --valor 10000
    python analisador_acoes.py --acoes PETR4,ITUB4,WEGE3,VALE3,BBAS3
    python analisador_acoes.py --demo          (dados fictícios, sem internet)

Perfis: subvalorizadas (padrão), equilibrado, valor, qualidade, crescimento, dividendos

Fontes: Fundamentus (indicadores), Yahoo Finance (preços) e Banco Central (CDI).

AVISO: ferramenta de estudo. Não é recomendação de investimento, e resultado
passado não garante resultado futuro.
"""
import argparse
import json
import math
import re
import sys
import unicodedata
from datetime import date, datetime, timedelta
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

# ───────────────────────────── CONFIGURAÇÃO ─────────────────────────────
# Peso de cada pilar na nota final, por perfil (cada linha soma 100).
PERFIS = {
    #               valor qualid. cresc. divid. moment. risco
    "subvalorizadas": (45, 35, 5, 0, 5, 10),
    "equilibrado": (25, 30, 10, 5, 20, 10),
    "valor":       (50, 25, 0, 5, 10, 10),
    "qualidade":   (15, 50, 10, 0, 10, 15),
    "crescimento": (10, 25, 35, 0, 25, 5),
    "dividendos":  (20, 25, 0, 35, 5, 15),
}
PILARES = ["valor", "qualidade", "crescimento", "dividendos", "momento", "risco"]
NOMES = {"valor": "Preço barato", "qualidade": "Qualidade", "crescimento": "Crescimento",
         "dividendos": "Dividendos", "momento": "Tendência", "risco": "Baixo risco"}

LIQUIDEZ_MINIMA = 2_000_000   # R$ negociados por dia (média de 2 meses)
MAX_ACOES = 200               # quantas ações, das mais líquidas, analisar
PESO_MAXIMO = 0.15            # teto por ação na carteira-modelo
CORRELACAO_MAXIMA = 0.75      # não coloca duas ações que andam quase juntas
RETORNO_EXIGIDO = 0.16        # retorno anual que você exige para correr o risco de ações
CRESCIMENTO_LONGO = 0.06      # crescimento eterno dos lucros, com inflação
MARGEM_MINIMA = 0.25          # desconto mínimo sobre o preço justo
CUSTO = 0.002                 # custo por operação no backtest (0,2%)

# Usada só se o Fundamentus estiver fora do ar.
LISTA_RESERVA = """PETR4 VALE3 ITUB4 BBDC4 BBAS3 B3SA3 ABEV3 WEGE3 RENT3 SUZB3 ITSA4
EQTL3 PRIO3 RADL3 RDOR3 SBSP3 GGBR4 VBBR3 CSAN3 LREN3 BBSE3 TOTS3 VIVT3 TIMS3 CMIG4
CPFE3 EGIE3 HYPE3 KLBN11 SANB11 BPAC11 PSSA3 UGPA3 CSNA3 USIM5 MULT3 SMFT3 FLRY3
MGLU3 CYRE3 MRVE3 SLCE3 TAEE11 ENEV3 ENGI11 ALOS3 RAIL3 GOAU4 CXSE3 SAPR11 CSMG3
DIRR3 CURY3 POMO4 ODPV3 ABCB4 BRAP4 UNIP6 LEVE3 GRND3""".split()


# ─────────────────────────────── DADOS ────────────────────────────────
def numero(texto):
    """'1.234,56' -> 1234.56 ; '10,62%' -> 0.1062"""
    t = texto.strip().replace(".", "").replace(",", ".")
    try:
        return float(t[:-1]) / 100 if t.endswith("%") else float(t)
    except ValueError:
        return np.nan


def _chave(texto):
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", t)


# início do cabeçalho no site (sem acento ou pontuação) -> nome interno
COLUNAS = {"papel": "papel", "cotacao": "preco", "pl": "pl", "pvp": "pvp",
           "divyield": "dy", "pebit": "pebit", "evebit": "evebit", "mrgebit": "mrg_ebit",
           "mrgliq": "mrg_liq", "liqcorr": "liq_corr", "roic": "roic", "roe": "roe",
           "liq2meses": "liquidez", "patrimliq": "patrimonio", "cresc": "cresc"}


def ler_tabela_fundamentus(html):
    import lxml.html
    linhas = lxml.html.fromstring(html).xpath("//table//tr")
    if not linhas:
        raise ValueError("a página não trouxe a tabela esperada")
    nomes = []
    for th in linhas[0].xpath("./th|./td"):
        k = _chave(th.text_content())
        if k.startswith("div") and "patrim" in k:
            nomes.append("divida")
        elif k.startswith("cresc"):
            nomes.append("cresc")
        else:
            nomes.append(COLUNAS.get(k))
    faltam = (set(COLUNAS.values()) | {"divida"}) - set(nomes)
    if faltam:
        raise ValueError(f"o site mudou de formato; faltam: {sorted(faltam)}")
    dados = []
    for tr in linhas[1:]:
        cel = [td.text_content().strip() for td in tr.xpath("./td")]
        if len(cel) != len(nomes):
            continue
        dados.append({n: (c.upper() if n == "papel" else numero(c))
                      for n, c in zip(nomes, cel) if n})
    if not dados:
        raise ValueError("a tabela veio vazia")
    return pd.DataFrame(dados).drop_duplicates("papel").set_index("papel")


def baixar_fundamentus():
    import requests
    r = requests.get("https://www.fundamentus.com.br/resultado.php", timeout=40,
                     headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    r.raise_for_status()
    return ler_tabela_fundamentus(r.content.decode("iso-8859-1"))


def converter_info_yahoo(i):
    """Converte o .info do Yahoo para as mesmas colunas do Fundamentus."""
    def g(k):
        v = i.get(k)
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else np.nan
    preco, acoes, vp = g("currentPrice"), g("sharesOutstanding"), g("bookValue")
    return {"preco": preco, "pl": g("trailingPE"), "pvp": g("priceToBook"),
            "dy": g("trailingAnnualDividendYield"), "pebit": np.nan, "evebit": np.nan,
            "mrg_ebit": g("operatingMargins"), "mrg_liq": g("profitMargins"),
            "liq_corr": g("currentRatio"), "roic": np.nan, "roe": g("returnOnEquity"),
            "liquidez": g("averageVolume") * preco,
            "patrimonio": acoes * vp, "divida": g("debtToEquity") / 100,
            "cresc": g("revenueGrowth"),
            "financeira": i.get("sector") == "Financial Services"}


def baixar_indicadores_yahoo(papeis):
    import yfinance as yf
    dados = {}
    for n, p in enumerate(papeis, 1):
        print(f"\r  {n}/{len(papeis)} {p}      ", end="", flush=True)
        try:
            linha = converter_info_yahoo(yf.Ticker(p + ".SA").info)
            if linha["preco"] > 0:
                dados[p] = linha
        except Exception:
            pass
    print()
    if not dados:
        raise RuntimeError("Nem o Fundamentus nem o Yahoo responderam. Tente mais tarde.")
    return pd.DataFrame(dados).T.infer_objects()


def limpar_precos(p):
    """Neutraliza saltos impossíveis (erro de grupamento/desdobramento na fonte)."""
    p = p.where(p > 0).ffill(limit=5)
    r = p.pct_change(fill_method=None)
    ruim = (r > 1.5) | (r < -0.8)
    if not ruim.any().any():
        return p
    fator = (1 + r.where(ruim, 0.0)).cumprod()
    return p / fator * fator.iloc[-1]


def baixar_precos(papeis, anos):
    import yfinance as yf
    inicio = date.today() - timedelta(days=int(365.25 * (anos + 1.2)))
    bruto = yf.download([p + ".SA" for p in papeis] + ["^BVSP"], start=str(inicio),
                        auto_adjust=True, progress=False)
    if bruto is None or bruto.empty:
        raise RuntimeError("O Yahoo Finance não devolveu preços. Espere alguns minutos e tente de novo.")
    fech = bruto["Close"].dropna(how="all")
    fech.columns = [c.replace(".SA", "") for c in fech.columns]
    if "^BVSP" not in fech or fech["^BVSP"].dropna().empty:
        raise RuntimeError("O Yahoo Finance não devolveu o Ibovespa. Tente de novo.")
    ibov = fech.pop("^BVSP").ffill()
    return limpar_precos(fech.dropna(axis=1, how="all")), ibov


def baixar_cdi(inicio):
    """CDI diário (fração). Devolve None se o Banco Central não responder."""
    import requests
    partes, ini = [], pd.Timestamp(inicio)
    try:
        while ini <= pd.Timestamp.today():
            fim = min(ini + pd.DateOffset(years=5), pd.Timestamp.today())
            r = requests.get("https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados", timeout=30,
                             params={"formato": "json", "dataInicial": ini.strftime("%d/%m/%Y"),
                                     "dataFinal": fim.strftime("%d/%m/%Y")})
            r.raise_for_status()
            partes += r.json()
            ini = fim + pd.Timedelta(days=1)
        d = pd.DataFrame(partes)
        s = pd.Series(d["valor"].astype(float).values / 100,
                      index=pd.to_datetime(d["data"], dayfirst=True))
        return s[~s.index.duplicated()].sort_index()
    except Exception as e:
        print(f"  (CDI indisponível: {type(e).__name__}; sigo sem ele)")
        return None


def filtrar_universo(f, pedidos=None):
    if "financeira" not in f:
        # Fundamentus publica EBIT zerado para bancos e seguradoras
        f = f.assign(financeira=(f["evebit"] == 0) & (f["mrg_ebit"] == 0) & (f["pl"] != 0))
    f["financeira"] = f["financeira"].astype(bool)
    if pedidos:
        achei = [p for p in pedidos if p in f.index]
        fora = sorted(set(pedidos) - set(achei))
        if fora:
            print("  Não encontradas:", ", ".join(fora))
        return f.loc[achei]
    f = f[f.index.str.match(r"^[A-Z0-9]{4}\d{1,2}$")]
    f = f[(f["liquidez"] >= LIQUIDEZ_MINIMA) & (f["patrimonio"] > 0)]
    f = f.sort_values("liquidez", ascending=False)
    # uma ação por empresa: a mais negociada (PETR4 e não PETR3, por exemplo)
    return f[~f.index.str[:4].duplicated()].head(MAX_ACOES)


# ─────────────────────────────── ANÁLISE ───────────────────────────────
def metricas_preco(p, ibov):
    """Indicadores que dependem só do histórico de preços."""
    r = p.pct_change(fill_method=None)
    ult = p.iloc[-1]
    n = p.notna().sum()
    m = pd.DataFrame(index=p.columns)
    m["ret_12m"] = ult / p.iloc[-253] - 1 if len(p) > 252 else np.nan
    # tendência: 12 meses sem o último mês, medida clássica de momentum
    m["mom"] = p.iloc[-22] / p.iloc[-253] - 1 if len(p) > 252 else np.nan
    m["vs_mm200"] = ult / p.tail(200).mean() - 1
    m["vol"] = r.tail(252).std() * math.sqrt(252)
    j = p.tail(756)
    m["queda_max"] = (j / j.cummax() - 1).min()
    ri = ibov.pct_change(fill_method=None).reindex(r.index).tail(252)
    m["beta"] = r.tail(252).apply(lambda s: s.cov(ri)) / ri.var()
    m[n < 200] = np.nan
    return m


def pct(s):
    """Posição de 0 a 100 dentro do grupo analisado."""
    s = s.astype(float).replace([np.inf, -np.inf], np.nan)
    n = s.notna().sum()
    return (s.rank() - 0.5) / n * 100 if n else s


def combinar(partes):
    """Média das posições; puxa para 50 quando faltam dados."""
    d = pd.concat(partes, axis=1)
    n = d.notna().sum(axis=1)
    return (50 + (d.mean(axis=1) - 50) * np.sqrt(n / d.shape[1])).fillna(50)


def pilares_de_preco(mom, vs_mm200, vol, queda):
    momento = combinar([pct(mom), pct(vs_mm200)])
    risco = combinar([pct(-vol), pct(queda)])
    return momento, risco


def pontuar(f, m, perfil):
    d = f.join(m)
    nf = ~d["financeira"]
    nz = lambda c: d[c].where(d[c] != 0)          # zero na fonte = sem dado

    # invertidos (lucro/preço) para que prejuízo fique em último, não em primeiro
    lucro_preco = 1 / nz("pl")
    ebit_ev = 1 / nz("evebit")
    # EV negativo com EBIT positivo = caixa maior que o valor da empresa: usa P/EBIT
    caixa = (d["evebit"] < 0) & (d["pebit"] > 0)
    ebit_ev = ebit_ev.where(~caixa, 1 / d["pebit"].where(d["pebit"] > 0))
    vp_preco = 1 / nz("pvp").where(d["pvp"] > 0)

    d["n_valor"] = combinar([pct(lucro_preco), pct(ebit_ev.where(nf)), pct(vp_preco)])
    d["n_qualidade"] = combinar([pct(nz("roe").clip(upper=0.6)), pct(nz("roic").where(nf)),
                                 pct(nz("mrg_ebit").where(nf)), pct(-d["divida"].where(nf))])
    d["n_crescimento"] = combinar([pct(nz("cresc").clip(upper=0.5))])
    d["n_dividendos"] = combinar([pct(d["dy"].clip(upper=0.12))])   # DY extremo não ganha bônus
    d["n_momento"], d["n_risco"] = pilares_de_preco(d["mom"], d["vs_mm200"], d["vol"], d["queda_max"])

    pesos = dict(zip(PILARES, PERFIS[perfil]))
    d["nota"] = sum(d["n_" + k] * w for k, w in pesos.items()) / 100
    d["alertas"] = [alertas(l) for _, l in d.iterrows()]
    d["graves"] = [sum(g for g, _ in a) for a in d["alertas"]]
    d = preco_justo(d).sort_values("nota", ascending=False)
    d.insert(0, "posicao", range(1, len(d) + 1))
    return d


def _esperado_pelo_roe(d):
    """P/VP que o mercado costuma pagar por empresas com ROE e crescimento parecidos."""
    y = np.log(d["pvp"].where(d["pvp"] > 0).clip(0.1, 20))
    x = pd.DataFrame({"c": 1.0, "roe": d["roe"].where(d["roe"] != 0).clip(-0.2, 0.4),
                      "cresc": d["cresc"].fillna(0).clip(-0.1, 0.3)})
    ok = y.notna() & x.notna().all(axis=1)
    if ok.sum() < 15:
        return pd.Series(np.nan, index=d.index)
    X, Y, w = x[ok].to_numpy(float), y[ok].to_numpy(float), np.ones(ok.sum())
    for _ in range(30):                      # regressão robusta: extremos pesam menos
        b = np.linalg.lstsq(X * w[:, None] ** .5, Y * w ** .5, rcond=None)[0]
        e = Y - X @ b
        w = np.minimum(1, 1.345 * max(1.4826 * np.median(np.abs(e)), 1e-6) / np.maximum(np.abs(e), 1e-9))
    if b[1] <= 0:                            # sem relação útil entre ROE e preço
        return pd.Series(np.nan, index=d.index)
    return pd.Series(np.exp(x.to_numpy(float) @ b), index=d.index)


METODOS = {"pj_pares": "Empresas de ROE parecido", "pj_rentab": "Rentabilidade futura",
           "pj_lucro": "Múltiplo de lucro", "pj_graham": "Fórmula de Graham"}


def preco_justo(d):
    """
    Quatro estimativas (usam os mesmos lucro e patrimônio, então não são independentes):
      pares    P/VP que o mercado paga por ROE e crescimento parecidos
      rentab.  P/VP = (ROE - g) / (retorno exigido - g), com ROE voltando à média
      lucro    P/L e EV/EBIT iguais à mediana do grupo (financeiras à parte)
      Graham   raiz(22,5 x lucro por ação x patrimônio por ação)
    O preço justo é a mediana delas. Exige pelo menos 3.
    """
    preco, fin = d["preco"], d["financeira"]
    pl, pvp = d["pl"].where(d["pl"] > 0), d["pvp"].where(d["pvp"] > 0)
    roe = d["roe"].where(d["roe"] != 0)
    d["pj_pares"] = preco * _esperado_pelo_roe(d) / pvp
    roe_medio = (roe.clip(upper=0.40) + RETORNO_EXIGIDO) / 2
    alvo = (roe_medio - CRESCIMENTO_LONGO) / (RETORNO_EXIGIDO - CRESCIMENTO_LONGO)
    d["pj_rentab"] = preco * alvo.where(alvo > 0) / pvp
    med = lambda s: s.groupby(fin).transform("median")
    ev = d["evebit"].where(d["evebit"] > 0)
    d["pj_lucro"] = pd.concat([preco * med(pl) / pl, preco * med(ev) / ev], axis=1).mean(axis=1)
    d.loc[pl.isna(), "pj_lucro"] = np.nan
    d["pj_graham"] = preco * np.sqrt(22.5 / (pl * pvp))
    est = d[list(METODOS)].astype(float)
    basta = est.notna().sum(axis=1) >= 3
    d["preco_justo"] = est.median(axis=1).where(basta)
    d["justo_min"], d["justo_max"] = est.min(axis=1).where(basta), est.max(axis=1).where(basta)
    d["desconto"] = 1 - preco / d["preco_justo"]
    d["metodos_a_favor"] = est.gt(preco, axis=0).sum(axis=1)
    d["metodos"] = est.notna().sum(axis=1)
    d["motivos"] = [motivos_do_desconto(l) for _, l in d.iterrows()]
    barata = (d["desconto"] >= MARGEM_MINIMA) & (d["metodos_a_favor"] >= 3)
    limpa = d["motivos"].str.len() == 0
    d["situacao"] = np.select([barata & limpa, barata], ["subvalorizada", "armadilha?"], "sem desconto claro")
    d.loc[~basta, "situacao"] = "sem estimativa"
    return d


def motivos_do_desconto(l):
    """Razões para o mercado estar pagando pouco."""
    m = [t for g, t in l["alertas"] if g]
    if l["roe"] < 0.08:
        m.append(f"Rentabilidade baixa: ROE de {por(l['roe'])}")
    if l["cresc"] < 0:
        m.append("Receita encolheu nos últimos anos")
    if 0 < l["pl"] < 3:
        m.append("Lucro fora do normal: pode não se repetir")
    if not l["financeira"] and 0 < l["pl"] < l["pebit"]:
        m.append("Lucro líquido maior que o operacional: pode ter ganho que não se repete")
    if l["vs_mm200"] < -0.20:
        m.append("Preço em queda forte: o mercado pode saber de algo")
    if not l["financeira"] and 0 < l["liq_corr"] < 0.8:
        m.append("Caixa de curto prazo apertado")
    return m


def alertas(l):
    """Lista de (grave?, texto)."""
    a, fin = [], l["financeira"]
    if l["pl"] < 0:
        a.append((True, "Teve prejuízo nos últimos 12 meses"))
    if not fin and l["divida"] > 2:
        a.append((True, f"Dívida alta: {br(l['divida'], 1)}x o patrimônio"))
    if l["vol"] > 0.65:
        a.append((True, f"Oscila demais: volatilidade de {por(l['vol'])} ao ano"))
    if pd.isna(l["vol"]):
        a.append((True, "Pouco histórico de preços para avaliar o risco"))
    if l["patrimonio"] < 0:
        a.append((True, "Patrimônio líquido negativo"))
    if 0 < l["pl"] < 3:
        a.append((False, "P/L muito baixo: pode ser lucro que não se repete"))
    if l["dy"] > 0.12:
        a.append((False, f"Dividendo de {por(l['dy'])} pode ter sido pontual"))
    if not fin and 0 < l["liq_corr"] < 0.8:
        a.append((False, "Caixa de curto prazo apertado"))
    if l["cresc"] < 0:
        a.append((False, "Receita encolhendo"))
    if l["queda_max"] < -0.6:
        a.append((False, f"Já caiu {por(-l['queda_max'])} do topo nos últimos 3 anos"))
    if l["vs_mm200"] < -0.15:
        a.append((False, "Em tendência de queda"))
    if l.get("preco_yahoo", np.nan) > 0 and abs(l["preco_yahoo"] / l["preco"] - 1) > 0.25:
        a.append((True, "As fontes discordam do preço: confira antes de usar"))
    return a


def limitar_pesos(w, teto):
    w = w / w.sum()
    teto = max(teto, 1 / len(w))
    for _ in range(100):
        acima = w > teto + 1e-12
        if not acima.any():
            break
        sobra = (w[acima] - teto).sum()
        w[acima] = teto
        livres = w < teto - 1e-12
        if not livres.any():
            break
        w[livres] += sobra * w[livres] / w[livres].sum()
    return w


def montar_carteira(d, precos, n, valor):
    """Melhores notas, sem alerta grave, sem ações que andam juntas demais."""
    ret = precos.pct_change(fill_method=None).tail(504)
    corr, escolhidas = ret.corr(min_periods=120), []
    for p in d.index[(d["graves"] == 0)]:
        if p not in corr or (d.at[p, "preco"] or 0) <= 0:
            continue
        if all(not corr.at[p, q] > CORRELACAO_MAXIMA for q in escolhidas):
            escolhidas.append(p)
        if len(escolhidas) == n:
            break
    if len(escolhidas) < min(5, n):
        return None
    w = limitar_pesos(1 / d.loc[escolhidas, "vol"], PESO_MAXIMO)   # mais estável pesa mais
    cov = ret[escolhidas].cov() * 252
    cov = 0.8 * cov + 0.2 * np.diag(np.diag(cov))                  # suaviza ruído da amostra
    vol = float(np.sqrt(w @ cov @ w))
    c = pd.DataFrame({"peso": w, "preco": d.loc[escolhidas, "preco"], "nota": d.loc[escolhidas, "nota"]})
    c["parte_risco"] = w * (cov @ w) / vol ** 2
    c["qtd"] = np.floor(w * valor / c["preco"] + 1e-9).astype(int)
    c["total"] = c["qtd"] * c["preco"]
    return {"acoes": c, "vol": vol, "vol_media": float((w * d.loc[escolhidas, "vol"]).sum()),
            "sobra": float(valor - c["total"].sum())}


# ─────────────────────────────── BACKTEST ───────────────────────────────
def backtest(precos, ibov, cdi, n, anos, perfil):
    """
    Todo fim de mês escolhe as n melhores usando só preços conhecidos até ali e
    segura por um mês. Testa apenas tendência + baixo risco: não há histórico
    gratuito e confiável dos balanços como eram na época.
    """
    pesos = dict(zip(PILARES, PERFIS[perfil]))
    wm, wr = pesos["momento"], pesos["risco"]
    p = precos
    r = p.pct_change(fill_method=None)
    mm200 = p.rolling(200, min_periods=180).mean()
    vol = r.rolling(252, min_periods=200).std()
    queda = (p / p.rolling(756, min_periods=200).max() - 1).rolling(756, min_periods=200).min()

    idx = pd.Series(p.index, index=p.index)
    fins = idx.groupby(p.index.to_period("M")).last().tolist()
    pos = {t: i for i, t in enumerate(p.index)}
    # descarta o mês corrente incompleto; exige 1 ano de histórico
    fins = [t for t in fins if pos[t] >= 252]
    if fins and p.index[-1].to_period("M") == pd.Timestamp.today().to_period("M"):
        fins = fins[:-1]
    fins = fins[-(anos * 12 + 1):]
    if len(fins) < 25:
        return None
    pf = p.ffill()
    linhas, anterior = [], pd.Series(dtype=float)
    for t0, t1 in zip(fins[:-1], fins[1:]):
        i = pos[t0]
        ok = p.columns[p.iloc[i].notna() & p.iloc[i - 252].notna() & vol.iloc[i].notna()]
        if len(ok) < max(2 * n, 10):
            continue
        mo, ri = pilares_de_preco((p.iloc[i - 21] / p.iloc[i - 252] - 1)[ok],
                                  (p.iloc[i] / mm200.iloc[i] - 1)[ok], vol.iloc[i][ok], queda.iloc[i][ok])
        top = (mo * wm + ri * wr).nlargest(n).index
        ret = pf.loc[t1, ok] / pf.loc[t0, ok] - 1
        novo = pd.Series(1 / n, index=top)
        giro = novo.sub(anterior, fill_value=0).abs().sum()
        bruto = ret[top].mean()
        anterior = novo * (1 + ret[top]) / (1 + bruto)
        ib = ibov.asof(t1) / ibov.asof(t0) - 1
        linha = {"data": t1, "Estratégia": (1 + bruto) * (1 - giro * CUSTO) - 1,
                 "Média das ações": ret.mean(), "Ibovespa": ib}
        if cdi is not None:
            linha["CDI"] = (1 + cdi[(cdi.index > t0) & (cdi.index <= t1)]).prod() - 1
        linhas.append(linha)
    if len(linhas) < 24:
        return None
    m = pd.DataFrame(linhas).set_index("data")
    curva = (1 + m).cumprod() * 100
    a = len(m) / 12
    resumo = pd.DataFrame({
        "ganho_ano": (curva.iloc[-1] / 100) ** (1 / a) - 1,
        "vol": m.std() * math.sqrt(12),
        "pior_queda": (curva / curva.cummax().clip(lower=100) - 1).min()})
    exc = m["Estratégia"] - m["Média das ações"]
    t = exc.mean() / (exc.std() / math.sqrt(len(exc))) if exc.std() > 0 else 0.0
    return {"curva": curva, "resumo": resumo, "t": float(t), "meses": len(m),
            "acerto": float((exc > 0).mean()), "exc_ano": float(exc.mean() * 12)}


def veredito(b):
    dif = b["exc_ano"]
    base = (f"Em {b['meses']} meses, a estratégia ficou {'acima' if dif > 0 else 'abaixo'} da média das "
            f"mesmas ações em {br(abs(dif) * 100, 1)} pontos por ano, ganhando em {por(b['acerto'])} dos meses. ")
    if dif <= 0:
        return "Sem vantagem no período", base + "Neste teste, escolher pela nota de preço não ajudou."
    if b["t"] < 2:
        return "Inconclusivo", base + "A diferença é pequena demais para separar método de sorte."
    return "Resultado favorável", base + ("A diferença é maior do que a sorte costuma explicar, mas o teste usa "
                                          "só empresas que existem hoje, o que melhora o resultado.")


# ─────────────────────────────── RELATÓRIO ───────────────────────────────
def br(x, casas=2):
    if x is None or pd.isna(x):
        return "–"
    return f"{x:,.{casas}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def por(x, casas=0):
    return "–" if x is None or pd.isna(x) else br(x * 100, casas) + "%"


CSS = """
.ra{color-scheme:light;--bg:#f6f7f9;--sup:#fff;--tx:#191919;--tx2:#5c5f66;--ln:#e2e4e8;--tr:#e9ebef;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--cr:#c22f30;--av:#8a5a00}
@media(prefers-color-scheme:dark){.ra{color-scheme:dark;--bg:#111;--sup:#191919;--tx:#efefef;--tx2:#a3a3a3;
--ln:#303030;--tr:#2b2b2b;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--cr:#f08080;--av:#f0b849}}
body{margin:0}.ra{background:var(--bg);color:var(--tx);font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:20px 16px 48px}
.ra *{box-sizing:border-box}.ra main{max-width:860px;margin:auto}.ra h1{font-size:1.6rem;line-height:1.2;margin:0 0 4px}
.ra h2{font-size:1.2rem;margin:36px 0 4px}.ra h3{font-size:1rem;margin:20px 0 2px}.ra p{margin:4px 0 12px}.ra .s{color:var(--tx2);font-size:.9rem}
.ra .demo{background:var(--cr);color:#fff;padding:10px 14px;border-radius:8px;font-weight:600;margin-bottom:16px}
@media(prefers-color-scheme:dark){.ra .demo{color:#191919}}
.ra details,.ra .cx{background:var(--sup);border:1px solid var(--ln);border-radius:10px;margin:8px 0}
.ra .cx{padding:14px}.ra summary{display:grid;grid-template-columns:2em 1fr auto;gap:8px;align-items:center;padding:12px 14px;cursor:pointer;list-style:none}
.ra summary::-webkit-details-marker{display:none}.ra summary:focus-visible{outline:2px solid var(--s1);border-radius:10px}
.ra summary.sb{grid-template-columns:4.6em 1fr auto}.ra .in table{margin-top:8px}.ra summary b{font-size:1.05rem}.ra .nt{font-weight:700;font-size:1.15rem;font-variant-numeric:tabular-nums}
.ra .in{padding:2px 14px 14px;border-top:1px solid var(--ln)}
.ra .pl{display:grid;grid-template-columns:7.5em 1fr 2em;gap:10px;align-items:center;font-size:.9rem;margin:7px 0}
.ra .tr{background:var(--tr);height:8px;border-radius:4px}.ra .tr i{display:block;height:8px;border-radius:4px;background:var(--s1)}
.ra .pl span:last-child{text-align:right;font-variant-numeric:tabular-nums}
.ra dl{display:grid;grid-template-columns:repeat(auto-fill,minmax(118px,1fr));gap:10px;margin:14px 0 0}
.ra dt{color:var(--tx2);font-size:.8rem}.ra dd{margin:0;font-variant-numeric:tabular-nums}
.ra ul.al{list-style:none;padding:0;margin:12px 0 0;font-size:.9rem}.ra .gr{color:var(--cr)}.ra .le{color:var(--av)}
.ra .rol{overflow-x:auto;background:var(--sup);border:1px solid var(--ln);border-radius:10px}
.ra table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
.ra th,.ra td{padding:9px 10px;text-align:right;border-bottom:1px solid var(--ln);white-space:nowrap}
.ra tr:last-child td{border-bottom:0}.ra th{color:var(--tx2);font-weight:600}.ra th button{all:unset;cursor:pointer}
.ra th button:focus-visible{outline:2px solid var(--s1)}.ra th:first-child,.ra td:first-child{text-align:left}
.ra .lg{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.88rem;margin-bottom:8px}.ra .lg i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.ra #gf{position:relative}.ra #gf svg{display:block;width:100%;touch-action:pan-y}.ra #gf text{fill:var(--tx2);font-size:12px}
.ra #dica{position:absolute;top:0;background:var(--sup);border:1px solid var(--ln);border-radius:8px;padding:8px 10px;font-size:.82rem;pointer-events:none;display:none;box-shadow:0 2px 8px #0003;white-space:nowrap}
.ra input{font:inherit;width:100%;padding:10px 12px;border:1px solid var(--ln);border-radius:8px;background:var(--sup);color:var(--tx);margin:4px 0 8px}
"""

JS = r"""
(function(){
const R=document.querySelector('.ra'),D=JSON.parse(document.getElementById('dados').textContent);
const g=document.getElementById('gf');
if(g&&D){const cores=['--s1','--s2','--s3','--s4'],nm=Object.keys(D.s),H=260,m={l:40,r:10,t:10,b:24};
 const vals=nm.flatMap(k=>D.s[k]);let lo=Math.min(...vals),hi=Math.max(...vals);
 const bruto=(hi-lo)/4,pot=10**Math.floor(Math.log10(bruto)),passo=[1,2,5,10].map(x=>x*pot).find(x=>x>=bruto);
 lo=Math.floor(lo/passo)*passo;hi=Math.ceil(hi/passo)*passo;const N=D.d.length;let W=0,x,y;
 function desenha(){W=g.clientWidth||340;x=i=>m.l+i*(W-m.l-m.r)/(N-1);y=v=>H-m.b-(v-lo)*(H-m.t-m.b)/(hi-lo);let h='';
  for(let v=lo;v<=hi+1e-9;v+=passo)h+=`<line x1="${m.l}" x2="${W-m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--ln)"/><text x="${m.l-6}" y="${y(v)+4}" text-anchor="end">${Math.round(v)}</text>`;
  let ult=-99;D.d.forEach((d,i)=>{if(i&&d.slice(0,4)!==D.d[i-1].slice(0,4)&&x(i)-ult>46&&x(i)<W-20){ult=x(i);h+=`<text x="${x(i)}" y="${H-6}" text-anchor="middle">${d.slice(0,4)}</text>`}});
  nm.slice().reverse().forEach(k=>{h+=`<path fill="none" stroke="var(${cores[nm.indexOf(k)]})" stroke-width="2" stroke-linejoin="round" d="M${D.s[k].map((v,i)=>x(i).toFixed(1)+' '+y(v).toFixed(1)).join('L')}"/>`});
  g.querySelector('svg').outerHTML=`<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="Evolução de 100 reais em cada opção">${h}<line id="mira" y1="${m.t}" y2="${H-m.b}" stroke="var(--tx2)" visibility="hidden"/></svg>`}
 const dica=document.getElementById('dica');
 function mostra(e){const px=e.clientX-g.getBoundingClientRect().left,i=Math.max(0,Math.min(N-1,Math.round((px-m.l)/(W-m.l-m.r)*(N-1))));
  const l=g.querySelector('#mira');l.setAttribute('x1',x(i));l.setAttribute('x2',x(i));l.setAttribute('visibility','visible');
  dica.innerHTML=`<b>${D.d[i].slice(5,7)}/${D.d[i].slice(0,4)}</b><br>`+nm.map(k=>`${k}: ${D.s[k][i].toFixed(0)}`).join('<br>');
  dica.style.display='block';dica.style.left=Math.max(0,x(i)>W/2?x(i)-dica.offsetWidth-10:x(i)+10)+'px'}
 g.addEventListener('pointermove',mostra);g.addEventListener('pointerdown',mostra);
 g.addEventListener('pointerleave',()=>{dica.style.display='none';g.querySelector('#mira').setAttribute('visibility','hidden')});
 desenha();addEventListener('resize',desenha)}
const T=R.querySelector('#todas'),B=T.tBodies[0];
T.querySelectorAll('th button').forEach((b,c)=>{let s=c?-1:1;b.onclick=()=>{[...B.rows].sort((p,q)=>{const u=p.cells[c].dataset.v,v=q.cells[c].dataset.v;
 if(!c)return s*u.localeCompare(v);if(u==='')return 1;if(v==='')return -1;return s*(u-v)}).forEach(r=>B.append(r));s=-s}});
R.querySelector('#busca').oninput=e=>{const q=e.target.value.trim().toUpperCase();[...B.rows].forEach(r=>r.hidden=!r.cells[0].dataset.v.includes(q))};
})();
"""


def secao_subvalorizadas(d):
    h = ["<h2>Possíveis subvalorizadas</h2>"
         f"<p class=s>Preço pelo menos {por(MARGEM_MINIMA)} abaixo do justo estimado, com 3 ou mais métodos concordando "
         "e sem um motivo evidente para o desconto. No teste desde 2012, estar nesta lista, sozinho, não bateu a média das ações "
         "com segurança. Toque para ver as contas.</p>"]

    def cartao(p, l):
        linhas = "".join(f"<tr><td>{n}<td>{'–' if pd.isna(l[c]) else 'R$ ' + br(l[c])}</tr>" for c, n in METODOS.items())
        mot = "".join(f"<li class=le>⚠️ {escape(t)}</li>" for t in l["motivos"] + [t for g, t in l["alertas"] if not g and l["situacao"] == "subvalorizada"])
        z = lambda c, f: "–" if l[c] == 0 or pd.isna(l[c]) else f(l[c])
        return (f"<details><summary class=sb><b>{escape(p)}</b><span class=s>R$ {br(l['preco'])} → {br(l['preco_justo'])}</span>"
                f"<span class=nt>−{por(l['desconto'])}</span></summary><div class=in>"
                f"{'<ul class=al>' + mot + '</ul>' if mot else ''}"
                f"<table><tr><th>Método<th>Preço justo</tr>{linhas}</table>"
                f"<p class=s>P/L {z('pl', lambda v: br(v, 1))} · P/VP {z('pvp', lambda v: br(v, 1))} · ROE {z('roe', por)} · "
                f"{l['metodos_a_favor']} de {l['metodos']} métodos dizem que está barata · nota {br(l['nota'], 0)}</p></div></details>")
    boas = d[d["situacao"] == "subvalorizada"].sort_values("desconto", ascending=False)
    ruins = d[d["situacao"] == "armadilha?"].sort_values("desconto", ascending=False)
    h += [cartao(p, l) for p, l in boas.head(20).iterrows()]
    if boas.empty:
        h.append("<p>Nenhuma ação passou em todos os critérios hoje. Isso também é uma resposta.</p>")
    h.append("<h2>Baratas, mas com motivo</h2><p class=s>Também têm desconto, só que há uma explicação possível. "
             "É aqui que ficam as armadilhas de valor.</p>")
    h += [cartao(p, l) for p, l in ruins.head(15).iterrows()]
    if ruins.empty:
        h.append("<p>Nenhuma.</p>")
    h.append(f"<p class=s>O preço justo é uma estimativa, não um alvo. Supõe retorno exigido de {por(RETORNO_EXIGIDO)} ao ano e "
             f"crescimento de {por(CRESCIMENTO_LONGO)}, e usa o lucro dos últimos 12 meses. Em empresas cíclicas, como petróleo, "
             "mineração e siderurgia, um lucro no pico faz a ação parecer barata sem estar.</p>")
    return "".join(h)


def secao_modelo(j):
    """Sinais do mês e teste do modelo (modelo/sinais.py). Devolve as duas seções e a curva do gráfico."""
    f = lambda l: "".join(f"<tr><td>{escape(x['papel'])}<td>{x['pos']}" + "".join(
        f"<td>{'–' if x[k] is None else x[k]}" for k in ("valor", "qualidade", "tendencia", "melhora")) + "</tr>" for x in l)
    tab = lambda l: ("<div class=rol><table><tr><th>Ação<th>Nota<th>Valor<th>Qualid.<th>Tend.<th>Lucros</tr>" + f(l) + "</table></div>") if l else "<p>Nenhuma.</p>"
    dia = datetime.strptime(j["data"], "%Y-%m-%d").strftime("%d/%m/%Y")
    sell = "<ul>" + "".join(f"<li><b>{escape(x['papel'])}</b>: {escape(x['motivo'])}</li>" for x in j["sell"]) + "</ul>" if j["sell"] else "<p>Nenhuma saída neste mês.</p>"
    s1 = (f"<h2>Sinais do modelo (simulação)</h2><p class=s>Carteira simulada em {dia}, refeita uma vez por mês. É um experimento, não recomendação "
          f"de investimento. As colunas vão de 0 a 100 e comparam com as outras {j['universo'] - 1} ações.</p>"
          f"<h3>🟢 Buy</h3><p class=s>Entre as 10% melhores, barata, com qualidade e sem queda forte.</p>{tab(j['buy'])}"
          f"<h3>⚪ Manter</h3><p class=s>Já estava na carteira simulada e segue entre as 40% melhores e abaixo do preço justo.</p>{tab(j['manter'])}"
          f"<h3>🔴 Sell</h3><p class=s>Estava na carteira simulada e saiu.</p>{sell}"
          "<p class=s>Não há sinal de short: nos testes, apostar contra as piores ações perdeu dinheiro.</p>")
    nomes = list(j["curva"]["s"])
    leg = "".join(f'<span><i style="background:var(--s{i})"></i>{k}</span>' for i, k in enumerate(nomes, 1))
    forte = "Promissor, mas não comprovado." if j["exc"] > 0 else "Sem vantagem no período."
    s2 = (f"<h2>O modelo teria funcionado?</h2><p><b>{forte}</b> Desde 2012, ficou {br(abs(j['exc']) * 100, 1)} pontos por ano "
          f"{'acima' if j['exc'] > 0 else 'abaixo'} da média das ações e bateu o Ibovespa em {j['anos_acima']} de {j['anos']} anos. "
          "Boa parte do ganho veio de ações menos negociadas: num teste só com as mais líquidas, a vantagem quase sumiu.</p>"
          f"<div class=cx><p class=s>Quanto R$ 100 teriam virado</p><div class=lg>{leg}</div><div id=gf><svg></svg><div id=dica></div></div></div>"
          "<div class=rol><table><tr><th>Opção<th>Ganho ao ano<th>Volatilidade<th>Pior queda</tr>"
          + "".join(f"<tr><td>{k}<td>{por(v['ganho'], 1)}<td>{por(v['vol'])}<td>{por(v['queda'])}</tr>" for k, v in j["resumo"].items()) +
          "</table></div><p class=s>Usa os balanços da CVM na data em que foram entregues, os preços da B3 e as empresas que já saíram da bolsa. "
          "Desconta 0,3% por operação, mas não o imposto. Os dividendos de empresas que saíram da bolsa não entram.</p>")
    return s1, s2, j["curva"]


def gerar_html(d, cart, b, perfil, valor, demo, fonte, modelo=None):
    h = []
    if demo:
        h.append('<div class="demo">DEMONSTRAÇÃO: empresas e números fictícios</div>')
    h.append(f"<h1>Análise de ações da B3</h1><p class=s>{datetime.now():%d/%m/%Y %H:%M} · perfil {perfil} · "
             f"{len(d)} ações comparadas · indicadores: {fonte}</p>")

    if modelo:
        s1, s2, dados_modelo = secao_modelo(modelo)
        h += [s1, s2]
    h.append(secao_subvalorizadas(d))
    h.append("<h2>Melhores notas</h2><p class=s>A nota vai de 0 a 100 e compara cada ação com as outras da lista. "
             "Toque para ver o motivo. Nota alta é ponto de partida para estudo, não ordem de compra.</p>")
    pesos = dict(zip(PILARES, PERFIS[perfil]))
    for p, l in d.head(20).iterrows():
        barras = "".join(f'<div class=pl><span>{NOMES[k]}</span><div class=tr><i style="width:{l["n_" + k]:.0f}%"></i></div>'
                         f'<span>{l["n_" + k]:.0f}</span></div>' for k in PILARES if pesos[k])
        z = lambda c, f: "–" if l[c] == 0 or pd.isna(l[c]) else f(l[c])
        itens = [("Preço", "R$ " + br(l["preco"])), ("P/L", z("pl", lambda v: br(v, 1))), ("P/VP", z("pvp", lambda v: br(v, 1))),
                 ("ROE", z("roe", por)), ("Dividendos", por(l["dy"], 1)),
                 ("Dívida/patrim.", "–" if l["financeira"] else br(l["divida"], 1)),
                 ("Cresc. receita", z("cresc", por)), ("12 meses", por(l["ret_12m"])),
                 ("Volatilidade", por(l["vol"])), ("Maior queda 3a", por(l["queda_max"])), ("Beta", br(l["beta"], 1))]
        dl = "".join(f"<div><dt>{a}</dt><dd>{v}</dd></div>" for a, v in itens)
        al = "".join(f'<li class={"gr" if g else "le"}>{"⛔" if g else "⚠️"} {escape(t)}</li>' for g, t in l["alertas"])
        marca = " ⛔" if l["graves"] else ""
        h.append(f"<details><summary><span class=s>{l['posicao']}</span><b>{escape(p)}{marca}</b><span class=nt>{l['nota']:.0f}</span></summary>"
                 f"<div class=in>{barras}<dl>{dl}</dl>{'<ul class=al>' + al + '</ul>' if al else ''}</div></details>")

    if not modelo:
        h.append("<h2>Carteira-modelo</h2>")
    if modelo:
        pass
    elif cart is None:
        h.append("<p>Não há ações suficientes que passem nos critérios para montar uma carteira diversificada (mínimo de 5).</p>")
    else:
        h.append(f"<p class=s>{'Só subvalorizadas,' if perfil == 'subvalorizadas' else 'Melhores notas'} sem alerta grave (⛔) e que não andam juntas demais. As mais estáveis pesam mais. "
                 f"Exemplo com R$ {br(valor, 0)}.</p><div class=rol><table><tr><th>Ação<th>Peso<th>Qtd.<th>Total<th>Parte do risco</tr>")
        for p, l in cart["acoes"].iterrows():
            h.append(f"<tr><td>{escape(p)}<td>{por(l['peso'], 1)}<td>{int(l['qtd'])}<td>R$ {br(l['total'])}<td>{por(l['parte_risco'])}</tr>")
        h.append(f"</table></div><p class=s>Sobra em caixa: R$ {br(cart['sobra'])}. Volatilidade estimada: {por(cart['vol'])} ao ano, "
                 f"contra {por(cart['vol_media'])} na média das ações separadas.</p>")

    if not modelo:
        h.append("<h2>Teste no passado</h2>")
    dados = None
    if modelo:
        dados = dados_modelo
    elif b is None:
        h.append("<p>Não houve histórico ou ações suficientes para um teste que valesse a pena.</p>")
    else:
        tit, txt = veredito(b)
        nomes = list(b["curva"].columns)
        ini = b["curva"].index[0] - pd.offsets.MonthEnd(1)
        c = pd.concat([pd.DataFrame(100.0, index=[ini], columns=nomes), b["curva"]])
        dados = {"d": [f"{t:%Y-%m-%d}" for t in c.index], "s": {k: c[k].round(2).tolist() for k in nomes}}
        leg = "".join(f'<span><i style="background:var(--s{i})"></i>{k}</span>' for i, k in enumerate(nomes, 1))
        h.append(f"<p><b>{tit}.</b> {txt}</p><div class=cx><p class=s>Quanto R$ 100 teriam virado</p><div class=lg>{leg}</div>"
                 f"<div id=gf><svg></svg><div id=dica></div></div></div>"
                 "<div class=rol><table><tr><th>Opção<th>Ganho ao ano<th>Volatilidade<th>Pior queda</tr>")
        for k, l in b["resumo"].iterrows():
            h.append(f"<tr><td>{k}<td>{por(l['ganho_ano'], 1)}<td>{por(l['vol'])}<td>{por(l['pior_queda'])}</tr>")
        h.append("</table></div>")
        h.append("<p class=s>Este teste não avalia o preço justo. Ele cobre só tendência e baixo risco, com troca mensal e custo de 0,2% por operação, sem imposto. "
                 "O resto ficou de fora porque não há histórico gratuito dos balanços como "
                 "eram na época. Empresas que quebraram ou saíram da bolsa também não aparecem.</p>")

    h.append("<h2>Todas as ações</h2><input id=busca placeholder='Buscar código' aria-label='Buscar código'>"
             "<div class=rol><table id=todas><thead><tr>")
    cols = [("Ação", None, None), ("Nota", "nota", lambda v: br(v, 0)), ("Preço", "preco", br), ("Justo", "preco_justo", br), ("Desconto", "desconto", lambda v: por(v) if v > 0 else "sem"), ("P/L", "pl", lambda v: br(v, 1)),
            ("P/VP", "pvp", lambda v: br(v, 1)), ("ROE", "roe", por), ("Divid.", "dy", lambda v: por(v, 1)),
            ("12 meses", "ret_12m", por), ("Volat.", "vol", por), ("Alertas ⛔", "graves", lambda v: br(v, 0))]
    h.append("".join(f"<th><button>{c[0]}</button></th>" for c in cols) + "</tr></thead><tbody>")
    for p, l in d.iterrows():
        cel = f'<td data-v="{escape(p)}">{escape(p)}'
        for _, c, f in cols[1:]:
            v = l[c]
            vazio = pd.isna(v) or (v == 0 and c in ("pl", "pvp", "roe"))
            cel += f'<td data-v="{"" if vazio else float(v)}">{"–" if vazio else f(v)}'
        h.append(f"<tr>{cel}</tr>")
    h.append("</tbody></table></div>")
    h.append("<h2>Antes de investir</h2><p>Este relatório não conhece sua renda, suas dívidas, sua reserva de emergência nem seu "
             "prazo, e não lê notícias nem balanços. Confira os números no site de relações com investidores da empresa. "
             "Não é recomendação de investimento.</p>")
    js = json.dumps(dados).replace("<", "\\u003c")
    return ("<!DOCTYPE html><html lang=pt-BR><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>Análise de ações</title><style>{CSS}</style></head><body><div class=ra><main>{''.join(h)}</main></div>"
            f"<script type='application/json' id=dados>{js}</script><script>{JS}</script></body></html>")


# ─────────────────────────────── DEMONSTRAÇÃO ───────────────────────────────
def dados_demo(anos, semente=7):
    """Dados aleatórios, só para ver o programa funcionando sem internet."""
    g = np.random.default_rng(semente)
    nomes = [f"X{chr(65 + i // 26)}{chr(65 + i % 26)}{chr(90 - i % 26)}3" for i in range(60)]
    dias = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=int(252 * (anos + 1.2)))
    T, N = len(dias), len(nomes)
    mercado = g.normal(0.0003, 0.011, T)
    beta, vol = g.uniform(0.5, 1.5, N), g.uniform(0.010, 0.030, N)
    r = mercado[:, None] * beta + g.normal(0, 1, (T, N)) * vol + 0.0001
    precos = pd.DataFrame(20 * np.exp(np.cumsum(r, axis=0)), index=dias, columns=nomes)
    fin = np.arange(N) < 8
    roe = g.normal(0.14, 0.10, N)
    pvp = np.clip(1 + roe * 6 + g.normal(0, 0.6, N), 0.3, None)
    f = pd.DataFrame({"preco": precos.iloc[-1].values, "pl": pvp / roe, "pvp": pvp,
                      "dy": np.clip(g.normal(0.05, 0.04, N), 0, None), "pebit": np.where(fin, 0, pvp / roe * .7),
                      "evebit": np.where(fin, 0, pvp / roe * .9), "mrg_ebit": np.where(fin, 0, g.normal(.15, .1, N)),
                      "mrg_liq": np.where(fin, 0, g.normal(.1, .08, N)), "liq_corr": np.where(fin, 0, g.uniform(.6, 3, N)),
                      "roic": np.where(fin, 0, roe * .8), "roe": roe, "liquidez": g.uniform(6e6, 1e9, N),
                      "patrimonio": g.uniform(1e9, 1e11, N), "divida": np.where(fin, 0, g.uniform(-.3, 2.6, N)),
                      "cresc": g.normal(.08, .1, N)}, index=nomes)
    ibov = pd.Series(1e5 * np.exp(np.cumsum(mercado)), index=dias)
    return f, precos, ibov, pd.Series(0.0004, index=dias)


# ─────────────────────────────── EXECUÇÃO ───────────────────────────────
def executar(perfil="subvalorizadas", valor=10_000, n=10, anos=8, acoes="", saida="relatorio_acoes.html", demo=False, modelo=None):
    if perfil not in PERFIS:
        raise ValueError("Perfil inválido. Use: " + ", ".join(PERFIS))
    if valor <= 0 or n < 2 or anos < 2:
        raise ValueError("Use valor maior que zero, pelo menos 2 ações e pelo menos 2 anos.")
    pedidos = list(dict.fromkeys(re.findall(r"[A-Z0-9]{4}\d{1,2}", acoes.upper())))
    fonte = "dados fictícios"
    if demo:
        f, precos, ibov, cdi = dados_demo(anos)
        f = filtrar_universo(f, pedidos)
    else:
        print("1/4 Baixando indicadores...")
        try:
            f, fonte = baixar_fundamentus(), "Fundamentus"
        except Exception as e:
            print(f"  Fundamentus indisponível ({type(e).__name__}: {e}).\n  Usando o Yahoo com uma lista menor; demora uns minutos.")
            f, fonte = baixar_indicadores_yahoo(pedidos or LISTA_RESERVA), "Yahoo Finance (lista reduzida)"
        f = filtrar_universo(f, pedidos)
        if f.empty:
            raise RuntimeError("Nenhuma ação passou pelos filtros.")
        print(f"2/4 Baixando preços de {len(f)} ações...")
        precos, ibov = baixar_precos(list(f.index), anos)
        cdi = baixar_cdi(precos.index[0])
    if 0 < len(pedidos) < 15:
        print("  Aviso: a nota é comparativa. Com poucas ações, ela diz só qual é a melhor DESTA lista.")
    print("3/4 Calculando notas, carteira e teste no passado...")
    m = metricas_preco(precos, ibov)
    m["preco_yahoo"] = precos.ffill().iloc[-1]
    d = pontuar(f, m, perfil)
    candidatas = d[d["situacao"] == "subvalorizada"] if perfil == "subvalorizadas" else d
    cart = montar_carteira(candidatas, precos, n, valor)
    b = backtest(precos, ibov, cdi, n, anos, perfil)

    print("4/4 Gerando relatório...")
    saida = Path(saida)
    html = gerar_html(d, cart, b, perfil, valor, demo, fonte, modelo)
    saida.write_text(html, encoding="utf-8")
    csv = d.drop(columns=["alertas", "motivos"]).assign(motivos=["; ".join(m) for m in d["motivos"]], alertas=["; ".join(t for _, t in a) for a in d["alertas"]])
    csv.to_csv(saida.with_suffix(".csv"), sep=";", decimal=",", encoding="utf-8-sig", index_label="papel")

    sub = d[d["situacao"] == "subvalorizada"].sort_values("desconto", ascending=False)
    print("\nPOSSÍVEIS SUBVALORIZADAS" + (" (FICTÍCIAS)" if demo else "") + ("" if len(sub) else ": nenhuma hoje"))
    for p, l in sub.head(15).iterrows():
        print(f"  {p:<7} preço {br(l['preco']):>8}   justo {br(l['preco_justo']):>8}   desconto {por(l['desconto'])}")
    print("\nMELHORES NOTAS" + (" (FICTÍCIAS)" if demo else ""))
    for p, l in d.head(10).iterrows():
        print(f"  {l['posicao']:>2}. {p:<7} {l['nota']:3.0f}" + ("  [alerta grave]" if l["graves"] else ""))
    if b:
        print("\nTESTE NO PASSADO:", ". ".join(veredito(b)))
    print(f"\nRelatório: {saida.resolve()}\nPlanilha:  {saida.with_suffix('.csv').resolve()}")
    return html


def main():
    a = argparse.ArgumentParser(description="Analisador de ações da B3")
    a.add_argument("--perfil", choices=PERFIS, default="subvalorizadas")
    a.add_argument("--valor", type=float, default=10_000, help="valor do exemplo de carteira, em R$")
    a.add_argument("--n", type=int, default=10, help="número de ações na carteira")
    a.add_argument("--anos", type=int, default=8, help="anos do teste no passado")
    a.add_argument("--acoes", default="", help="analisar só estas, ex.: PETR4,ITUB4")
    a.add_argument("--saida", default="relatorio_acoes.html")
    a.add_argument("--demo", action="store_true", help="dados fictícios, sem internet")
    try:
        executar(**vars(a.parse_args()))
    except (RuntimeError, ValueError) as e:
        sys.exit(f"Erro: {e}")


if __name__ == "__main__":
    main()
