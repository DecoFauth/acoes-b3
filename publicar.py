"""Gera o site em docs/. Se algo falhar, nada é trocado e o site anterior continua no ar."""
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

import analisador_acoes as A

DOCS = Path(__file__).parent / "docs"


def publicar(demo=False):
    sinais = DOCS / "sinais.json"
    modelo = json.loads(sinais.read_text(encoding="utf-8")) if sinais.exists() else None
    with tempfile.TemporaryDirectory() as t:
        html = A.executar(saida=Path(t) / "index.html", demo=demo, modelo=modelo)
        tabela = (Path(t) / "index.csv").read_bytes()
    link = "<p class=s><a href='acoes.csv' style='color:inherit'>Baixar a planilha completa</a></p>"
    html = html.replace("<h2>Antes de investir</h2>", link + "<h2>Antes de investir</h2>")
    (DOCS / "historico").mkdir(parents=True, exist_ok=True)
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    (DOCS / "acoes.csv").write_bytes(tabela)
    # Uma foto por semana: com o tempo, permite conferir se as "subvalorizadas" subiram mesmo.
    ano, semana, _ = date.today().isocalendar()
    foto = DOCS / "historico" / f"{ano}-S{semana:02d}.csv"
    if not foto.exists():
        d = pd.read_csv(DOCS / "acoes.csv", sep=";", decimal=",")
        d[["papel", "preco", "preco_justo", "desconto", "situacao", "nota"]].to_csv(foto, index=False)


if __name__ == "__main__":
    publicar(demo="--demo" in sys.argv)
