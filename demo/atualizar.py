"""Recria os dados do explorador com as previsões de teste e atributos originais."""

import csv
import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer


DEMO = Path(__file__).resolve().parent
RESULTADOS = DEMO.parent / "resultados"


def main():
    base = load_breast_cancer()
    medidas = {
        "raio": "mean radius",
        "textura": "mean texture",
        "perimetro": "mean perimeter",
        "area": "mean area",
    }
    indices = {chave: list(base.feature_names).index(nome) for chave, nome in medidas.items()}
    casos = []
    with (RESULTADOS / "predicoes_teste.csv").open(encoding="utf-8-sig", newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            indice = int(linha["indice"])
            caso = {
                "id": indice,
                "real": int(linha["real"]),
                "rl": int(linha["pred_logistica"]),
                "mlp": int(linha["pred_mlp"]),
                "p_rl": float(linha["p_logistica"]),
                "p_mlp": float(linha["p_mlp"]),
                "grupo": int(linha["cluster"]),
            }
            if caso["real"] != int(base.target_names[base.target[indice]] == "malignant"):
                raise ValueError(f"Rótulo do CSV incompatível com a base no índice {indice}.")
            for chave, coluna in indices.items():
                caso[chave] = float(base.data[indice, coluna])
            casos.append(caso)
    casos.sort(key=lambda caso: caso["id"])
    if not casos or len({c["id"] for c in casos}) != len(casos):
        raise ValueError("O conjunto de teste está vazio ou contém índices repetidos.")
    conteudo = json.dumps(casos, ensure_ascii=False, indent=None, allow_nan=False)
    (DEMO / "casos.js").write_text("window.casos = " + conteudo + ";\n", encoding="utf-8")
    print(f"Explorador atualizado com {len(casos)} amostras de teste.")


if __name__ == "__main__":
    main()
