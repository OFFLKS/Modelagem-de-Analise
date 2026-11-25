"""Treina os modelos WDBC ou aplica os classificadores salvos a uma amostra."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


PASTA = Path(__file__).resolve().parents[1] / "resultados"
SEMENTE = 42


def preparar():
    """Instancia etapas independentes para ajustar em cada partição de treino."""
    return [
        ("imputacao", SimpleImputer(strategy="median")),
        ("escala", StandardScaler()),
    ]


def medidas(referencia, previsao, probabilidade):
    return {
        "acuracia": accuracy_score(referencia, previsao),
        "precisao": precision_score(referencia, previsao),
        "recall": recall_score(referencia, previsao),
        "f1": f1_score(referencia, previsao),
        "auc": roc_auc_score(referencia, probabilidade),
        "matriz": confusion_matrix(referencia, previsao, labels=[0, 1]).tolist(),
    }


def supervisionados(x, y, treino, teste, cv):
    configuracoes = {
        "logistica": (
            LogisticRegression(max_iter=5000, random_state=SEMENTE),
            {"modelo__C": [0.01, 0.1, 1, 10]},
        ),
        "mlp": (
            MLPClassifier(solver="lbfgs", max_iter=1500, random_state=SEMENTE),
            {
                "modelo__hidden_layer_sizes": [(16, 8), (32, 16)],
                "modelo__alpha": [0.01, 0.1, 1],
            },
        ),
    }
    modelos, probabilidades, previsoes, resumo = {}, {}, {}, {}
    for nome, (algoritmo, grade) in configuracoes.items():
        estimador = Pipeline(preparar() + [("modelo", algoritmo)])
        busca = GridSearchCV(estimador, grade, scoring="f1", cv=cv, error_score="raise")
        busca.fit(x[treino], y[treino])
        modelos[nome] = busca.best_estimator_
        probabilidades[nome] = busca.predict_proba(x[teste])[:, 1]
        previsoes[nome] = busca.predict(x[teste])
        resumo[nome] = {
            "parametros": busca.best_params_,
            "f1_cv": float(busca.best_score_),
            "dp_cv": float(busca.cv_results_["std_test_score"][busca.best_index_]),
            "teste": medidas(y[teste], previsoes[nome], probabilidades[nome]),
        }
    return modelos, probabilidades, previsoes, resumo


def agrupar(x, y, treino, teste):
    # A partição, a seleção do número de grupos e o ajuste do K-Means ignoram os rótulos
    # dentro do treino. A classe real entra na comparação externa de grupos no teste.
    folds = KFold(5, shuffle=True, random_state=SEMENTE)
    grade = {}
    for k in range(2, 7):
        silhuetas = []
        for ajuste, validacao in folds.split(treino):
            preparo = Pipeline(preparar())
            x_ajuste = preparo.fit_transform(x[treino[ajuste]])
            x_validacao = preparo.transform(x[treino[validacao]])
            estimador = KMeans(n_clusters=k, n_init=20, random_state=SEMENTE)
            estimador.fit(x_ajuste)
            silhuetas.append(silhouette_score(x_validacao, estimador.predict(x_validacao)))
        grade[k] = {"media": float(np.mean(silhuetas)), "desvio": float(np.std(silhuetas))}

    melhor_k = max(grade, key=lambda k: grade[k]["media"])
    preparo = Pipeline(preparar())
    x_treino = preparo.fit_transform(x[treino])
    x_teste = preparo.transform(x[teste])
    estimador = KMeans(n_clusters=melhor_k, n_init=20, random_state=SEMENTE).fit(x_treino)
    grupos = estimador.predict(x_teste)
    resumo = {
        "k": melhor_k,
        "selecao": grade,
        "silhueta_teste": silhouette_score(x_teste, grupos),
        "ari_teste": adjusted_rand_score(y[teste], grupos),
        "composicao": {
            int(g): np.bincount(y[teste][grupos == g], minlength=2).tolist()
            for g in np.unique(grupos)
        },
    }
    return grupos, resumo


def ablacao(x, y, treino, cv):
    """Mantém o estimador e os folds, variando a representação das entradas."""
    variantes = {
        "escala_original": [],
        "padronizada": [("escala", StandardScaler())],
        "pca_95": [
            ("escala", StandardScaler()),
            ("pca", PCA(n_components=0.95, svd_solver="full")),
        ],
    }
    resumo = {}
    for nome, passos in variantes.items():
        # Liblinear converge também nas escalas originais deste conjunto.
        modelo = LogisticRegression(C=1, solver="liblinear", max_iter=15000, random_state=SEMENTE)
        estimador = Pipeline(
            [("imputacao", SimpleImputer(strategy="median")), *passos, ("modelo", modelo)]
        )
        escores = cross_val_score(estimador, x[treino], y[treino], cv=cv, scoring="f1")
        resumo[nome] = {"f1_cv": float(escores.mean()), "dp_cv": float(escores.std())}
    return resumo


def descrever_dados(x, y):
    identificador = hashlib.sha256(x.astype("<f8").tobytes() + y.astype("uint8").tobytes())
    return {
        "amostras": len(y),
        "atributos": x.shape[1],
        "contagem": np.bincount(y).tolist(),
        "nulos": int(np.isnan(x).sum()),
        "duplicatas": len(x) - len(np.unique(x, axis=0)),
        "hash_sha256": identificador.hexdigest(),
    }


def salvar_previsoes(teste, y, previsoes, probabilidades, grupos):
    campos = ["indice", "real", "pred_logistica", "pred_mlp", "p_logistica", "p_mlp", "cluster"]
    with (PASTA / "predicoes_teste.csv").open("w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(campos)
        escritor.writerows(zip(
            teste, y[teste], previsoes["logistica"], previsoes["mlp"],
            probabilidades["logistica"], probabilidades["mlp"], grupos, strict=True,
        ))


def executar():
    from figuras import exportar

    base = load_breast_cancer()
    x = base.data
    y = (base.target_names[base.target] == "malignant").astype(int)
    treino, teste = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEMENTE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    modelos, probabilidades, previsoes, resumo_sup = supervisionados(x, y, treino, teste, cv)
    grupos, resumo_grupos = agrupar(x, y, treino, teste)

    # As bases de projeção são aprendidas no treino e aplicadas às amostras reservadas.
    preparo = Pipeline(preparar())
    x_treino = preparo.fit_transform(x[treino])
    x_teste = preparo.transform(x[teste])
    pca = PCA(svd_solver="full").fit(x_treino)
    lda = LinearDiscriminantAnalysis().fit(x_treino, y[treino])
    variancia = pca.explained_variance_ratio_
    saida = {
        "semente": SEMENTE,
        "versao_sklearn": sklearn.__version__,
        "dados": descrever_dados(x, y),
        "treino": {"n": len(treino), "classes": np.bincount(y[treino]).tolist()},
        "teste": {"n": len(teste), "classes": np.bincount(y[teste]).tolist()},
        "supervisionados": resumo_sup,
        "kmeans": resumo_grupos,
        "ablacao": ablacao(x, y, treino, cv),
        "pca": {
            "variancia_2d": variancia[:2].tolist(),
            "dimensoes_95": int(np.searchsorted(np.cumsum(variancia), 0.95) + 1),
        },
    }
    PASTA.mkdir(parents=True, exist_ok=True)
    salvar_previsoes(teste, y, previsoes, probabilidades, grupos)
    exportar(
        PASTA, x, y, treino, teste, resumo_sup, probabilidades, grupos,
        pca.transform(x_teste), lda.transform(x_teste)[:, 0], variancia,
    )
    registro = json.dumps(saida, indent=2, ensure_ascii=False) + "\n"
    (PASTA / "metricas.json").write_text(registro, encoding="utf-8")
    pacote = {"modelos": modelos, "teste": teste.tolist()}
    joblib.dump(pacote, PASTA / "classificadores.joblib", compress=3)
    print("Treinamento concluído.", PASTA)


def ler_entrada(caminho, atributos):
    """Lê os 30 atributos por nome, independentemente da ordem no JSON."""
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as erro:
        raise ValueError(f"Erro ao ler {caminho}: {erro}") from erro
    if not isinstance(dados, dict):
        raise ValueError("O JSON deve conter um objeto com os 30 atributos nomeados.")
    faltantes = set(atributos) - dados.keys()
    excedentes = dados.keys() - set(atributos)
    if faltantes or excedentes:
        detalhes = []
        if faltantes:
            detalhes.append("ausentes: " + ", ".join(sorted(faltantes)))
        if excedentes:
            detalhes.append("desconhecidos: " + ", ".join(sorted(excedentes)))
        raise ValueError("Atributos inválidos (" + " | ".join(detalhes) + ").")

    valores = []
    for nome in atributos:
        valor = dados[nome]
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise ValueError(f"O atributo '{nome}' deve ser numérico.")
        try:
            numero = float(valor)
        except OverflowError as erro:
            raise ValueError(f"O atributo '{nome}' excede a precisão disponível.") from erro
        if not math.isfinite(numero):
            raise ValueError(f"O atributo '{nome}' deve ser finito.")
        valores.append(numero)
    return np.asarray([valores], dtype=float)


def demonstrar(indice, entrada):
    pacote_path = PASTA / "classificadores.joblib"
    if not pacote_path.is_file():
        raise ValueError("Execute python src/treinar.py para gerar os classificadores.")
    pacote = joblib.load(pacote_path)
    dados = load_breast_cancer()
    if entrada is None:
        if indice not in pacote["teste"]:
            raise ValueError("Escolha um índice de resultados/predicoes_teste.csv.")
        amostra = dados.data[[indice]]
        referencia = "maligno" if dados.target_names[dados.target[indice]] == "malignant" else "benigno"
        print(f"Amostra {indice} | Referência: {referencia}")
    else:
        amostra = ler_entrada(entrada, dados.feature_names)
        print(f"Amostra de {entrada.name}")
    for nome, modelo in pacote["modelos"].items():
        previsao = "maligno" if modelo.predict(amostra)[0] else "benigno"
        probabilidade = modelo.predict_proba(amostra)[0, 1]
        print(f"{nome}: {previsao} | P(maligno) = {probabilidade:.4f}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    origem = cli.add_mutually_exclusive_group()
    origem.add_argument("--amostra", type=int, help="Índice da amostra pública de teste.")
    origem.add_argument("--entrada", type=Path, help="JSON com os 30 atributos WDBC por nome.")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        if args.amostra is None and args.entrada is None:
            executar()
        else:
            try:
                demonstrar(args.amostra, args.entrada)
            except ValueError as erro:
                cli.error(str(erro))
