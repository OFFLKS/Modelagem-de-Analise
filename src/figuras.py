"""Figuras da exploração de treino e da avaliação no teste reservado."""

import matplotlib
import numpy as np
from sklearn.metrics import roc_curve

# Permite a geração de arquivos também em máquinas sem interface gráfica.
matplotlib.use("Agg")
from matplotlib import pyplot as plt


CORES = ("#12776c", "#a24637")
CLASSES = ("Benigno", "Maligno")
MODELOS = {"logistica": "Regressão logística", "mlp": "MLP"}


def salvar(figura, pasta, nome):
    figura.savefig(pasta / nome, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(figura)


def distribuicoes(pasta, x_treino, y_treino):
    figura, eixos = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for coluna, (eixo, titulo) in enumerate(zip(eixos, ["Raio médio", "Textura média"])):
        bordas = np.histogram_bin_edges(x_treino[:, coluna], bins=16)
        for classe, (cor, rotulo) in enumerate(zip(CORES, CLASSES)):
            eixo.hist(
                x_treino[y_treino == classe, coluna], bins=bordas, histtype="step",
                linewidth=1.8, color=cor, label=rotulo,
            )
        eixo.set(xlabel=titulo, ylabel="Amostras de treino")
        eixo.legend(frameon=False)
    salvar(figura, pasta, "eda.png")


def matrizes(pasta, y_teste, supervisionados):
    figura, eixos = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    limite = max(np.bincount(y_teste))
    for eixo, (nome, modelo) in zip(eixos, supervisionados.items()):
        matriz = np.asarray(modelo["teste"]["matriz"])
        eixo.imshow(matriz, cmap="Blues", vmin=0, vmax=limite)
        for (linha, coluna), valor in np.ndenumerate(matriz):
            cor = "white" if valor > 35 else "#142e35"
            eixo.text(coluna, linha, str(valor), color=cor, ha="center", va="center", size=16)
        eixo.set(
            xticks=[0, 1], yticks=[0, 1], xticklabels=CLASSES, yticklabels=CLASSES,
            xlabel="Previsão", ylabel="Referência", title=MODELOS[nome],
        )
    salvar(figura, pasta, "confusao.png")


def curvas_roc(pasta, y_teste, supervisionados, probabilidades):
    figura, eixo = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
    for (nome, probabilidade), cor in zip(probabilidades.items(), CORES):
        fpr, tpr, _ = roc_curve(y_teste, probabilidade)
        auc = supervisionados[nome]["teste"]["auc"]
        eixo.plot(fpr, tpr, color=cor, label=f"{MODELOS[nome]} (AUC {auc:.3f})")
    eixo.plot([0, 1], [0, 1], ls=":", color="gray")
    eixo.set(
        xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos",
        xlim=(-0.02, 1.02), ylim=(-0.02, 1.02),
    )
    eixo.legend(loc="lower right", frameon=False)
    salvar(figura, pasta, "roc.png")


def projecoes(pasta, y_teste, pcs, ld1, variancia):
    figura, (pca, lda) = plt.subplots(1, 2, figsize=(9, 3.25), layout="constrained")
    bordas = np.histogram_bin_edges(ld1, bins=14)
    for classe, (cor, rotulo, marca) in enumerate(zip(CORES, CLASSES, ("o", "^"))):
        filtro = y_teste == classe
        pca.scatter(
            pcs[filtro, 0], pcs[filtro, 1], s=22, alpha=0.78, c=cor, marker=marca, label=rotulo
        )
        lda.hist(
            ld1[filtro], bins=bordas, histtype="step", color=cor, linewidth=1.8, label=rotulo
        )
    pca.set(xlabel=f"PC1 ({variancia[0]:.1%})", ylabel=f"PC2 ({variancia[1]:.1%})")
    lda.set(xlabel="Eixo discriminante LD1", ylabel="Amostras de teste")
    pca.legend(frameon=False)
    lda.legend(frameon=False)
    salvar(figura, pasta, "projecoes.png")


def agrupamentos(pasta, grupos, pcs):
    figura, eixo = plt.subplots(figsize=(5.4, 3.7), layout="constrained")
    for grupo in np.unique(grupos):
        selecao = grupos == grupo
        eixo.scatter(pcs[selecao, 0], pcs[selecao, 1], s=24, alpha=0.8, label=f"Grupo {grupo}")
    eixo.legend(frameon=False)
    eixo.set(xlabel="PC1", ylabel="PC2")
    salvar(figura, pasta, "grupos.png")


def exportar(pasta, x, y, treino, teste, supervisionados, probabilidades, grupos, pcs, ld1, variancia):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    distribuicoes(pasta, x[treino], y[treino])
    matrizes(pasta, y[teste], supervisionados)
    curvas_roc(pasta, y[teste], supervisionados, probabilidades)
    projecoes(pasta, y[teste], pcs, ld1, variancia)
    agrupamentos(pasta, grupos, pcs)
