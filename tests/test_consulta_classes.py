"""Regressão da listagem de diagnósticos e previsões pela conversa local."""

import csv
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.datasets import load_breast_cancer

PROJETO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJETO / "src"))
from conversar import Conversa


class ListagemDeClassesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conversa = Conversa()
        base = load_breast_cancer()
        cls.base = set(range(len(base.target)))
        cls.malignas = {
            i for i, rotulo in enumerate(base.target) if base.target_names[rotulo] == "malignant"
        }
        caminho = PROJETO / "resultados" / "predicoes_teste.csv"
        with caminho.open(encoding="utf-8-sig", newline="") as arquivo:
            cls.previsoes = {int(linha["indice"]): linha for linha in csv.DictReader(arquivo)}

    def setUp(self):
        # Cada teste começa uma conversa sem depender de modelos externos ao experimento.
        self.contexto = {}
        self.historico = []

    def perguntar(self, pergunta):
        with patch("conversar.modelo_disponivel", return_value=None):
            resposta = self.conversa.responder({
                "pergunta": pergunta, "contexto": self.contexto, "historico": self.historico,
            })
        self.contexto = resposta["contexto"]
        self.historico.extend([
            {"role": "user", "content": pergunta}, {"role": "assistant", "content": resposta["texto"]},
        ])
        return resposta["texto"]

    def listas(self, texto):
        # As contagens no cabeçalho também são inteiros. Só o trecho após o marcador contém IDs.
        linhas = {}
        for linha in texto.splitlines():
            cabecalho, marcador, valores = linha.partition("Índices: ")
            if marcador:
                self.assertNotIn(cabecalho, linhas)
                linhas[cabecalho] = [int(n) for n in re.findall(r"\b\d+\b", valores)]
        self.assertTrue(linhas, "Esperava uma lista explícita de índices na resposta: " + texto)
        return linhas

    def verificar_referencia(self, texto, indices, tamanho):
        linhas = self.listas(texto)
        self.assertEqual(len(linhas), 1)
        cabecalho, valores = next(iter(linhas.items()))
        self.assertIn(f"({len(indices)} de {tamanho})", cabecalho)
        self.assertCountEqual(valores, indices)

    def verificar_modelos(self, texto, esperados):
        linhas = self.listas(texto)
        self.assertEqual(len(linhas), len(esperados))
        for nome, indices in esperados.items():
            with self.subTest(modelo=nome):
                correspondentes = [valores for cab, valores in linhas.items() if nome.casefold() in cab.casefold()]
                self.assertEqual(len(correspondentes), 1, f"Esperava uma linha para {nome}: {list(linhas)}")
                self.assertCountEqual(correspondentes[0], indices)

    def previstos(self, coluna, classe):
        return {i for i, r in self.previsoes.items() if int(r[coluna]) == classe}

    def test_duas_perguntas_da_captura_na_mesma_conversa(self):
        referencia = self.perguntar("quais amostras sao malignas")
        self.verificar_referencia(referencia, self.malignas, len(self.base))

        classificacao = self.perguntar("quais amostras foram classificadas como malignas?")
        self.verificar_modelos(classificacao, {
            "Regressão logística": self.previstos("pred_logistica", 1),
            "MLP": self.previstos("pred_mlp", 1),
        })

    def test_diagnostico_benigno_da_base(self):
        texto = self.perguntar("Quais amostras são benignas?")
        self.verificar_referencia(texto, self.base - self.malignas, len(self.base))

    def test_referencia_no_teste_e_no_treino(self):
        teste = set(self.previsoes)
        for nome, recorte in [("teste", teste), ("treino", self.base - teste)]:
            with self.subTest(recorte=nome):
                texto = self.perguntar(f"Quais amostras do {nome} são malignas?")
                self.verificar_referencia(texto, self.malignas & recorte, len(recorte))

    def test_previsoes_benignas_de_um_unico_modelo(self):
        texto = self.perguntar("Quais amostras do teste a MLP classificou como benignas?")
        self.verificar_modelos(texto, {"MLP": self.previstos("pred_mlp", 0)})

    def test_continuacao_preserva_o_modelo_e_o_recorte(self):
        self.perguntar("Quais amostras a regressão classificou como malignas no teste?")
        texto = self.perguntar("E as benignas?")
        self.verificar_modelos(texto, {"Regressão logística": self.previstos("pred_logistica", 0)})

    def test_na_base_completa_preve_com_os_modelos_salvos(self):
        texto = self.perguntar("Quais amostras da base completa a MLP classificou como malignas?")
        base = load_breast_cancer()
        previsoes = self.conversa.consulta.modelos["mlp"].predict(base.data)
        self.verificar_modelos(texto, {"MLP": {i for i, p in enumerate(previsoes) if p == 1}})
        self.assertIn("treinar", texto)

    def test_referencia_maligna_com_previsao_benigna(self):
        texto = self.perguntar("Quais amostras malignas os modelos classificaram como benignas?")
        malignas_no_teste = self.previstos("real", 1)
        esperados = {
            "Regressão logística": malignas_no_teste & self.previstos("pred_logistica", 0),
            "MLP": malignas_no_teste & self.previstos("pred_mlp", 0),
        }
        self.assertEqual([len(indices) for indices in esperados.values()], [3, 3])
        self.verificar_modelos(texto, esperados)

    def test_definicao_de_maligno_continua_disponivel(self):
        texto = self.perguntar("O que significa maligno na base WDBC?")
        self.assertNotIn("Índices:", texto)
        self.assertIn("maligno", texto.casefold())
        self.assertIn("diagnóstico", texto.casefold())
        self.assertRegex(texto.casefold(), r"maligno\s+como\s+1|classe positiva")


if __name__ == "__main__":
    unittest.main()
