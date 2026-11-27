# Modelagem de Análise

## Classificação de massas mamárias a partir de medidas dos núcleos celulares

**Lucas Emanoel Cerutti** · Sistemas de Informação · UniSales · 2026/2

Disciplina de Modelagem de Análise e Aquisição de Padrões em IA · Professor Alexandre Barbosa de Souza

Qual é a capacidade de um modelo de distinguir massas benignas e malignas quando recebe apenas medidas extraídas de uma imagem de citologia? Este projeto compara regressão logística, uma rede neural perceptron multicamadas (MLP) e agrupamento K-Means na base pública Wisconsin Diagnostic Breast Cancer. A classe positiva adotada é **maligno**.

O [relatório técnico em PDF](relatorio/relatorio-tecnico.pdf) reúne o método, as figuras e a discussão dos resultados. Para editar o artigo no Overleaf, importe o [pacote LaTeX com as figuras](relatorio/overleaf.zip) e selecione `main.tex` como documento principal.

## Explorar o sistema

Baixe o repositório e abra [o explorador de casos](demo/index.html) em um navegador. O painel funciona localmente, inclusive sem conexão e sem instalar Python. Selecione um classificador e use o filtro **Falsos negativos** para localizar casos malignos classificados como benignos. Em cada ficha, compare a previsão dos dois classificadores, a estimativa de malignidade, quatro medidas da amostra e o grupo atribuído pelo K-Means. O índice identifica a linha da base usada no experimento.

### Conversar sobre as amostras

Com o ambiente Python preparado, no Windows dê dois cliques em **Conversar.cmd** na pasta do projeto. Uma janela do navegador abre o chat local. Mantenha o terminal aberto enquanto conversa. Também é possível iniciar pelo PowerShell:

```powershell
.\.venv\Scripts\python.exe src/conversar.py
```

Experimente **“O que aconteceu com a amostra 73?”**, depois **“E a 205?”**. Para comparar os erros, pergunte **“Em quais casos os modelos discordaram?”**. O chat aplica os classificadores salvos às medidas do índice solicitado e consulta as previsões e métricas do experimento. Os índices de 0 a 568 cobrem a base completa. A resposta informa quando uma linha fez parte do treino.

O modo de consulta responde a essas perguntas em português usando os dados do projeto, inclusive offline. Se o Ollama estiver ativo com um modelo de texto local compatível, perguntas abertas também podem receber explicações geradas a partir desses resultados. A interface identifica a origem de cada resposta. O chat abre apenas neste computador e o histórico da aba é descartado ao recarregar ou iniciar uma nova conversa.

Para listar os índices pelo diagnóstico de referência, pergunte **“Quais amostras são malignas?”**. Essa consulta considera toda a base. **“Quais amostras foram classificadas como malignas?”** consulta as previsões no teste e mostra uma lista por classificador. Você pode especificar o recorte ou o modelo, por exemplo **“Quais amostras do teste a MLP classificou como benignas?”**.

## Dados e tarefa

A base reúne 569 observações com 30 atributos numéricos. São dez características dos núcleos celulares, cada uma resumida pela média, pelo erro-padrão e pela média dos três maiores valores observados. O rótulo de referência classifica 357 amostras como benignas e 212 como malignas. O sistema recebe esses atributos já extraídos. A cópia redistribuída pelo scikit-learn permite repetir a aquisição sem baixar arquivos de pacientes. [Base e licença CC BY 4.0 na UCI](https://doi.org/10.24432/C5DW2B) · [Carregador do scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)

A regressão logística e a MLP aprendem com os rótulos. O K-Means aprende agrupamentos a partir das distâncias entre amostras. Uma boa separação geométrica e um bom desempenho de classificação respondem a perguntas diferentes.

## Interpretar os resultados

O **recall de malignidade** mede a fração dos casos malignos reconhecida pelo classificador. A **precisão** mede a fração de malignos entre os casos que ele previu como tal. A **silhueta** descreve quão próxima cada observação está de seu próprio grupo em relação aos demais. O relatório apresenta ainda a análise dos erros, a preparação dos dados e os limites de generalização.

O conjunto é histórico e de origem institucional específica. O experimento não dispõe de metadados suficientes para estimar disparidades demográficas nem de validação prospectiva externa. A demonstração utiliza exclusivamente amostras públicas e tem finalidade acadêmica.

### O que aconteceu no teste

O teste reservado continha 72 observações benignas e 42 malignas. Na classificação com limiar de 0,5, os dois modelos reconheceram 39 das 42 malignas e 71 das 72 benignas.

| Modelo | Acurácia | Precisão de malignidade | Recall de malignidade | F1 de malignidade | AUC ROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regressão logística | 96,49% | 97,50% | 92,86% | 95,12% | 0,9960 |
| MLP com duas camadas ocultas | 96,49% | 97,50% | 92,86% | 95,12% | 0,9696 |

Os dois classificadores tiveram os mesmos três falsos negativos (índices 73, 190 e 205). Os falsos positivos foram diferentes, no índice 455 para a regressão e 410 para a MLP. A AUC mede a ordenação dos casos ao longo dos limiares possíveis, o que explica como ela pode diferir mesmo quando as matrizes de confusão coincidem. [Previsões por amostra](resultados/predicoes_teste.csv)

O K-Means selecionou dois grupos pela silhueta média de validação. No teste, a silhueta foi **0,3174** e o índice de Rand ajustado (ARI) em relação aos diagnósticos foi **0,6169**. Ambos os grupos reuniram exemplos das duas classes. [Resultados completos](resultados/metricas.json)

## Reproduzir em Python

O ambiente utilizado foi Python 3.13. Os comandos abaixo partem da raiz do repositório. No Windows com PowerShell, a ativação do ambiente é opcional quando se chama seu executável diretamente.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/treinar.py
.\.venv\Scripts\python.exe demo/atualizar.py
```

No Linux ou macOS, crie o ambiente com `python3.13 -m venv .venv` e use `.venv/bin/python` nas três linhas seguintes. A instalação das dependências requer acesso à internet. O treinamento utiliza a base distribuída com o scikit-learn.

Para executar os classificadores em um caso de teste, use o índice exibido no explorador. Para uma nova entrada numérica, use um JSON com os 30 atributos nomeados como os do exemplo. Em ambos os casos o comando carrega o modelo treinado.

```powershell
.\.venv\Scripts\python.exe src/treinar.py --amostra 73
.\.venv\Scripts\python.exe src/treinar.py --entrada exemplos/amostra-120.json
```

## Protocolo experimental

1. Reserve 20% das linhas para teste por amostragem estratificada, com semente 42. Use as outras 455 para ajustar os modelos e os hiperparâmetros.
2. Na regressão e na MLP, selecione os hiperparâmetros pelo F1 de malignidade em cinco partições estratificadas de treino. Em cada rodada, a imputação pela mediana e a padronização são ajustadas apenas na parte usada para aprender. Todos os atributos de entrada são numéricos.
3. Para K-Means, teste de dois a seis grupos em cinco partições de treino. Escolha o número de grupos pela silhueta média nos folds de validação. Compare os grupos com os rótulos apenas na avaliação externa do agrupamento.
4. Ajuste PCA e LDA no treino e projete o teste para visualização. Com o mesmo protocolo de validação, compare a regressão em escala original, padronizada e após PCA com 95% de variância.
5. Avalie o teste reservado após a seleção. O arquivo de métricas registra os melhores parâmetros, o desvio entre partições, os resultados de teste e a composição dos grupos. A pasta [resultados](resultados/) contém as figuras, as previsões e os dois classificadores serializados.
