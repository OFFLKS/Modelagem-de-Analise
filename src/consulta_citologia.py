"""Consultas verificáveis sobre a base WDBC e o experimento de classificação."""

import csv
import json
import re
import unicodedata
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer


RESULTADOS = Path(__file__).resolve().parents[1] / "resultados"
MODELOS = {"logistica": "Regressão logística", "mlp": "MLP"}
CLASSES = ("benigno", "maligno")
FONTE_CASOS = "Base WDBC do scikit-learn e resultados/classificadores.joblib."
FONTE_TESTE = "Resultados de teste em resultados/predicoes_teste.csv."
FONTE_METRICAS = "Resumo do experimento em resultados/metricas.json."
FONTE_BASE = "Diagnósticos da base pública WDBC, carregada pelo scikit-learn."


def normalizar(texto):
    caracteres = unicodedata.normalize("NFKD", texto.casefold())
    return " ".join("".join(c for c in caracteres if not unicodedata.combining(c)).split())


def decimal(valor, casas=4):
    return f"{valor:.{casas}f}".replace(".", ",")


def percentual(valor):
    if 0 < valor < 0.0001:
        return "menos de 0,01%"
    if 0.9999 < valor < 1:
        return "mais de 99,99%"
    return decimal(100 * valor, 2) + "%"


def lista(indices):
    return ", ".join(str(i) for i in sorted(indices))


def modelos_citados(texto):
    nomes = []
    if re.search(r"\b(logistic\w*|regressao|rl|lr)\b", texto):
        nomes.append("logistica")
    if re.search(r"\b(mlp|rede|redes|neural|perceptron)\b", texto):
        nomes.append("mlp")
    return nomes


def indices_citados(texto):
    # Preserva a distinção entre 'o caso 2', 'o grupo 2' e 'dois exemplos'.
    numeros = []
    for bloco in re.finditer(
        r"(?:\b(?:casos?|amostras?|indices?|registros?|linhas?|exemplares?|id)"
        r"\s*(?:de (?:indice|numero)\s*|n[º°.]?\s*)?[:#]?\s*|#)"
        r"(-?\d{1,10}\b(?:\s*(?:,|\be\b|\bvs\.?|\bcom\b)\s*(?:o\s+)?-?\d{1,10}\b)*)",
        texto,
    ):
        numeros.extend(map(int, re.findall(r"-?\d+", bloco[1])))
    continuacao = re.fullmatch(r"(?:e\s+)?(?:(?:o|a)\s+)?(-?\d{1,10})[?!. ]*", texto)
    if continuacao:
        numeros.append(int(continuacao[1]))
    if not numeros:
        conversa = re.search(
            r"(?:\b(?:fala|fale|diga|conta|conte|saber|detalhes?|probabilidade|chance|previsao)"
            r"\s+(?:sobre |d[oa] |d[oa] amostra )|\b(?:compare|compara|mostre|mostra)\s+)"
            r"(?:[oa] )?(-?\d{1,10})\b(?:\s*(?:com|e|vs\.?)\s*(?:[oa] )?(-?\d{1,10})\b)?",
            texto,
        )
        if conversa:
            numeros.extend(int(s) for s in conversa.groups() if s)
    return list(dict.fromkeys(numeros))


def filtro_de_classe(q, anterior, modelos_explicitos):
    """Identifica a classe pedida e separa diagnóstico de referência de previsão."""
    anterior = anterior if isinstance(anterior, dict) else {}
    rotulos = list(re.finditer(r"\b(malign|benign)[oa]s?\b", q))
    continuacao = bool(anterior) and bool(re.fullmatch(
        r"(?:e\s+)?(?:(?:as?|os?|pela?|pelo|no|na|do|da)\s+)*"
        r"(?:benign[oa]s?|malign[oa]s?|teste|treino|treinamento|base(?: completa)?|"
        r"mlp|rede(?: neural)?|(?:regressao )?logistica|quais(?: sao)?|quant[oa]s?)[?!. ]*", q
    ))
    if not rotulos and not continuacao:
        return None
    pede_lista = re.search(r"\b(quais|quant[oa]s?|list[ae]\w*|mostr[ae]\w*|exib[ae]|indices|ids|relacione)\b", q)
    if not (pede_lista or continuacao or re.fullmatch(r"(?:amostras|casos) (?:malign|benign)[oa]s[?!. ]*", q)):
        return None
    if re.search(r"\b(diferenca|signific\w*|probabilidade|escore|chance|atributos?|medidas?|caracteristicas?|fals[oa]s?|erro[s]?|escap\w*|perd\w*)\b", q):
        return None
    if re.search(r"\b(?:amostra|caso|registro|indice|linha)\s*[#:]?\s*\d+\b", q):
        return None  # Uma consulta individual continua a usar os classificadores diretamente.

    previsao = re.search(r"\b(?:classific\w*|predi\w*|prev[ei]\w*|marc\w*|apont\w*|consider\w*|identific\w*|rotul\w*)\b", q)
    referencia_explicita = re.search(r"\b(?:referencia|diagnostico|real(?:mente)?|reais|verdadeiramente)\b", q)
    predizer = bool(previsao or (modelos_explicitos and not referencia_explicita))
    if referencia_explicita and len(rotulos) == 1 and not modelos_explicitos:
        if not previsao or previsao[0] in ("classificacao", "rotulo", "rotulos"):
            predizer = False
    if continuacao and anterior.get("tipo") == "previsao":
        predizer = True
    classes = [int(m[1] == "malign") for m in rotulos]
    alvo = classes[-1] if classes else anterior.get("alvo")
    if alvo not in (0, 1):
        return None
    referencia = None
    if len(classes) > 1 and re.fullmatch(r"\s*(?:e|ou|/)\s*", q[rotulos[0].end():rotulos[1].start()]):
        return {"esclarecer": True}
    if predizer and len(classes) >= 2 and previsao:
        # "malignas classificadas como benignas" e "previstas como benignas mas eram malignas".
        if rotulos[0].start() < previsao.start():
            referencia = classes[0]
        else:
            alvo, referencia = classes[0], classes[-1]
    elif predizer and anterior.get("tipo") == "referencia" and re.search(r"\b(delas|deles|dessas|desses)\b", q):
        referencia = anterior.get("alvo")
    elif continuacao and predizer:
        referencia = anterior.get("referencia")
    if re.search(r"\bnao\s+(?:(?:foram|sao|eram|estao|as|os)\s+)*(?:classific|prev|predi|malign|benign)", q):
        alvo = 1 - alvo

    grupo = re.search(r"\b(?:grupo|cluster)\s*(-?\d+)\b", q)
    if re.search(r"\b(treino|treinamento)\b", q):
        recorte = "treino"
    elif re.search(r"\bteste\b", q):
        recorte = "teste"
    elif re.search(r"\b(base|dataset|conjunto (?:completo|inteiro)|todas as 569)\b", q):
        recorte = "base"
    elif continuacao or re.search(r"\b(delas|deles|dessas|desses)\b", q):
        recorte = anterior.get("recorte")
    else:
        recorte = None
    if recorte not in ("base", "treino", "teste"):
        recorte = "teste" if predizer or grupo else "base"
    return {"tipo": "previsao" if predizer else "referencia", "alvo": alvo,
            "referencia": referencia, "recorte": recorte,
            "grupo": grupo[1] if grupo else (anterior.get("grupo") if continuacao else None)}


class Consulta:
    def __init__(self):
        self.base = load_breast_cancer()
        self.metricas = json.loads((RESULTADOS / "metricas.json").read_text(encoding="utf-8"))
        with (RESULTADOS / "predicoes_teste.csv").open(encoding="utf-8", newline="") as arquivo:
            self.teste = {int(linha["indice"]): linha for linha in csv.DictReader(arquivo)}
        pacote = joblib.load(RESULTADOS / "classificadores.joblib")
        self.modelos = pacote["modelos"]

    def _listar_classe(self, filtro, modelos, q):
        recorte = filtro["recorte"]
        no_teste = set(self.teste)
        universo = range(len(self.base.target))
        if recorte == "teste":
            universo = sorted(no_teste)
        elif recorte == "treino":
            universo = [i for i in universo if i not in no_teste]
        nome_recorte = {"teste": "Teste reservado", "treino": "Treino", "base": "Base completa"}[recorte]
        grupo = filtro["grupo"]
        if grupo is not None:
            if recorte == "treino" or not isinstance(grupo, str) or grupo not in self.metricas["kmeans"]["composicao"]:
                return "Os grupos publicados são 0 e 1 e abrangem as amostras do teste reservado.", FONTE_TESTE
            universo = [i for i in sorted(no_teste) if self.teste[i]["cluster"] == grupo]
            nome_recorte = f"Grupo {grupo} do teste reservado"
        alvo = filtro["alvo"]
        quantidade = bool(re.search(r"\bquant[oa]s?\b", q)) and not re.search(r"\b(quais|indices|liste)\b", q)
        limite = re.search(r"\b(?:primeir[oa]s?|mostr[ae]|liste|exiba)\s+(?:as |os )?(\d+)\b", q)

        def descrever(titulo, selecionados):
            cabecalho = f"{nome_recorte} · {titulo} ({len(selecionados)} de {len(universo)})."
            if quantidade or not selecionados:
                return cabecalho
            if limite:
                n = int(limite[1])
                if n < len(selecionados):
                    cabecalho += f" Primeiros {n}."
                selecionados = selecionados[:n]
            return f"{cabecalho} Índices: {lista(selecionados)}."

        def classe_real(i):
            return int(self.base.target_names[self.base.target[i]] == "malignant")

        if filtro["tipo"] == "referencia":
            selecionados = [i for i in universo if classe_real(i) == alvo]
            fonte = FONTE_BASE + (" " + FONTE_TESTE if recorte != "base" or grupo is not None else "")
            return descrever(f"Diagnóstico de referência {CLASSES[alvo]}", selecionados), fonte

        ref = filtro["referencia"]
        comparacao = ""
        if ref in (0, 1):
            comparacao = f" com diagnóstico de referência {CLASSES[ref]}"
        resultados = {}
        for chave in modelos:
            if recorte == "teste" or grupo is not None:
                previstos = [int(self.teste[i][f"pred_{chave}"]) for i in universo]
            else:
                previstos = self.modelos[chave].predict(self.base.data[list(universo)])
            resultados[chave] = [i for i, p in zip(universo, previstos, strict=True)
                                 if p == alvo and (ref is None or classe_real(i) == ref)]
        rotulo_previsto = ("benignas", "malignas")[alvo]
        linhas = [descrever(f"{MODELOS[chave]} classificou como {rotulo_previsto}{comparacao}", ids)
                  for chave, ids in resultados.items()]
        if len(resultados) == 2 and re.search(r"\b(ambos|pelos dois|ao menos um|pelo menos um)\b", q):
            a, b = map(set, resultados.values())
            uniao = bool(re.search(r"(?:ao|pelo) menos um", q))
            titulo = "Ao menos um dos dois modelos" if uniao else "Em comum entre os dois modelos"
            linhas = [descrever(f"{titulo} · classificadas como {rotulo_previsto}{comparacao}", sorted(a | b if uniao else a & b))]
        if recorte != "teste" and grupo is None:
            linhas.append("Este recorte inclui amostras usadas para treinar os classificadores.")
        fonte = FONTE_TESTE if recorte == "teste" or grupo is not None else FONTE_CASOS
        return "\n".join(linhas), fonte

    def _caso(self, indice, modelos, pergunta):
        if not 0 <= indice < len(self.base.data):
            return f"O índice {indice} está fora da base pública. Os índices vão de 0 a {len(self.base.data) - 1}."
        linha = self.teste.get(indice)
        conjunto = "teste reservado" if linha else "treino dos modelos"
        amostra = self.base.data[[indice]]
        real = int(self.base.target_names[self.base.target[indice]] == "malignant")
        partes = [f"Amostra {indice} ({conjunto}). Diagnóstico de referência: {CLASSES[real]}."]
        if re.search(r"\b(grupo|cluster|agrupamento|k-?means)\b", pergunta):
            if linha:
                partes.append(f"O K-Means atribuiu esta amostra ao grupo {linha['cluster']}.")
            else:
                partes.append("A tabela de grupos publicada cobre apenas as amostras de teste.")
            return " ".join(partes)
        if re.search(r"\b(medidas?|atributos?|caracteristicas?|raio|textura|perimetro|area)\b", pergunta):
            medidas = zip(("raio", "textura", "perímetro", "área"), amostra[0, :4])
            filtro = [normalizar(s) for s in ("raio", "textura", "perímetro", "área")
                      if normalizar(s) in pergunta]
            valores = [f"{nome} {decimal(valor, 3)}" for nome, valor in medidas
                       if not filtro or normalizar(nome) in filtro]
            partes.append("Medidas médias dos núcleos: " + ", ".join(valores) + ".")
            return " ".join(partes)
        tem_erro = False
        for chave in modelos:
            modelo = self.modelos[chave]
            previsao = int(modelo.predict(amostra)[0])
            prob = modelo.predict_proba(amostra)[0, 1]
            if re.search(r"(probabilidade|chance|escore).{0,25}benign", pergunta):
                escore = f"escore de benignidade de {percentual(1 - prob)}"
            else:
                escore = f"escore de malignidade de {percentual(prob)}"
            avaliacao = "acertou" if previsao == real else "errou"
            partes.append(f"{MODELOS[chave]} {avaliacao}: previu {CLASSES[previsao]}, com {escore}.")
            tem_erro |= previsao != real
        if tem_erro:
            partes.append("É um falso negativo: um caso maligno previsto como benigno." if real
                          else "É um falso positivo: um caso benigno previsto como maligno.")
        if linha is None:
            partes.append("Como ela participou do ajuste, sua previsão não mede desempenho em teste.")
        if re.search(r"por que|porque|motivo", pergunta):
            partes.append("Os escores mostram a decisão dos modelos. O experimento não atribuiu uma causa individual ao resultado.")
        return " ".join(partes)

    def _erros(self, modelos, pergunta):
        somente_fn = bool(re.search(r"fals[oa]s? negativ|malign\w*.{0,25}(perd|escap|pass|err)|deix\w* (?:passar|escapar)", pergunta))
        somente_fp = bool(re.search(r"fals[oa]s? positiv|benign\w*.{0,25}(confund|err)", pergunta))
        partes, uniao, conjuntos = [], set(), []
        for chave in modelos:
            falsos_negativos, falsos_positivos = [], []
            for indice, linha in self.teste.items():
                real, previsto = int(linha["real"]), int(linha[f"pred_{chave}"])
                if real == 1 and previsto == 0:
                    falsos_negativos.append(indice)
                elif real == 0 and previsto == 1:
                    falsos_positivos.append(indice)
            erros = []
            if not somente_fp or somente_fn:
                nome = "falso negativo" if len(falsos_negativos) == 1 else "falsos negativos"
                erros.append(f"{len(falsos_negativos)} {nome} ({lista(falsos_negativos)})")
                uniao.update(falsos_negativos)
            if not somente_fn or somente_fp:
                nome = "falso positivo" if len(falsos_positivos) == 1 else "falsos positivos"
                erros.append(f"{len(falsos_positivos)} {nome} ({lista(falsos_positivos)})")
                uniao.update(falsos_positivos)
            conjuntos.append(set(falsos_negativos + falsos_positivos))
            total = len(falsos_positivos) + len(falsos_negativos)
            if somente_fn != somente_fp:
                partes.append(f"{MODELOS[chave]} teve " + " e ".join(erros) + " no teste.")
            else:
                partes.append(f"{MODELOS[chave]} errou {total} das {len(self.teste)} amostras de teste: " + " e ".join(erros) + ".")
        if len(conjuntos) == 2 and not (somente_fn or somente_fp):
            comuns = conjuntos[0] & conjuntos[1]
            partes.append(f"Ambos erraram os índices {lista(comuns)}. Ao todo, {len(uniao)} amostras tiveram pelo menos uma previsão errada.")
        return "\n".join(partes), sorted(uniao)

    def _grupos(self, pergunta):
        estudo = self.metricas["kmeans"]
        composicao = estudo["composicao"]
        citado = re.search(r"\b(?:grupo|cluster)\s*(?:de numero |n[º°]?\s*)?(-?\d+)", pergunta)
        if citado and citado[1] not in composicao:
            return f"Este experimento tem grupos numerados {', '.join(composicao)}."
        escolhidos = [citado[1]] if citado else list(composicao)
        partes = [f"O K-Means selecionou {estudo['k']} grupos pela maior silhueta média na validação do treino."]
        for g in escolhidos:
            benignos, malignos = composicao[g]
            partes.append(f"No teste, o grupo {g} contém {benignos + malignos} amostras: {benignos} benignas e {malignos} malignas.")
        partes.append(f"A silhueta de teste foi {decimal(estudo['silhueta_teste'])} e o ARI, que compara os grupos com os rótulos, foi {decimal(estudo['ari_teste'])}.")
        return " ".join(partes)

    def _desempenho(self, modelos, pergunta):
        partes = []
        for chave in modelos:
            info = self.metricas["supervisionados"][chave]
            m = info["teste"]
            (vn, fp), (fn, vp) = m["matriz"]
            if re.search(r"matriz|confusao", pergunta):
                partes.append(f"{MODELOS[chave]}: {vn} verdadeiros negativos, {fp} falso positivo, {fn} falsos negativos e {vp} verdadeiros positivos.")
            elif re.search(r"sensibilidade|recall", pergunta):
                partes.append(f"{MODELOS[chave]} reconheceu {vp} dos {vp + fn} malignos no teste, com sensibilidade de {percentual(m['recall'])}.")
            elif re.search(r"acert|reconhec", pergunta):
                partes.append(f"{MODELOS[chave]} acertou {vn + vp} das {len(self.teste)} amostras de teste: {vp} dos {vp + fn} malignos e {vn} dos {vn + fp} benignos.")
            else:
                partes.append(
                    f"{MODELOS[chave]} no teste: acurácia {percentual(m['acuracia'])}, "
                    f"precisão {percentual(m['precisao'])}, sensibilidade {percentual(m['recall'])}, "
                    f"F1 {decimal(m['f1'])} e AUC ROC {decimal(m['auc'])}. A classe positiva é maligna."
                )
        if len(modelos) == 2 and re.search(r"melhor|escolh|prefer|compar|recomend", pergunta):
            aucs = {nome: self.metricas["supervisionados"][nome]["teste"]["auc"] for nome in modelos}
            melhor = max(aucs, key=aucs.get)
            partes.append(f"Neste teste houve empate em F1; {MODELOS[melhor]} obteve a maior AUC.")
        return "\n".join(partes)

    def responder(self, pergunta: str, contexto: dict | None = None) -> dict:
        q = normalizar(pergunta)
        anterior = contexto if isinstance(contexto, dict) else {}
        anteriores = anterior.get("indices", [])
        indices = [i for i in anteriores[:12] if type(i) is int and 0 <= i < len(self.base.data)] if isinstance(anteriores, list) else []
        preferencia = anterior.get("classificador")
        if preferencia not in (*MODELOS, "ambos"):
            preferencia = "ambos"
        citados = modelos_citados(q)
        if citados:
            preferencia = citados[0] if len(citados) == 1 else "ambos"
        if re.search(r"\b(ambos|as duas|os dois|ambas|todos os modelos)\b", q):
            preferencia = "ambos"
        elif not citados and re.search(r"\b(os modelos|os classificadores|pelo menos um|ao menos um)\b", q):
            preferencia = "ambos"
        modelos = list(MODELOS) if preferencia == "ambos" else [preferencia]
        memoria = {"indices": indices, "classificador": preferencia}

        def resposta(texto="", fonte="", novos=None):
            if novos is not None:
                memoria["indices"] = novos
            return {"texto": texto, "contexto": memoria, "evidencia": fonte}

        pessoal = re.search(
            r"\b(?:meu|minha|meus|minhas|tenho|sinto|estou com|to com|achei um|encontrei um|"
            r"fui diagnosticad[oa]|me diagnostic\w*|posso ter|eu (?:ter|estar|tiver)|sera que (?:tenho|estou))\b"
            r".{0,85}\b(?:exame|laudo|resultado|dor|nodulo|caroco|mama|seio|biopsia|cancer|tumor|lesao)\w*|"
            r"\b(?:diagnostic\w*|avali\w*|analis\w*) (?:meu|minha)\b", q,
        )
        if pessoal:
            return resposta("Este chat consulta o experimento com amostras públicas. Para interpretar seu exame ou um sintoma, converse com o profissional que acompanha você.")

        if re.fullmatch(r"(?:oi|ola|e ai|bom dia|boa tarde|boa noite)[!?. ]*", q) or re.search(r"como (?:voce )?(?:pode )?(?:me )?ajud|o que (?:voce )?(?:consegue|pode|sabe) (?:fazer|mostrar|responder)", q):
            return resposta("Posso consultar amostras públicas e explicar o desempenho dos modelos. Experimente “Como os modelos classificaram a amostra 73?”, “Quais foram os falsos negativos?” ou “O que o K-Means encontrou?”.")
        definicao = re.search(r"o que (?:e|sao|significa)|quer dizer|definicao|me explic\w*", q)
        tipo_erro = re.search(r"fals[oa]s? (negativ|positiv)", q)
        if definicao and tipo_erro and not indices_citados(q):
            fn = tipo_erro[1] == "negativ"
            chave = modelos[0]
            i = min(i for i, r in self.teste.items() if int(r["real"]) == int(fn) and int(r[f"pred_{chave}"]) != int(fn))
            if fn:
                conceito = "Falso negativo é um caso maligno que o classificador prevê como benigno."
            else:
                conceito = "Falso positivo é um caso benigno que o classificador prevê como maligno."
            return resposta(f"{conceito} Isso ocorreu, por exemplo, na amostra {i} com {MODELOS[chave]}.", FONTE_TESTE, [i])
        if definicao and re.search(r"\bf[ -]?1\b", q):
            valor = self.metricas["supervisionados"]["logistica"]["teste"]["f1"]
            return resposta(
                "F1 é a média harmônica entre precisão e sensibilidade. A precisão mede quantos dos casos previstos como malignos eram de fato malignos; "
                "a sensibilidade mede quantos dos malignos reais foram reconhecidos. O F1 fica próximo de 1 quando ambas são altas. "
                f"No teste, os dois classificadores obtiveram F1 de {decimal(valor)} para malignidade.",
                FONTE_METRICAS, [],
            )
        filtro = filtro_de_classe(q, anterior.get("lista_classes"), citados)
        if filtro is not None:
            if filtro.get("esclarecer"):
                return resposta("Você quer a lista das malignas, das benignas ou comparar o diagnóstico de referência com a previsão de um modelo?")
            texto, fonte = self._listar_classe(filtro, modelos, q)
            memoria["lista_classes"] = filtro
            return resposta(texto, fonte, [])
        ids = indices_citados(q)
        compara = bool(re.search(r"\b(diverg\w*|discord\w*|difer\w*|iguais|mesm[oa]s?)\b", q))
        grupo = bool(re.search(r"\b(grupos?|clusters?|agrupamento|k[ -]?means|silhueta|silhouette|ari)\b", q))
        fala_do_caso = bool(re.search(r"\b(del[ae]s?|ness[ae]|dess[ae]|nel[ae]|esse caso|essa amostra|escores?|chances?|probabilidades?|previsao|predicao)\b|por que.{0,25}(?:err|acert)|\bel[ae]\s+(?:e|era|foi|caiu|recebeu)", q))
        so_modelo = bool(citados and re.fullmatch(r"(?:e |us[ae] |(?:mostr[ae]|escolh[oa]) )?(?:(?:a|o|pela|pelo) )?(?:mlp|rl|rede(?: neural)?|(?:regressao )?logistica)[?!. ]*", q))
        if not ids and indices and (fala_do_caso or so_modelo):
            if not re.search(r"\b(teste|base|sensibilidade|recall|acuracia|precisao|auc|f1|modelos? (?:em geral|como um todo))\b|\b(?:grupo|cluster)\s*\d", q):
                ids = indices
        if ids:
            if len(ids) > 12:
                return resposta("Posso comparar até 12 índices por mensagem. Envie um grupo menor de amostras.", FONTE_CASOS)
            textos = [self._caso(i, modelos, q) for i in ids]
            return resposta("\n".join(textos), FONTE_CASOS, ids)

        if grupo:
            return resposta(self._grupos(q), FONTE_METRICAS, [])
        if re.search(r"\b(err\w*|falh\w*|fals[oa]s?|escap\w*)\b|deix\w* passar", q):
            texto, casos = self._erros(modelos, q)
            return resposta(texto, FONTE_TESTE, casos)
        if compara and re.search(r"previs|predi|classific|modelo|regress|mlp|rede|casos|decis", q):
            diferentes = [i for i, r in self.teste.items() if r["pred_logistica"] != r["pred_mlp"]]
            if re.search(r"previs|predi|decis|discord|diverg|casos", q):
                detalhes = [
                    f"Na amostra {i}, a logística previu {CLASSES[int(self.teste[i]['pred_logistica'])]} "
                    f"e a MLP previu {CLASSES[int(self.teste[i]['pred_mlp'])]}."
                    for i in sorted(diferentes)
                ]
                return resposta(f"As classes previstas divergiram em {len(diferentes)} das {len(self.teste)} amostras de teste. " + " ".join(detalhes), FONTE_TESTE, sorted(diferentes))
            return resposta(
                "A regressão logística combina linearmente os atributos padronizados. A MLP aprende relações não lineares com duas camadas ocultas. "
                + self._desempenho(list(MODELOS), "comparar"), FONTE_METRICAS, [],
            )
        if not re.search(r"quant[oa]s?|tamanho|total", q) and re.search(r"\b(exemplos?|mostr\w* (?:um|uma) (?:caso|amostra)|sugir\w* (?:um|uma))\b", q):
            rotulo = 1 if "malign" in q else 0 if "benign" in q else None
            candidatos = [i for i, r in self.teste.items() if rotulo is None or int(r["real"]) == rotulo]
            i = candidatos[0]
            return resposta(self._caso(i, modelos, q), FONTE_CASOS, [i])
        if re.search(r"acuracia|precisao|recall|sensibilidade|\bf1\b|\bauc\b|\broc\b|metrica|desempenho|performance|acert|reconhec|matriz|melhor modelo|modelo.{0,16}melhor|qual.{0,24}(melhor|escolh)|compara.{0,20}modelo", q):
            return resposta(self._desempenho(modelos, q), FONTE_METRICAS, [])
        dados = self.metricas["dados"]
        busca_base = re.search(r"base(?: de dados)?|banco de dados|conjunto de dados|dataset|dados|wdbc|wisconsin", q)
        pede_origem = re.search(r"\b(qual|quais|que base|us\w*|utiliz\w*|escolh\w*|veio|vieram|origem|fonte|onde|nome|doi|uci|baix\w*)\b", q)
        if busca_base and pede_origem and not re.search(r"quant[oa]s?|tamanho|total", q):
            return resposta(
                "Usei a Breast Cancer Wisconsin (Diagnostic), também chamada de Wisconsin Diagnostic Breast Cancer (WDBC), "
                "do UCI Machine Learning Repository (DOI 10.24432/C5DW2B). O código carrega a cópia distribuída pelo scikit-learn "
                f"com sklearn.datasets.load_breast_cancer. A base reúne {dados['amostras']} amostras, "
                f"{dados['contagem'][0]} benignas e {dados['contagem'][1]} malignas, descritas por {dados['atributos']} medidas "
                "obtidas de imagens de núcleos celulares de punções mamárias.",
                "UCI: https://doi.org/10.24432/C5DW2B. Aquisição em src/treinar.py.", [],
            )
        if re.search(r"\b(quant\w*|tamanho|total|distribuicao|divisao|divid\w*|proporcao|tamanhos)\b", q) and re.search(r"amostr|registro|caso|exemplo|base|dados|trein|teste|benign|malign|atributo|caracteristica|entrada", q):
            dados = self.metricas["dados"]
            treino, teste = self.metricas["treino"], self.metricas["teste"]
            return resposta(
                f"A WDBC reúne {dados['amostras']} amostras e {dados['atributos']} atributos por amostra. "
                f"São {dados['contagem'][0]} benignas e {dados['contagem'][1]} malignas. "
                f"O treino usou {treino['n']} ({treino['classes'][0]} benignas, {treino['classes'][1]} malignas) "
                f"e o teste reservou {teste['n']} ({teste['classes'][0]} benignas, {teste['classes'][1]} malignas).",
                FONTE_METRICAS, [],
            )
        if re.search(r"\b(benign\w*|malign\w*|classe positiva)\b", q) and re.search(r"signific|diferenc|quer dizer|o que|qual (?:e )?a classe positiva", q):
            return resposta("Na base WDBC, benigno e maligno são os diagnósticos de referência das massas mamárias. O experimento codifica benigno como 0 e maligno como 1. Ao avaliar sensibilidade e F1, a classe positiva é maligna.", FONTE_CASOS, [])
        if so_modelo:
            nome = MODELOS[modelos[0]]
            return resposta(f"Vou usar {nome} nas próximas consultas. Você pode indicar um índice de amostra ou pedir as métricas do modelo.")
        if re.search(r"preve|prever|previsao|predi[cç]|escore|probabilidade|classifiqu", q) and (re.search(r"amostra|caso|registro|modelo", q) or fala_do_caso):
            return resposta("Qual índice público você quer consultar? Por exemplo, a amostra 73 pertence ao teste reservado.", FONTE_TESTE)
        return resposta()
