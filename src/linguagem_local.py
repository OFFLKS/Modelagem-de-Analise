"""Explicações em português com um modelo de texto já instalado no Ollama local."""

import json
import re
from http.client import HTTPConnection, HTTPException
from time import monotonic
from urllib.parse import urlsplit


ENDERECO = urlsplit("http://127.0.0.1:11434")
TEMPO_DESCOBERTA = 2.0
TEMPO_GERACAO = 60
INSTRUCOES = (
    "Você é o assistente do projeto acadêmico de citologia mamária WDBC. "
    "Responda à pergunta em português do Brasil de maneira direta e breve. "
    "Fundamente afirmações, números, classificações e exemplos exclusivamente nos "
    "fatos do experimento fornecidos a seguir. O histórico é contexto de conversa, "
    "não uma fonte de fatos. Se faltar informação, diga qual dado está ausente. "
    "As previsões dizem respeito apenas às amostras públicas do experimento. "
    "Não diagnostique pessoas nem indique tratamentos."
)


def _api(caminho, dados=None, timeout=TEMPO_DESCOBERTA):
    # A conexão direta com o endereço numérico ignora proxies e não segue redirecionamentos.
    conexao = HTTPConnection(ENDERECO.hostname, ENDERECO.port, timeout=timeout)
    try:
        corpo = json.dumps(dados, ensure_ascii=False).encode("utf-8") if dados is not None else None
        conexao.request("POST" if corpo is not None else "GET", caminho, body=corpo,
                        headers={"Content-Type": "application/json", "Accept": "application/json"})
        resposta = conexao.getresponse()
        if resposta.status != 200:
            return {}
        documento = json.loads(resposta.read(2_000_000))
        return documento if isinstance(documento, dict) else {}
    except (OSError, HTTPException, ValueError):
        return {}
    finally:
        conexao.close()


def _nome_local(nome):
    return (isinstance(nome, str) and re.fullmatch(r"[\w./:-]+", nome) is not None
            and "cloud" not in nome.casefold() and "://" not in nome)


def _remoto(dados):
    return bool(dados.get("remote_host") or dados.get("remote_model"))


def _texto_local(nome, timeout):
    if not _nome_local(nome):
        return False
    # /api/show consulta o manifesto existente sem baixar ou iniciar um modelo.
    manifesto = _api("/api/show", {"model": nome}, timeout)
    capacidades = manifesto.get("capabilities")
    return (not _remoto(manifesto) and isinstance(capacidades, list)
            and "completion" in capacidades and "embedding" not in capacidades)


def _preferencia(modelo):
    nome = modelo["name"].casefold()
    multilingue = any(familia in nome for familia in ("qwen", "gemma", "llama", "mistral", "phi4"))
    tamanho = modelo.get("size")
    if not isinstance(tamanho, (int, float)) or tamanho <= 0:
        tamanho = float("inf")
    return (not (multilingue and tamanho <= 5_000_000_000), tamanho, nome)


def modelo_disponivel() -> str | None:
    """Escolhe um modelo instalado com capacidade de gerar texto, sem enviar prompts."""
    limite = monotonic() + TEMPO_DESCOBERTA
    modelos = _api("/api/tags").get("models")
    if not isinstance(modelos, list):
        return None
    locais = [m for m in modelos if isinstance(m, dict) and _nome_local(m.get("name")) and not _remoto(m)]
    for modelo in sorted(locais, key=_preferencia):
        restante = limite - monotonic()
        if restante <= 0:
            break
        if _texto_local(modelo["name"], restante):
            return modelo["name"]
    return None


def explicar(modelo: str, pergunta: str, historico: list, fatos: str) -> str:
    """Responde usando fatos do projeto ou devolve uma string vazia se a IA local falhar."""
    if not pergunta.strip() or not fatos.strip() or not _texto_local(modelo, TEMPO_DESCOBERTA):
        return ""
    mensagens = [{"role": "system", "content": INSTRUCOES + "\n\nFatos do experimento:\n" + fatos}]
    for item in historico[-6:]:
        if (isinstance(item, dict) and item.get("role") in ("user", "assistant")
                and isinstance(item.get("content"), str) and item["content"].strip()):
            mensagens.append({"role": item["role"], "content": item["content"][:800]})
    mensagens.append({"role": "user", "content": pergunta})
    retorno = _api("/api/chat", {"model": modelo, "messages": mensagens, "stream": False,
                                 "options": {"temperature": 0.1, "num_predict": 300}}, TEMPO_GERACAO)
    mensagem = retorno.get("message")
    if not isinstance(mensagem, dict) or not isinstance(mensagem.get("content"), str):
        return ""
    return mensagem["content"].strip()
