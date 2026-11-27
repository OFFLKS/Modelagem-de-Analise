"""Abre uma conversa local sobre os resultados do experimento de citologia."""

import argparse
import csv
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from consulta_citologia import Consulta
from linguagem_local import explicar, modelo_disponivel


PROJETO = Path(__file__).resolve().parents[1]
TAMANHO_MAXIMO = 48_000
ARQUIVOS = {
    "/": ("conversa.html", "text/html"),
    "/explorador": ("index.html", "text/html"),
    "/casos.js": ("casos.js", "text/javascript"),
}


def dados_para_explicar():
    """Dá ao modelo de linguagem números de referência e o significado das colunas."""
    pasta = PROJETO / "resultados"
    resumo = json.loads((pasta / "metricas.json").read_text(encoding="utf-8"))
    with (pasta / "predicoes_teste.csv").open(encoding="utf-8-sig", newline="") as arquivo:
        erros = [
            linha for linha in csv.DictReader(arquivo)
            if linha["real"] != linha["pred_logistica"] or linha["real"] != linha["pred_mlp"]
        ]
    return (
        "Projeto acadêmico WDBC. Cada linha representa uma massa mamária, com 30 medidas "
        "extraídas dos núcleos celulares. 0=benigno e 1=maligno no projeto. A ordem das classes "
        "nas matrizes é [benigno, maligno]; linhas são referências, colunas são previsões. "
        "Os índices são posições na base pública. Os grupos do K-Means são arbitrários. "
        "As probabilidades são estimativas dos classificadores e não foram calibradas para uso clínico. "
        "Regressão logística e rede MLP foram selecionadas pelo F1 de malignidade em cinco "
        "partições do treino com padronização. O K-Means foi selecionado pela silhueta. "
        "PCA e LDA foram ajustadas no treino e usadas para visualizar o teste. "
        "O conjunto é de origem institucional específica e não houve validação externa.\n"
        f"Métricas: {json.dumps(resumo, ensure_ascii=False)}\n"
        f"Amostras com ao menos um erro: {json.dumps(erros, ensure_ascii=False)}"
    )


def ler_pergunta(pedido):
    if not isinstance(pedido, dict):
        raise ValueError("Envie uma pergunta em texto.")
    pergunta = pedido.get("pergunta")
    if not isinstance(pergunta, str) or not pergunta.strip():
        raise ValueError("Escreva uma pergunta antes de enviar.")
    if len(pergunta) > 2000:
        raise ValueError("A pergunta pode ter até 2.000 caracteres.")
    contexto = pedido.get("contexto", {})
    historico = pedido.get("historico", [])
    if not isinstance(contexto, dict) or not isinstance(historico, list):
        raise ValueError("Reinicie a conversa para recuperar o contexto.")
    mensagens = []
    for item in historico[-8:]:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            raise ValueError("O histórico contém uma mensagem inválida.")
        conteudo = item.get("content")
        if not isinstance(conteudo, str):
            raise ValueError("O histórico deve conter mensagens de texto.")
        mensagens.append({"role": item["role"], "content": conteudo[:1500]})
    return pergunta.strip(), contexto, mensagens


class Conversa:
    def __init__(self):
        self.consulta = Consulta()
        self.fatos = dados_para_explicar()

    def responder(self, pedido):
        pergunta, contexto, historico = ler_pergunta(pedido)
        resultado = self.consulta.responder(pergunta, contexto)
        texto = resultado["texto"]
        origem = resultado.get("evidencia") or "Consulta local do projeto"
        if not texto:
            modelo = modelo_disponivel()
            if modelo:
                fatos = self.fatos + "\n" + resultado.get("evidencia", "")
                texto = explicar(modelo, pergunta, historico, fatos)
                if texto:
                    origem = f"Explicação em linguagem livre · {modelo} local"
        if not texto:
            texto = (
                "Pode reformular a pergunta sobre o experimento? Posso consultar uma amostra "
                "pelo índice, comparar as previsões ou explicar os erros. Por exemplo: "
                "“Em quais casos os modelos discordaram?”"
            )
            origem = "Ajuda da conversa"
        return {"texto": texto, "contexto": resultado["contexto"], "origem": origem}


class ServidorLocal(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, porta, conversa):
        super().__init__(("127.0.0.1", porta), Requisicao)
        self.conversa = conversa


class Requisicao(BaseHTTPRequestHandler):
    def enviar(self, codigo, tipo, conteudo):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo + "; charset=utf-8")
        self.send_header("Content-Length", str(len(conteudo)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(conteudo)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # A aba pode ser fechada antes da conclusão de uma resposta.

    def json(self, codigo, dados):
        self.enviar(codigo, "application/json", json.dumps(dados, ensure_ascii=False).encode("utf-8"))

    def origem_local(self):
        porta = self.server.server_port
        hosts = {f"127.0.0.1:{porta}", f"localhost:{porta}"}
        origem = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origem is None or origem in {f"http://{host}" for host in hosts}
        )

    def do_GET(self):
        if not self.origem_local():
            return self.json(403, {"erro": "Abra a conversa pelo endereço local do programa."})
        caminho = urlsplit(self.path).path
        if caminho == "/api/estado":
            modelo = modelo_disponivel()
            return self.json(200, {"modo": "ollama" if modelo else "dados", "modelo": modelo})
        if caminho == "/favicon.ico":
            return self.enviar(204, "image/x-icon", b"")
        arquivo = ARQUIVOS.get(caminho)
        if arquivo is None:
            return self.json(404, {"erro": "Página não encontrada."})
        nome, tipo = arquivo
        self.enviar(200, tipo, (PROJETO / "demo" / nome).read_bytes())

    def do_POST(self):
        if not self.origem_local():
            return self.json(403, {"erro": "Use a janela de conversa local."})
        if urlsplit(self.path).path != "/api/conversa":
            return self.json(404, {"erro": "Página não encontrada."})
        if self.headers.get_content_type() != "application/json":
            return self.json(415, {"erro": "A conversa recebe mensagens em JSON."})
        try:
            tamanho = int(self.headers.get("Content-Length", 0))
            if not 0 < tamanho <= TAMANHO_MAXIMO:
                return self.json(413, {"erro": "A mensagem está vazia ou excede o limite de tamanho."})
            pedido = json.loads(self.rfile.read(tamanho))
            resposta = self.server.conversa.responder(pedido)
        except (ValueError, UnicodeError):
            return self.json(400, {"erro": "Confira a pergunta ou inicie uma nova conversa."})
        self.json(200, resposta)

    def log_message(self, formato, *args):
        # Evita registrar as conversas no terminal.
        pass


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--porta", type=int, default=8765, help="Porta local; 0 escolhe uma porta livre.")
    cli.add_argument("--sem-navegador", action="store_true", help="Mostra o endereço sem abrir uma aba.")
    args = cli.parse_args()
    if not 0 <= args.porta <= 65535:
        cli.error("a porta deve estar entre 0 e 65535.")
    conversa = Conversa()
    try:
        servidor = ServidorLocal(args.porta, conversa)
    except OSError as erro:
        if args.porta == 0 or erro.errno not in (48, 98, 10048):
            raise
        servidor = ServidorLocal(0, conversa)
    with servidor:
        url = f"http://127.0.0.1:{servidor.server_port}/"
        print(f"Conversa sobre citologia: {url}\nPara encerrar, pressione Ctrl+C.", flush=True)
        if not args.sem_navegador:
            webbrowser.open(url)
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
