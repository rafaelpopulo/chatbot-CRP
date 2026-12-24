"""
Interface web do chatbot da CRP (entrega final), em Flask.

Mostra a resposta e, ao lado, o texto dos artigos que o modelo recebeu, para que o utilizador
possa confirmar a fonte. Os artigos citados na resposta ficam assinalados e as citações que a
verificação automática não confirma aparecem como aviso.

Uso (a partir da raiz do projeto, com o Ollama a correr):
  python src/app.py
e abrir http://127.0.0.1:5000 no browser.
"""
import re
import time

from flask import Flask, render_template, request
from markupsafe import Markup, escape

from rag import MODELO_LLM, responder, verificar_citacoes

app = Flask(__name__)

# Modos disponíveis na interface: (rótulo, usar_rag, prompt)
MODOS = {
    "completo": ("RAG — resposta completa (prompt v4)", True, "v4"),
    "prudente": ("RAG — modo prudente (prompt v2: recusa mais, inventa menos)", True, "v2"),
    "sem_rag": ("Sem RAG — só o modelo (para comparação)", False, "v4"),
}


def formatar(texto):
    """Converte o texto do modelo em HTML seguro: escapa tudo, depois aplica **negrito** e quebras de linha."""
    html = str(escape(texto))
    html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)
    return Markup(html.replace("\n", "<br>"))


@app.get("/")
def inicio():
    return render_template("index.html", modos=MODOS, modo="completo", modelo=MODELO_LLM)


@app.post("/perguntar")
def perguntar():
    pergunta = request.form.get("pergunta", "").strip()
    modo = request.form.get("modo", "completo")
    if modo not in MODOS:
        modo = "completo"
    if not pergunta:
        return render_template("index.html", modos=MODOS, modo=modo, modelo=MODELO_LLM,
                               erro="Escreve uma pergunta.")

    _, usar_rag, prompt = MODOS[modo]
    t0 = time.time()
    resposta, chunks = responder(pergunta, usar_rag=usar_rag, prompt=prompt)
    segundos = time.time() - t0

    citados, avisos = verificar_citacoes(resposta, chunks) if chunks else ([], [])
    numeros_citados = {artigo for artigo, _ in citados}
    artigos = []
    for c in chunks:
        nums = {int(a) for a in str(c["artigos"]).split(",") if a.strip().isdigit()}
        titulo, _, corpo = c["texto"].partition("\n")
        artigos.append({"titulo": titulo, "corpo": corpo, "citado": bool(nums & numeros_citados)})

    return render_template("index.html", modos=MODOS, modo=modo, modelo=MODELO_LLM,
                           pergunta=pergunta, resposta=formatar(resposta), artigos=artigos,
                           avisos=avisos, segundos=segundos, usar_rag=usar_rag)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)