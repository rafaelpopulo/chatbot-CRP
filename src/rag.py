"""
Passos 10 a 13 (e passo 7 da 3.ª fase) — Pipeline RAG: recuperação, prompt, geração e interface de linha de comandos.

Uso (a partir da raiz do projeto):
  python src/rag.py              -> conversa com RAG (pesquisa vetorial, coleção por artigo)
  python src/rag.py --hibrido    -> conversa com RAG (pesquisa híbrida: vetorial + BM25)
  python src/rag.py --fixos      -> usa a coleção de tamanho fixo (combina com --hibrido)
  python src/rag.py --sem-rag    -> baseline: o LLM responde sem contexto
"""
import sys
import time

import chromadb
import ollama

from bm25 import pesquisar_bm25

PASTA_DB = "db"
MODELO_EMB = "bge-m3"
MODELO_LLM = "llama3.1:8b"
K = 5
RRF_K = 60          # constante do Reciprocal Rank Fusion (Cormack et al., 2009)
CANDIDATOS = 20     # quantos resultados cada método entrega à fusão

SISTEMA_RAG = """És um assistente de apoio ao estudo da Constituição da República Portuguesa (CRP).
Regras:
1. Responde APENAS com base nos excertos da CRP que te são fornecidos.
2. Indica sempre os artigos em que te baseias, no formato (art. N.º, n.º X).
3. Se os excertos não tiverem a resposta, diz: "Não encontro resposta a essa pergunta na Constituição." Não inventes.
4. Responde em português de Portugal, de forma clara e concisa.
5. Não dês aconselhamento jurídico sobre casos concretos."""

SISTEMA_BASELINE = """És um assistente de apoio ao estudo da Constituição da República Portuguesa (CRP).
Responde em português de Portugal, de forma clara e concisa, e indica os artigos da CRP em que te baseias."""

_client = chromadb.PersistentClient(path=PASTA_DB)


def embed(texto):
    return ollama.embed(model=MODELO_EMB, input=[texto])["embeddings"]


def recuperar(pergunta, colecao="crp_artigos", k=K):
    """Passo 10: devolve os k chunks mais semelhantes à pergunta (pesquisa vetorial)."""
    r = _client.get_collection(colecao).query(query_embeddings=embed(pergunta), n_results=k)
    resultados = []
    for texto, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0]):
        resultados.append({"texto": texto, "artigos": meta["artigos"], "distancia": dist})
    return resultados


def recuperar_hibrido(pergunta, colecao="crp_artigos", k=K):
    """Passo 7 (3.ª fase): combina a pesquisa vetorial e o BM25 com Reciprocal Rank Fusion."""
    listas = [recuperar(pergunta, colecao, CANDIDATOS),
              pesquisar_bm25(pergunta, colecao, CANDIDATOS)]
    pontos, chunks = {}, {}
    for lista in listas:
        for posicao, c in enumerate(lista, start=1):
            chave = c["texto"]  # o texto identifica o chunk nas duas listas
            pontos[chave] = pontos.get(chave, 0) + 1 / (RRF_K + posicao)
            chunks[chave] = c
    melhores = sorted(pontos, key=pontos.get, reverse=True)[:k]
    return [{"texto": t, "artigos": chunks[t]["artigos"], "pontuacao": pontos[t]} for t in melhores]


def construir_prompt(pergunta, chunks):
    """Passo 11: junta os excertos recuperados e a pergunta numa só mensagem."""
    blocos = [f"--- Excerto {i} (artigos {c['artigos']}) ---\n{c['texto']}"
              for i, c in enumerate(chunks, start=1)]
    contexto = "\n\n".join(blocos)
    return f"Excertos da CRP:\n\n{contexto}\n\nPergunta: {pergunta}"


def gerar(sistema, mensagem, stream=False):
    """Passo 12: envia o prompt ao Llama 3.1 8B via Ollama e devolve a resposta."""
    mensagens = [{"role": "system", "content": sistema},
                 {"role": "user", "content": mensagem}]
    opcoes = {"temperature": 0.1}

    if not stream:
        return ollama.chat(model=MODELO_LLM, messages=mensagens, options=opcoes)["message"]["content"]

    texto = ""
    for parte in ollama.chat(model=MODELO_LLM, messages=mensagens, options=opcoes, stream=True):
        pedaco = parte["message"]["content"]
        print(pedaco, end="", flush=True)
        texto += pedaco
    print()
    return texto


def responder(pergunta, colecao="crp_artigos", k=K, usar_rag=True, stream=False, hibrido=False):
    """Pipeline completo. Devolve (resposta, chunks usados). Na baseline não há chunks."""
    if not usar_rag:
        return gerar(SISTEMA_BASELINE, pergunta, stream), []
    chunks = recuperar_hibrido(pergunta, colecao, k) if hibrido else recuperar(pergunta, colecao, k)
    return gerar(SISTEMA_RAG, construir_prompt(pergunta, chunks), stream), chunks


if __name__ == "__main__":  # Passo 13: interface de linha de comandos
    colecao = "crp_fixos" if "--fixos" in sys.argv else "crp_artigos"
    usar_rag = "--sem-rag" not in sys.argv
    hibrido = "--hibrido" in sys.argv
    if not usar_rag:
        modo = "sem RAG (baseline)"
    else:
        modo = f"RAG {'híbrido' if hibrido else 'vetorial'} ({colecao})"
    print(f"Chatbot da CRP — modo: {modo}. Escreve 'sair' para terminar.\n")

    while True:
        pergunta = input("Pergunta: ").strip()
        if pergunta.lower() in ("sair", "exit", "q"):
            break
        if not pergunta:
            continue
        t0 = time.time()
        print("\nResposta: ", end="")
        _, chunks = responder(pergunta, colecao, usar_rag=usar_rag, stream=True, hibrido=hibrido)
        if chunks:
            # distância (vetorial: menor é melhor) ou pontuação RRF (híbrida: maior é melhor)
            print("Artigos recuperados:",
                  "; ".join(f"{c['artigos']} ({c.get('distancia', c.get('pontuacao')):.3f})" for c in chunks))
        print(f"[{time.time() - t0:.0f} s]\n")