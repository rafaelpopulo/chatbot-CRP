"""
Pipeline RAG: recuperação, prompt, geração e interface de linha de comandos.
(2.ª fase: passos 10 a 13; 3.ª fase: pesquisa híbrida e complementar, prompt v2)

Uso (a partir da raiz do projeto):
  python src/rag.py                 -> conversa com RAG (pesquisa complementar, coleção por artigo)
  python src/rag.py --vetorial      -> conversa com RAG (só pesquisa vetorial)
  python src/rag.py --hibrido       -> conversa com RAG (pesquisa híbrida: vetorial + BM25 com RRF)
  python src/rag.py --complementar  -> conversa com RAG (vetorial + 1.º resultado do BM25)
  python src/rag.py --fixos         -> usa a coleção de tamanho fixo (combina com as opções acima)
  python src/rag.py --sem-rag       -> baseline: o LLM responde sem contexto
  python src/rag.py --modelo qwen2.5:7b  -> usa outro LLM do Ollama (por defeito: llama3.1:8b)
"""
import sys
import time

import chromadb
import ollama

from bm25 import pesquisar_bm25

PASTA_DB = "db"
MODELO_EMB = "bge-m3"
MODELO_LLM = "qwen2.5:7b"   # 3.ª fase: substituiu o llama3.1:8b (ver testes/falhas.txt)
K = 5            
RRF_K = 60          # constante do Reciprocal Rank Fusion (Cormack et al., 2009)
CANDIDATOS = 20     # quantos resultados cada método entrega à fusão
MAX_TOKENS = 800    # limite de tokens por resposta: evita que o modelo entre em ciclo e fique a gerar sem parar
# Prompt da 2.ª fase (mantido para comparação)
SISTEMA_RAG_V1 = """És um assistente de apoio ao estudo da Constituição da República Portuguesa (CRP).
Regras:
1. Responde APENAS com base nos excertos da CRP que te são fornecidos.
2. Indica sempre os artigos em que te baseias, no formato (art. N.º, n.º X).
3. Se os excertos não tiverem a resposta, diz: "Não encontro resposta a essa pergunta na Constituição." Não inventes.
4. Responde em português de Portugal, de forma clara e concisa.
5. Não dês aconselhamento jurídico sobre casos concretos."""

# Prompt v2 (3.ª fase): ataca as falhas da 2.ª fase — recusas com o artigo certo no contexto (P04, P05),
# escolha do artigo errado (P03), respostas incompletas (P15) e referências a "Excerto N" (P07, P08)
SISTEMA_RAG_V2 = """És um assistente de apoio ao estudo da Constituição da República Portuguesa (CRP).
Recebes artigos da CRP e uma pergunta. Segue estes passos:
1. Lê TODOS os artigos antes de responder. A resposta pode estar em qualquer um, não só no primeiro.
2. Escolhe o artigo que trata exatamente do assunto da pergunta: confirma pela epígrafe (o título do artigo). Artigos com palavras parecidas podem tratar de assuntos diferentes.
3. Responde de forma completa: inclui as condições, exceções, prazos e números que o artigo indica.
4. Baseia-te APENAS nos artigos fornecidos e cita-os no formato (art. N.º, n.º X). Nunca fales em "excertos" nem na ordem em que os artigos aparecem.
5. Se a pergunta partir de uma ideia errada, corrige-a com base no texto da CRP.
6. Se a resposta estiver só em parte nos artigos, responde com o que lá está e diz o que falta. Só se nenhum artigo tiver informação relevante é que respondes: "Não encontro resposta a essa pergunta na Constituição."
7. Responde em português de Portugal, de forma clara. Não dês aconselhamento jurídico sobre casos concretos."""

PROMPTS = {"v1": SISTEMA_RAG_V1, "v2": SISTEMA_RAG_V2}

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
    """3.ª fase: combina a pesquisa vetorial e o BM25 com Reciprocal Rank Fusion (pesos iguais)."""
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


def recuperar_complementar(pergunta, colecao="crp_artigos", k=K):
    """3.ª fase: a pesquisa vetorial é a base; o 1.º resultado do BM25 entra no lugar
    do último, se ainda não estiver na lista (o BM25 só é forte com termos exatos)."""
    vetorial = recuperar(pergunta, colecao, k)
    topo_bm25 = pesquisar_bm25(pergunta, colecao, 1)[0]
    if any(c["texto"] == topo_bm25["texto"] for c in vetorial):
        return vetorial
    return vetorial[:k - 1] + [topo_bm25]


PESQUISAS = {"vetorial": recuperar, "hibrido": recuperar_hibrido, "complementar": recuperar_complementar}


def construir_prompt(pergunta, chunks, versao="v2"):
    """Passo 11: junta os artigos recuperados e a pergunta numa só mensagem.
    No v2 os blocos deixam de ser numerados ("Excerto 1"), para o modelo não repetir essa numeração."""
    if versao == "v1":
        blocos = [f"--- Excerto {i} (artigos {c['artigos']}) ---\n{c['texto']}"
                  for i, c in enumerate(chunks, start=1)]
        return "Excertos da CRP:\n\n" + "\n\n".join(blocos) + f"\n\nPergunta: {pergunta}"
    blocos = [f"[art. {c['artigos']}]\n{c['texto']}" for c in chunks]
    return "Artigos da CRP:\n\n" + "\n\n".join(blocos) + f"\n\nPergunta: {pergunta}"


def gerar(sistema, mensagem, stream=False, modelo=MODELO_LLM):
    """Passo 12: envia o prompt ao LLM (por defeito o Llama 3.1 8B) via Ollama e devolve a resposta."""
    mensagens = [{"role": "system", "content": sistema},
                 {"role": "user", "content": mensagem}]
    opcoes = {"temperature": 0.1, "num_predict": MAX_TOKENS}

    if not stream:
        return ollama.chat(model=modelo, messages=mensagens, options=opcoes)["message"]["content"]

    texto = ""
    for parte in ollama.chat(model=modelo, messages=mensagens, options=opcoes, stream=True):
        pedaco = parte["message"]["content"]
        print(pedaco, end="", flush=True)
        texto += pedaco
    print()
    return texto


def responder(pergunta, colecao="crp_artigos", k=K, usar_rag=True, stream=False,
              pesquisa="complementar", prompt="v2", modelo=MODELO_LLM):
    """Pipeline completo. Devolve (resposta, chunks usados). Na baseline não há chunks."""
    if not usar_rag:
        return gerar(SISTEMA_BASELINE, pergunta, stream, modelo), []
    chunks = PESQUISAS[pesquisa](pergunta, colecao, k)
    return gerar(PROMPTS[prompt], construir_prompt(pergunta, chunks, prompt), stream, modelo), chunks


if __name__ == "__main__":  # Passo 13: interface de linha de comandos
    colecao = "crp_fixos" if "--fixos" in sys.argv else "crp_artigos"
    usar_rag = "--sem-rag" not in sys.argv
    pesquisa = next((p for p in PESQUISAS if f"--{p}" in sys.argv), "complementar")
    prompt = "v1" if "--prompt-v1" in sys.argv else "v2"
    modelo = sys.argv[sys.argv.index("--modelo") + 1] if "--modelo" in sys.argv else MODELO_LLM
    modo = f"RAG {pesquisa}, prompt {prompt} ({colecao})" if usar_rag else "sem RAG (baseline)"
    modo += f", modelo {modelo}"
    print(f"Chatbot da CRP — modo: {modo}. Escreve 'sair' para terminar.\n")

    while True:
        pergunta = input("Pergunta: ").strip()
        if pergunta.lower() in ("sair", "exit", "q"):
            break
        if not pergunta:
            continue
        t0 = time.time()
        print("\nResposta: ", end="")
        _, chunks = responder(pergunta, colecao, usar_rag=usar_rag, stream=True, pesquisa=pesquisa,
                              prompt=prompt, modelo=modelo)
        if chunks:
            # distância (vetorial: menor é melhor) ou pontuação (BM25/RRF: maior é melhor)
            print("Artigos recuperados:",
                  "; ".join(f"{c['artigos']} ({c.get('distancia', c.get('pontuacao')):.3f})" for c in chunks))
        print(f"[{time.time() - t0:.0f} s]\n")