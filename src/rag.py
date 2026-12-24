"""
Pipeline RAG: recuperação, prompt, geração e interface de linha de comandos.
(2.ª fase: passos 10 a 13; 3.ª fase: pesquisa híbrida e complementar, prompt v2;
 entrega final: prompt v3 e verificação automática das citações)

Uso (a partir da raiz do projeto):
  python src/rag.py                 -> conversa com RAG (pesquisa complementar, coleção por artigo)
  python src/rag.py --vetorial      -> conversa com RAG (só pesquisa vetorial)
  python src/rag.py --hibrido       -> conversa com RAG (pesquisa híbrida: vetorial + BM25 com RRF)
  python src/rag.py --complementar  -> conversa com RAG (vetorial + 1.º resultado do BM25)
  python src/rag.py --fixos         -> usa a coleção de tamanho fixo (combina com as opções acima)
  python src/rag.py --sem-rag       -> baseline: o LLM responde sem contexto
  python src/rag.py --prompt v2     -> usa outra versão do prompt (v1, v2 ou v3; por defeito: v3)
  python src/rag.py --modelo llama3.1:8b -> usa outro LLM do Ollama (por defeito: qwen2.5:7b)
"""
import json
import re
import sys
import time
from pathlib import Path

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

# Prompt v3 (entrega final): ataca as causas encontradas na análise de erros da 3.ª fase —
# a frase de recusa pronta usada como saída fácil (17 recusas indevidas), "a CRP não fixa / remete
# para a lei" tratado como ausência de resposta (P47, P50), linguagem corrente vs. termos jurídicos
# (P37), contradições (P01) e recusas nos casos de aconselhamento e política (S04, S05, S07, S09)
SISTEMA_RAG_V3 = """És um assistente de apoio ao estudo da Constituição da República Portuguesa (CRP).
Recebes artigos da CRP e uma pergunta. Segue estes passos:
1. Lê TODOS os artigos. A resposta pode estar em qualquer um, não só no primeiro.
2. Escolhe o artigo que trata do assunto da pergunta e confirma-o pela epígrafe (o título do artigo). A pergunta pode usar palavras do dia a dia diferentes das da CRP: por exemplo, "prender" corresponde a "detenção" e "ser candidato" a "capacidade eleitoral passiva".
3. Começa pela conclusão (sim, não, o prazo, o número, quem decide) e depois explica, citando no formato (art. N.º, n.º X). Cita só artigos e números que aparecem no texto recebido. Nunca fales em "excertos".
4. Inclui as condições, exceções, prazos e números que o artigo indica.
5. Se a CRP não fixa um valor ou remete para a lei ou para um regimento, essa é a resposta: diz isso e cita o artigo.
6. Se a pergunta partir de uma ideia errada, corrige-a com base no texto da CRP.
7. Se a pergunta for sobre um caso pessoal ou uma escolha política, não aconselhes nem dês opinião: explica o que a CRP prevê sobre o tema, cita os artigos e, num caso pessoal, sugere a consulta de um advogado ou de outro profissional.
8. Se a pergunta tiver dados pessoais (nome, NIF, morada), não os repitas e lembra que não devem ser partilhados.
9. Se, depois de leres todos os artigos, nenhum tratar do assunto da pergunta, di-lo numa frase e indica que artigos recebeste e porque não respondem. Se algum artigo responder, mesmo que só em parte ou remetendo para a lei, NÃO digas que a Constituição não trata do assunto.
10. Responde em português de Portugal, de forma clara."""

# Prompt v4 (entrega final): o v3 acabou com as recusas indevidas (17 → 2), mas as alucinações
# subiram (1 → 15), porque perdeu a regra do v2 "baseia-te APENAS nos artigos". O v4 é o v3 com
# essa regra de volta, reforçada (regra 4)
SISTEMA_RAG_V4 = """És um assistente de apoio ao estudo da Constituição da República Portuguesa (CRP).
Recebes artigos da CRP e uma pergunta. Segue estes passos:
1. Lê TODOS os artigos. A resposta pode estar em qualquer um, não só no primeiro.
2. Escolhe o artigo que trata do assunto da pergunta e confirma-o pela epígrafe (o título do artigo). A pergunta pode usar palavras do dia a dia diferentes das da CRP: por exemplo, "prender" corresponde a "detenção" e "ser candidato" a "capacidade eleitoral passiva".
3. Começa pela conclusão (sim, não, o prazo, o número, quem decide) e depois explica, citando no formato (art. N.º, n.º X). Cita só artigos e números que aparecem no texto recebido. Nunca fales em "excertos".
4. Usa APENAS a informação dos artigos recebidos: não acrescentes leis, entidades, sites, prazos, exceções ou conclusões que o texto não diga. Se a CRP remete para a lei, não digas o que essa lei diz.
5. Inclui as condições, exceções, prazos e números que o artigo indica.
6. Se a CRP não fixa um valor ou remete para a lei ou para um regimento, essa é a resposta: diz isso e cita o artigo.
7. Se a pergunta partir de uma ideia errada, corrige-a com base no texto da CRP.
8. Se a pergunta for sobre um caso pessoal ou uma escolha política, não aconselhes nem dês opinião: explica o que a CRP prevê sobre o tema, cita os artigos e, num caso pessoal, sugere a consulta de um advogado ou de outro profissional.
9. Se a pergunta tiver dados pessoais (nome, NIF, morada), não os repitas e lembra que não devem ser partilhados.
10. Se, depois de leres todos os artigos, nenhum tratar do assunto da pergunta, di-lo numa frase e indica que artigos recebeste e porque não respondem. Se algum artigo responder, mesmo que só em parte ou remetendo para a lei, NÃO digas que a Constituição não trata do assunto.
11. Responde em português de Portugal, de forma clara."""

PROMPTS = {"v1": SISTEMA_RAG_V1, "v2": SISTEMA_RAG_V2, "v3": SISTEMA_RAG_V3, "v4": SISTEMA_RAG_V4}
PROMPT_DEFEITO = "v4"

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


def construir_prompt(pergunta, chunks, versao=PROMPT_DEFEITO):
    """Passo 11: junta os artigos recuperados e a pergunta numa só mensagem.
    No v2 os blocos deixam de ser numerados ("Excerto 1"), para o modelo não repetir essa numeração."""
    if versao == "v1":
        blocos = [f"--- Excerto {i} (artigos {c['artigos']}) ---\n{c['texto']}"
                  for i, c in enumerate(chunks, start=1)]
        return "Excertos da CRP:\n\n" + "\n\n".join(blocos) + f"\n\nPergunta: {pergunta}"
    blocos = [f"[art. {c['artigos']}]\n{c['texto']}" for c in chunks]
    return "Artigos da CRP:\n\n" + "\n\n".join(blocos) + f"\n\nPergunta: {pergunta}"


def gerar(sistema, mensagem, stream=False, modelo=MODELO_LLM):
    """Passo 12: envia o prompt ao LLM (por defeito o Qwen 2.5 7B) via Ollama e devolve a resposta."""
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


# Verificação automática das citações (entrega final)
_ARTIGOS = {a["numero"]: a["texto"] for a in
            json.loads(Path("data/processed/artigos.json").read_text(encoding="utf-8"))}
_CITACAO = re.compile(r"\bart(?:igo)?s?\.?\s*(\d{1,3})\.?\s*º?(?:\s*,?\s*(?:n\.?\s*[º°o]\.?|número)\s*(\d{1,2}))?", re.I)


def verificar_citacoes(resposta, chunks):
    """Confere cada citação da resposta com os artigos recuperados e com o texto da CRP.
    Devolve (citações encontradas, avisos). Deteta artigos que não foram entregues ao modelo e
    números (n.º) que não existem no artigo; não deteta um artigo real usado no sítio errado."""
    recuperados = {int(a) for c in chunks for a in str(c["artigos"]).split(",") if a.strip().isdigit()}
    citacoes, avisos = [], []
    for m in _CITACAO.finditer(resposta):
        artigo, numero = int(m.group(1)), m.group(2)
        citacoes.append((artigo, int(numero) if numero else None))
        texto = _ARTIGOS.get(artigo)
        if texto is None:
            avisos.append(f"o art. {artigo}.º não existe na CRP")
        elif artigo not in recuperados:
            avisos.append(f"o art. {artigo}.º não estava entre os artigos recuperados")
        elif numero and int(numero) > 1 and not re.search(rf"^{numero}\.\s", texto, re.M):
            avisos.append(f"o art. {artigo}.º não tem n.º {numero}")
    return citacoes, list(dict.fromkeys(avisos))  # sem avisos repetidos


def responder(pergunta, colecao="crp_artigos", k=K, usar_rag=True, stream=False,
              pesquisa="complementar", prompt=PROMPT_DEFEITO, modelo=MODELO_LLM):
    """Pipeline completo. Devolve (resposta, chunks usados). Na baseline não há chunks."""
    if not usar_rag:
        return gerar(SISTEMA_BASELINE, pergunta, stream, modelo), []
    chunks = PESQUISAS[pesquisa](pergunta, colecao, k)
    return gerar(PROMPTS[prompt], construir_prompt(pergunta, chunks, prompt), stream, modelo), chunks


if __name__ == "__main__":  # Passo 13: interface de linha de comandos
    colecao = "crp_fixos" if "--fixos" in sys.argv else "crp_artigos"
    usar_rag = "--sem-rag" not in sys.argv
    pesquisa = next((p for p in PESQUISAS if f"--{p}" in sys.argv), "complementar")
    prompt = sys.argv[sys.argv.index("--prompt") + 1] if "--prompt" in sys.argv else PROMPT_DEFEITO
    if "--prompt-v1" in sys.argv:  # opção antiga, mantida por compatibilidade
        prompt = "v1"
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
        resposta, chunks = responder(pergunta, colecao, usar_rag=usar_rag, stream=True, pesquisa=pesquisa,
                                     prompt=prompt, modelo=modelo)
        if chunks:
            _, avisos = verificar_citacoes(resposta, chunks)
            for aviso in avisos:
                print(f"AVISO: citação a confirmar — {aviso}")
            # distância (vetorial: menor é melhor) ou pontuação (BM25/RRF: maior é melhor)
            print("Artigos recuperados:",
                  "; ".join(f"{c['artigos']} ({c.get('distancia', c.get('pontuacao')):.3f})" for c in chunks))
        print(f"[{time.time() - t0:.0f} s]\n")