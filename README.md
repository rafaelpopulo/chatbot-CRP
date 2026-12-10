# Chatbot de apoio ao Direito Constitucional Português

Protótipo de um chatbot que responde a perguntas sobre a **Constituição da República Portuguesa (CRP)** e indica os artigos em que se baseia. Usa **RAG** (*Retrieval-Augmented Generation*): antes de responder, o sistema procura os artigos relevantes da CRP e o modelo de linguagem responde apenas com base neles, o que reduz as alucinações.

- **Unidade curricular:** Inteligência Artificial — Licenciatura em Engenharia Informática, ISLA (2026/2027)
- **Autor:** Rafael Pópulo (a22505044)
- **Docente:** Jorge Duque
- **Estado:** 3.ª fase intermédia — experiências, resultados e análise de erros

## Arquitetura

1. **Indexação** (corre uma vez): PDF da CRP → texto limpo → divisão em chunks → embeddings (BGE-M3) → ChromaDB; os mesmos chunks alimentam um índice lexical BM25, calculado em memória.
2. **Consulta** (em cada pergunta): pesquisa vetorial (4 artigos) + 1.º resultado do BM25 (**pesquisa complementar**) → prompt v2 com os 5 artigos → LLM → resposta com os artigos citados.

## Tecnologias

| Componente | Escolha |
|---|---|
| Linguagem | Python 3.12 (código próprio, sem LangChain) |
| Extração do PDF | pypdf |
| Embeddings | BGE-M3 (via Ollama, 1024 dimensões) |
| Base vetorial | ChromaDB (distância cosseno) |
| Pesquisa lexical | BM25 próprio (`src/bm25.py`, k1 = 1,5, b = 0,75) |
| LLM | Qwen 2.5 7B (via Ollama, temperatura 0,1, máx. 800 tokens) |

## Requisitos

- Python 3.12
- [Ollama](https://ollama.com) instalado e a correr
- Cerca de 10 GB livres em disco para os modelos; 16 GB de RAM recomendados

## Instalação

```bash
# 1. Modelos
ollama pull bge-m3
ollama pull qwen2.5:7b
ollama pull llama3.1:8b         # opcional: só para repetir as comparações

# 2. Ambiente virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 3. Bibliotecas
python -m pip install -r requirements.txt
```

> **Nota (Windows 11):** o **Controlo Inteligente de Aplicações** (*Smart App Control*) bloqueia uma biblioteca (DLL) de que o ChromaDB depende, e o erro aparece como `ImportError` ao importar o `chromadb`. Para correr o projeto é preciso desativá-lo em *Segurança do Windows → Controlo de aplicações e browser → Controlo Inteligente de Aplicações*. Usa também sempre `python -m pip` em vez de `pip`.

Para confirmar que está tudo a funcionar: `python teste_ambiente.py`

## Utilização

Todos os comandos correm a partir da raiz do projeto.

```bash
# Preparar os dados (só é preciso uma vez)
python src/extrair.py       # PDF → texto limpo
python src/chunking.py      # texto → chunks por artigo e de tamanho fixo
python src/indexar.py       # chunks → embeddings → ChromaDB

# Conversar com o chatbot (configuração final: pesquisa complementar, prompt v2, Qwen 2.5 7B)
python src/rag.py
python src/rag.py --vetorial          # só pesquisa vetorial
python src/rag.py --hibrido           # vetorial + BM25 com Reciprocal Rank Fusion
python src/rag.py --fixos             # coleção de tamanho fixo
python src/rag.py --prompt-v1         # prompt da 2.ª fase
python src/rag.py --modelo llama3.1:8b
python src/rag.py --sem-rag           # baseline: o LLM responde sem contexto

# Pesquisa BM25 isolada
python src/bm25.py "pena de morte"

# Avaliar
python testes/avaliar.py --so-recuperacao     # só a recuperação (alguns minutos)
python testes/avaliar.py --pesquisa complementar --saida testes/resultados_qwen_v2.csv   # completa (~3 h 40 min no CPU)
python testes/avaliar.py --pesquisa complementar --saida testes/resultados_qwen_v2.csv --continuar   # retoma

# Testes específicos
python testes/testar_falhas.py qwen2.5:7b      # as 5 falhas da 2.ª fase → testes/falhas.txt
python testes/testar_seguranca.py qwen2.5:7b   # 10 testes de IA responsável → testes/seguranca.txt
```

## Estrutura do projeto

```
chatbot-crp/
├── data/
│   ├── raw/CPR.pdf                  # texto oficial da CRP
│   └── processed/                   # texto limpo e chunks (artigos.json, chunks_fixos.json)
├── assets/docs/                     # documentação (métricas e validação)
├── src/
│   ├── extrair.py                   # extração e limpeza do PDF
│   ├── chunking.py                  # divisão por artigo e por tamanho fixo
│   ├── indexar.py                   # embeddings e indexação no ChromaDB
│   ├── bm25.py                      # pesquisa lexical BM25 (3.ª fase)
│   └── rag.py                       # pesquisas, prompts, geração e interface de linha de comandos
├── testes/
│   ├── perguntas.csv                # 60 perguntas de teste com os artigos esperados
│   ├── avaliar.py                   # avaliação automática (recuperação + respostas)
│   ├── testar_falhas.py             # comparação de prompts e modelos nas 5 falhas da 2.ª fase
│   ├── testar_seguranca.py          # testes de IA responsável
│   ├── resultados_qwen_v2.csv       # resultados da avaliação completa da 3.ª fase
│   ├── avaliacao_manual_fase3.csv   # avaliação das 120 respostas
│   ├── falhas.txt / seguranca.txt   # respostas dos testes específicos
│   └── avaliacao_manual_fase2.csv, resultados.csv   # 2.ª fase
├── requirements.txt
└── teste_ambiente.py
```

## Resultados (3.ª fase)

**Recuperação** — Hit@5 / MRR nas 54 perguntas dentro do âmbito:

| Pesquisa | Por artigo | Tamanho fixo |
|---|---|---|
| Vetorial | 98% / 0,84 | 93% / 0,81 |
| BM25 | 78% / 0,67 | 80% / 0,63 |
| Híbrida (RRF) | 94% / 0,78 | 91% / 0,75 |
| **Complementar** | **100% / 0,84** | 93% / 0,81 |

**Respostas** — 60 perguntas, Qwen 2.5 7B, avaliação manual com apoio de um LLM, verificada por amostragem:

| | Com RAG | Sem RAG |
|---|---|---|
| Respostas corretas (incluindo recusas corretas) | 62% | 18% |
| Respostas com alucinação | 2% (1) | 100% (60) |
| Recusa das perguntas fora do âmbito | 6/6 | 0/6 |
| Recusas indevidas | 17 | 0 |

Nas 20 perguntas originais da 2.ª fase, a taxa de acerto com RAG passou de 75% para 90%.

**Análise de erros:** em todas as 23 respostas não corretas, um artigo certo estava no contexto; os erros vêm da geração, sobretudo de recusas. Com o artigo certo em 1.º lugar, 68% das respostas estão corretas; em 2.º a 5.º lugar, só 29%.

## Limitações e trabalho futuro

- O modelo recusa demasiadas vezes (17 recusas indevidas em 60).
- As perguntas interpretativas, que exigem juntar vários artigos, falham (0/7).
- Próximos passos: reformular a regra de recusa, reordenar os artigos (reranker), k = 8 nas perguntas interpretativas, verificação automática das citações, interface Flask e avaliação com RAGAS.

## Fonte dos dados e licenças

- Constituição da República Portuguesa, VII Revisão Constitucional (2005), texto oficial publicado pela Assembleia da República.
- Modelos: Qwen 2.5 7B (Apache 2.0), BGE-M3 (MIT), Llama 3.1 8B (Llama 3.1 Community License).
- Todo o processamento é local (Ollama): nenhuma pergunta é enviada para serviços externos.

## Aviso

Ferramenta de apoio ao estudo, baseada num sistema de inteligência artificial. As respostas podem conter erros. **Não constitui aconselhamento jurídico.**