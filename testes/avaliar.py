"""
Avaliação automática do protótipo (3.ª fase).

Lê as perguntas de testes/perguntas.csv (id;tipo;pergunta;esperados), compara 4 métodos de
pesquisa (vetorial, BM25, híbrida, complementar) nas 2 coleções (por artigo, tamanho fixo) e
grava os resultados num CSV à parte, para não apagar os da 2.ª fase.

Uso (a partir da raiz do projeto):
  python testes/avaliar.py --so-recuperacao          -> só a recuperação (alguns minutos)
  python testes/avaliar.py                           -> + respostas RAG (vetorial) e baseline
  python testes/avaliar.py --pesquisa complementar   -> + respostas RAG com esse método e baseline
  python testes/avaliar.py --modelo llama3.1:8b      -> LLM das respostas (RAG e baseline); defeito: qwen2.5:7b
  python testes/avaliar.py --prompt v2               -> prompt das respostas RAG; defeito: v3
  python testes/avaliar.py --sem-baseline            -> não gera as respostas sem RAG (metade do tempo)
  python testes/avaliar.py --saida testes/x.csv      -> escolher o ficheiro de saída
  python testes/avaliar.py ... --continuar           -> retoma uma avaliação interrompida: salta as
                                                        perguntas que já estão no ficheiro de saída

Exemplo da avaliação completa da 3.ª fase:
  python testes/avaliar.py --pesquisa complementar --modelo qwen2.5:7b --prompt v2 --saida testes/resultados_qwen_v2.csv
Exemplo da avaliação do prompt v3 (entrega final):
  python testes/avaliar.py --pesquisa complementar --prompt v3 --sem-baseline --saida testes/resultados_qwen_v3.csv
"""
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bm25 import pesquisar_bm25  # noqa: E402
from rag import MODELO_LLM, PROMPT_DEFEITO, verificar_citacoes, recuperar, recuperar_complementar, recuperar_hibrido, responder  # noqa: E402

K = 5
PERGUNTAS = Path("testes/perguntas.csv")
SAIDA = Path("testes/resultados_fase3.csv")
COLECOES = {"artigo": "crp_artigos", "fixo": "crp_fixos"}
METODOS = {"vetorial": recuperar, "bm25": pesquisar_bm25, "hibrido": recuperar_hibrido,
           "complementar": recuperar_complementar}


def carregar_perguntas(caminho):
    """Devolve uma lista de dicionários: id, tipo, pergunta e esperados (lista de inteiros)."""
    with caminho.open(encoding="utf-8-sig") as f:
        perguntas = []
        for linha in csv.DictReader(f, delimiter=";"):
            linha["esperados"] = [int(a) for a in linha["esperados"].split(",") if a.strip()]
            perguntas.append(linha)
    return perguntas


def posicao(chunks, esperados):
    """Posição (1 a K) do primeiro chunk que contém um artigo esperado; 0 se nenhum contiver."""
    for i, c in enumerate(chunks, start=1):
        artigos = {int(a) for a in c["artigos"].split(",") if a}
        if artigos & set(esperados):
            return i
    return 0


def resumo(posicoes):
    """Hit@K e MRR de uma lista de posições (0 = falhou)."""
    n = len(posicoes)
    hit = sum(1 for p in posicoes if p) / n
    mrr = sum(1 / p for p in posicoes if p) / n
    return hit, mrr, n


if __name__ == "__main__":
    so_recuperacao = "--so-recuperacao" in sys.argv
    pesquisa = sys.argv[sys.argv.index("--pesquisa") + 1] if "--pesquisa" in sys.argv else "vetorial"
    modelo = sys.argv[sys.argv.index("--modelo") + 1] if "--modelo" in sys.argv else MODELO_LLM
    prompt = sys.argv[sys.argv.index("--prompt") + 1] if "--prompt" in sys.argv else PROMPT_DEFEITO
    sem_baseline = "--sem-baseline" in sys.argv
    saida = Path(sys.argv[sys.argv.index("--saida") + 1]) if "--saida" in sys.argv else SAIDA
    continuar = "--continuar" in sys.argv and saida.exists()

    perguntas = carregar_perguntas(PERGUNTAS)
    print(f"{len(perguntas)} perguntas carregadas de {PERGUNTAS}")
    if not so_recuperacao:
        print(f"Respostas: pesquisa {pesquisa}, prompt {prompt}, modelo {modelo} (baseline com o mesmo modelo)")
    print()

    # Uma configuração = método + coleção, por exemplo "hibrido_artigo"
    configs = [(m, c) for m in METODOS for c in COLECOES]
    nomes = [f"{m}_{c}" for m, c in configs]

    campos = ["id", "tipo", "pergunta", "esperado"]
    for n in nomes:
        campos += [f"pos_{n}", f"artigos_{n}"]
    campos += ["todos_no_contexto", "resposta_rag", "avisos_citacoes", "resposta_baseline", "tempo_s"]

    # posicoes[config][tipo] = lista de posições; o tipo "Total" junta todas
    posicoes = {n: defaultdict(list) for n in nomes}
    # cobertura total: estão no contexto da resposta TODOS os artigos esperados? (só a pesquisa das respostas)
    cobertura = defaultdict(list)

    # --continuar: lê o que já foi gravado, conta essas posições e salta essas perguntas
    feitas = set()
    if continuar:
        with saida.open(encoding="utf-8-sig") as f:
            for linha in csv.DictReader(f, delimiter=";"):
                feitas.add(linha["id"])
                if linha.get("todos_no_contexto") in ("Sim", "Não"):
                    cobertura[linha["tipo"]].append(linha["todos_no_contexto"] == "Sim")
                    cobertura["Total"].append(linha["todos_no_contexto"] == "Sim")
                for n in nomes:
                    if linha.get(f"pos_{n}") not in (None, ""):
                        posicoes[n][linha["tipo"]].append(int(linha[f"pos_{n}"]))
                        posicoes[n]["Total"].append(int(linha[f"pos_{n}"]))
        print(f"A continuar: {len(feitas)} perguntas já feitas em {saida}\n")

    with saida.open("a" if continuar else "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=campos, delimiter=";")
        if not continuar:
            w.writeheader()

        for p in perguntas:
            if p["id"] in feitas:
                continue
            t0 = time.time()
            linha = {"id": p["id"], "tipo": p["tipo"], "pergunta": p["pergunta"],
                     "esperado": ",".join(map(str, p["esperados"])) or "—"}

            contextos = {}
            for (metodo, col), nome in zip(configs, nomes):
                chunks = METODOS[metodo](p["pergunta"], COLECOES[col], K)
                contextos[nome] = chunks
                linha[f"artigos_{nome}"] = " | ".join(c["artigos"] for c in chunks)
                if p["esperados"]:  # as perguntas fora do âmbito não entram no Hit@K nem no MRR
                    pos = posicao(chunks, p["esperados"])
                    linha[f"pos_{nome}"] = pos
                    posicoes[nome][p["tipo"]].append(pos)
                    posicoes[nome]["Total"].append(pos)

            if p["esperados"]:
                contexto = contextos[f"{pesquisa}_artigo"]
                presentes = {int(a) for c in contexto for a in str(c["artigos"]).split(",") if a.strip().isdigit()}
                todos = set(p["esperados"]) <= presentes
                linha["todos_no_contexto"] = "Sim" if todos else "Não"
                cobertura[p["tipo"]].append(todos)
                cobertura["Total"].append(todos)

            if not so_recuperacao:
                linha["resposta_rag"], chunks = responder(p["pergunta"], "crp_artigos", K, pesquisa=pesquisa,
                                                          prompt=prompt, modelo=modelo)
                linha["avisos_citacoes"] = " | ".join(verificar_citacoes(linha["resposta_rag"], chunks)[1])
                if not sem_baseline:
                    linha["resposta_baseline"], _ = responder(p["pergunta"], usar_rag=False, modelo=modelo)

            linha["tempo_s"] = round(time.time() - t0)
            w.writerow(linha)
            f.flush()  # grava já, para não perder nada se o script for interrompido
            print(f"{p['id']} {p['tipo']:15} | " +
                  " ".join(f"{n}={linha.get(f'pos_{n}', '—')}" for n in nomes) +
                  f" | {linha['tempo_s']} s")

    # Tabelas finais: Hit@K e MRR por tipo de pergunta, uma tabela por coleção
    tipos = ["Total"] + sorted(t for t in posicoes[nomes[0]] if t != "Total")
    print(f"\nResultados gravados em {saida}")
    for col in COLECOES:
        print(f"\n=== Coleção: {col} — Hit@{K} / MRR ===")
        print(f"{'Tipo':15} {'N':>3} | " + " | ".join(f"{m:^14}" for m in METODOS))
        for t in tipos:
            valores = [resumo(posicoes[f"{m}_{col}"][t]) for m in METODOS]
            n = valores[0][2]
            print(f"{t:15} {n:>3} | " + " | ".join(f"{h:>4.0%} / {mr:.2f}  " for h, mr, _ in valores))

    # Cobertura total: só a pesquisa usada nas respostas, coleção por artigo
    print(f"\n=== Cobertura total (todos os artigos esperados no contexto), pesquisa {pesquisa} ===")
    for t in ["Total"] + sorted(t for t in cobertura if t != "Total"):
        v = cobertura[t]
        print(f"{t:15} {len(v):>3} | {sum(v) / len(v):>4.0%}")