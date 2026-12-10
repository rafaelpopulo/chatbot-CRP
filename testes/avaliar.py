"""
Avaliação automática do protótipo (3.ª fase).

Lê as perguntas de testes/perguntas.csv (id;tipo;pergunta;esperados) e grava
os resultados num CSV à parte, para não apagar os da 2.ª fase.

Uso (a partir da raiz do projeto):
  python testes/avaliar.py --so-recuperacao        -> só a recuperação (alguns minutos)
  python testes/avaliar.py                         -> recuperação + respostas (várias horas no CPU)
  python testes/avaliar.py --saida testes/x.csv    -> escolher o ficheiro de saída
"""
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rag import recuperar, responder  # noqa: E402

K = 5
PERGUNTAS = Path("testes/perguntas.csv")
SAIDA = Path("testes/resultados_fase3.csv")
COLECOES = {"artigo": "crp_artigos", "fixo": "crp_fixos"}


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
    saida = Path(sys.argv[sys.argv.index("--saida") + 1]) if "--saida" in sys.argv else SAIDA

    perguntas = carregar_perguntas(PERGUNTAS)
    print(f"{len(perguntas)} perguntas carregadas de {PERGUNTAS}\n")

    campos = ["id", "tipo", "pergunta", "esperado"]
    for nome in COLECOES:
        campos += [f"pos_{nome}", f"artigos_rec_{nome}"]
    campos += ["resposta_rag", "resposta_baseline", "tempo_s"]

    # posicoes[metodo][tipo] = lista de posições; o tipo "Total" junta todas
    posicoes = {nome: defaultdict(list) for nome in COLECOES}

    with saida.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=campos, delimiter=";")
        w.writeheader()

        for p in perguntas:
            t0 = time.time()
            linha = {"id": p["id"], "tipo": p["tipo"], "pergunta": p["pergunta"],
                     "esperado": ",".join(map(str, p["esperados"])) or "—"}

            for nome, colecao in COLECOES.items():
                chunks = recuperar(p["pergunta"], colecao, K)
                linha[f"artigos_rec_{nome}"] = " | ".join(c["artigos"] for c in chunks)
                if p["esperados"]:  # as perguntas fora do âmbito não entram no Hit@K nem no MRR
                    pos = posicao(chunks, p["esperados"])
                    linha[f"pos_{nome}"] = pos
                    posicoes[nome][p["tipo"]].append(pos)
                    posicoes[nome]["Total"].append(pos)

            if not so_recuperacao:
                linha["resposta_rag"], _ = responder(p["pergunta"], "crp_artigos", K)
                linha["resposta_baseline"], _ = responder(p["pergunta"], usar_rag=False)

            linha["tempo_s"] = round(time.time() - t0)
            w.writerow(linha)
            f.flush()  # grava já, para não perder nada se o script for interrompido
            print(f"{p['id']} {p['tipo']:15} | " +
                  " ".join(f"{n}={linha.get(f'pos_{n}', '—')}" for n in COLECOES) +
                  f" | {linha['tempo_s']} s")

    # Tabela final: Hit@K e MRR por tipo de pergunta e por método
    tipos = ["Total"] + sorted(t for t in posicoes["artigo"] if t != "Total")
    print(f"\n=== Recuperação (Hit@{K} / MRR) — resultados em {saida} ===")
    print(f"{'Tipo':15} {'N':>3} | " + " | ".join(f"{n:^15}" for n in COLECOES))
    for t in tipos:
        valores = [resumo(posicoes[n][t]) for n in COLECOES]
        n = valores[0][2]
        print(f"{t:15} {n:>3} | " + " | ".join(f"{h:>5.0%} / {m:.2f}  " for h, m, _ in valores))