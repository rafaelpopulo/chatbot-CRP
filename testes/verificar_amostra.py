"""
Verificação por amostragem da avaliação manual da 3.ª fase.

Para cada pergunta da amostra, junta num só ficheiro tudo o que é preciso para confirmar a
classificação: a pergunta, o texto dos artigos esperados, os artigos que o RAG recebeu, a resposta
com RAG e a classificação atribuída (com a nota). O autor lê, confirma ou corrige, e regista a
decisão em testes/verificacao_amostra.csv.

Uso (a partir da raiz do projeto):
  python testes/verificar_amostra.py                  -> amostra P01, P34, P37, P46, P53
  python testes/verificar_amostra.py P02 P10 P45      -> outra amostra
"""
import csv
import json
import sys
from pathlib import Path

AMOSTRA = sys.argv[1:] or ["P01", "P34", "P37", "P46", "P53"]
RESULTADOS = Path("testes/resultados_qwen_v2.csv")
AVALIACAO = Path("testes/avaliacao_manual_fase3.csv")
ARTIGOS = Path("data/processed/artigos.json")
SAIDA = Path("testes/verificacao_amostra.txt")
REGISTO = Path("testes/verificacao_amostra.csv")


def ler_csv(caminho):
    with caminho.open(encoding="utf-8-sig") as f:
        return {linha["id"]: linha for linha in csv.DictReader(f, delimiter=";")}


resultados = ler_csv(RESULTADOS)
avaliacao = ler_csv(AVALIACAO)
artigos = {a["numero"]: a["texto"] for a in json.loads(ARTIGOS.read_text(encoding="utf-8"))}

with SAIDA.open("w", encoding="utf-8") as f:
    for pid in AMOSTRA:
        r, a = resultados[pid], avaliacao[pid]
        f.write("=" * 90 + "\n")
        f.write(f"{pid} ({r['tipo']}) — {r['pergunta']}\n")
        f.write(f"Artigos esperados: {r['esperado']}\n")
        f.write(f"Artigos que o RAG recebeu (por ordem): {r['artigos_complementar_artigo']}\n\n")

        f.write("--- TEXTO DOS ARTIGOS ESPERADOS ---\n")
        for n in r["esperado"].split(","):
            if n.strip().isdigit():
                f.write(artigos[int(n)] + "\n\n")

        f.write("--- RESPOSTA COM RAG ---\n")
        f.write(r["resposta_rag"].strip() + "\n\n")

        f.write("--- CLASSIFICAÇÃO ATRIBUÍDA ---\n")
        f.write(f"Correção: {a['correcao_rag']} | Citação: {a['citacao_rag']} | Alucinação: {a['alucinacao_rag']}\n")
        f.write(f"Nota: {a['notas']}\n\n")
        f.write("A tua decisão: [ ] Concordo   [ ] Discordo  →  regista em testes/verificacao_amostra.csv\n\n")

# Cria o ficheiro de registo, se ainda não existir, para o autor preencher
if not REGISTO.exists():
    with REGISTO.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "correcao_atribuida", "concordo", "correcao_do_autor", "comentario"])
        for pid in AMOSTRA:
            w.writerow([pid, avaliacao[pid]["correcao_rag"], "", "", ""])

print(f"Amostra de {len(AMOSTRA)} perguntas gravada em {SAIDA}")
print(f"Regista as tuas decisões em {REGISTO}")