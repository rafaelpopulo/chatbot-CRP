"""
Passo 10 (3.ª fase) — Testa as 5 falhas do RAG da 2.ª fase com várias configurações de
prompt e modelo. A pesquisa é sempre a complementar, para que só o que se compara mude.
Grava tudo em testes/falhas.txt (UTF-8) e mostra o progresso no ecrã.

Uso (a partir da raiz do projeto):
  python testes/testar_falhas.py                                  -> llama3.1:8b, prompts v1 e v2
  python testes/testar_falhas.py qwen2.5:7b                       -> qwen2.5:7b, prompts v1 e v2
  python testes/testar_falhas.py llama3.1:8b qwen2.5:7b           -> os dois modelos
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rag import MODELO_LLM, responder  # noqa: E402

SAIDA = Path("testes/falhas.txt")
FALHAS = [
    ("P01", "A pena de morte é permitida em Portugal?", "art. 24.º, n.º 2"),
    ("P03", "Que matérias não podem ser alteradas numa revisão constitucional?", "art. 288.º"),
    ("P04", "Uma maioria de 2/3 eleita com um programa monárquico pode restaurar a monarquia?", "arts. 288.º e 286.º"),
    ("P05", "Que idade é preciso ter para ser candidato a Presidente da República?", "art. 122.º"),
    ("P15", "Em que casos pode haver um referendo nacional?", "art. 115.º, n.ºs 1 a 4"),
]

modelos = sys.argv[1:] or [MODELO_LLM]

with SAIDA.open("w", encoding="utf-8") as f:
    for pid, pergunta, esperado in FALHAS:
        f.write("=" * 80 + f"\n{pid} — {pergunta}\n(resposta esperada: {esperado})\n")
        for modelo in modelos:
            for versao in ("v1", "v2"):
                t0 = time.time()
                resposta, chunks = responder(pergunta, prompt=versao, modelo=modelo)
                segundos = time.time() - t0
                artigos = " | ".join(c["artigos"] for c in chunks)
                f.write(f"\n--- {modelo}, prompt {versao} | artigos: {artigos} | {segundos:.0f} s ---\n")
                f.write(resposta + "\n")
                f.flush()
                print(f"{pid} {modelo} {versao}: {segundos:.0f} s")
        f.write("\n")

print(f"\nRespostas gravadas em {SAIDA}")