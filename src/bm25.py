"""
Passo 6 — Pesquisa lexical BM25, com código próprio (sem bibliotecas externas).

O BM25 dá uma pontuação a cada chunk segundo as palavras da pergunta que ele contém:
  - palavras raras no corpus (IDF alto) valem mais do que palavras comuns;
  - repetir uma palavra ajuda, mas cada repetição vale menos (saturação, parâmetro k1);
  - chunks longos são penalizados, para não ganharem só por terem mais palavras (parâmetro b).

Uso (a partir da raiz do projeto):
  python src/bm25.py "pena de morte"            -> top 5 na coleção por artigo
  python src/bm25.py --fixos "pena de morte"    -> top 5 na coleção de tamanho fixo
"""
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

K1 = 1.5   # saturação da frequência do termo
B = 0.75   # peso da normalização pelo tamanho do chunk

FICHEIROS = {
    "crp_artigos": Path("data/processed/artigos.json"),
    "crp_fixos": Path("data/processed/chunks_fixos.json"),
}

# Palavras demasiado comuns para distinguir artigos (sem acentos, como ficam depois de normalizar)
STOPWORDS = set("""
a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela pelos pelas
para com sem sob sobre entre ate desde e ou nem mas que se ao aos a as quem qual quais
como quando onde ja nao sim mais menos muito pouco ser e sao foi era tem ter tera pode
podem deve devem ha haver este esta estes estas esse essa isso isto aquele aquela lhe lhes
seu sua seus suas meu minha meus minhas o que todo toda todos todas outro outra outros
outras qualquer quaisquer cada caso casos termos lei
""".split())


def normalizar(texto):
    """Minúsculas e sem acentos, para 'Constituição' e 'constituicao' contarem como a mesma palavra."""
    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def tokenizar(texto):
    """Divide em palavras e retira as stopwords e os números soltos."""
    palavras = re.findall(r"[a-z]+", normalizar(texto))
    return [p for p in palavras if p not in STOPWORDS and len(p) > 1]


class IndiceBM25:
    def __init__(self, chunks):
        self.chunks = chunks
        self.docs = [Counter(tokenizar(c["texto"])) for c in chunks]   # frequência de cada palavra por chunk
        self.tamanhos = [sum(d.values()) for d in self.docs]
        self.media = sum(self.tamanhos) / len(self.docs)
        n = len(self.docs)
        df = Counter(p for d in self.docs for p in d)                  # em quantos chunks aparece cada palavra
        self.idf = {p: math.log((n - f + 0.5) / (f + 0.5) + 1) for p, f in df.items()}

    def pontuar(self, pergunta):
        """Pontuação BM25 de todos os chunks para a pergunta."""
        termos = tokenizar(pergunta)
        pontuacoes = []
        for doc, tam in zip(self.docs, self.tamanhos):
            s = 0.0
            for t in termos:
                tf = doc.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * tam / self.media))
            pontuacoes.append(s)
        return pontuacoes

    def pesquisar(self, pergunta, k=5):
        pontuacoes = self.pontuar(pergunta)
        ordem = sorted(range(len(pontuacoes)), key=lambda i: pontuacoes[i], reverse=True)[:k]
        return [{"texto": self.chunks[i]["texto"], "artigos": self.chunks[i]["artigos"],
                 "pontuacao": pontuacoes[i]} for i in ordem]


_indices = {}  # cada índice é construído uma vez e reutilizado


def pesquisar_bm25(pergunta, colecao="crp_artigos", k=5):
    """Mesmo formato que recuperar() do rag.py: lista de chunks com 'texto' e 'artigos'."""
    if colecao not in _indices:
        chunks = json.loads(FICHEIROS[colecao].read_text(encoding="utf-8"))
        _indices[colecao] = IndiceBM25(chunks)
    return _indices[colecao].pesquisar(pergunta, k)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--fixos"]
    colecao = "crp_fixos" if "--fixos" in sys.argv else "crp_artigos"
    pergunta = " ".join(args) or "A pena de morte é permitida em Portugal?"
    print(f"BM25 ({colecao}) — top 5 para: {pergunta}")
    print("Palavras usadas:", tokenizar(pergunta))
    for c in pesquisar_bm25(pergunta, colecao):
        print(f"  artigos {c['artigos']:<12} pontuação {c['pontuacao']:.2f}")