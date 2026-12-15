"""Procura um termo no corpus e mostra em que artigos aparece.
Uso: python testes/procurar.py "habeas corpus"
"""
import json
import sys

termo = " ".join(sys.argv[1:]).lower()
artigos = json.load(open("data/processed/artigos.json", encoding="utf-8"))
hits = [a for a in artigos if termo in a["texto"].lower()]
print(f"'{termo}' aparece em {len(hits)} artigo(s)")
for a in hits:
    print(f"  art. {a['numero']}.º — {a['epigrafe']}")
    print()
    print(a["texto"])
    print("-" * 60)