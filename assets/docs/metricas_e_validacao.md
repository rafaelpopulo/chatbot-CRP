# Métricas e validação

## Conjunto de teste

60 perguntas (`testes/perguntas.csv`), cada uma com os artigos esperados: 11 literais, 28 factuais, 8 do dia a dia, 7 interpretativas e 6 fora do âmbito. As 20 da 2.ª fase estão incluídas.

## Recuperação (54 perguntas com artigo)

| Métrica | O que mede |
|---|---|
| Hit@5 | Se pelo menos um artigo certo está entre os 5 entregues ao modelo |
| MRR | A posição do primeiro artigo certo (média de 1/posição) |
| Cobertura total | Se **todos** os artigos esperados estão entre os 5 |

A precisão e o *recall* acrescentariam pouco: quase todas as perguntas têm só um ou dois artigos certos.

## Geração (60 perguntas)

| Critério | Categorias | Regras de desempate |
|---|---|---|
| Correção | Correta; Parcial; Errada; Recusa correta; Recusa indevida | Uma resposta que se contradiz conta como Errada; uma resposta certa mas sem uma parte essencial conta como Parcial |
| Citação | Artigo e número certos; Artigo certo, número errado; Artigo errado; Sem citação | Avalia-se a citação principal; uma recusa conta como Sem citação |
| Alucinação | Sim; Não | Sim se inventa texto, artigos, números ou factos que não estão na CRP |

A classificação foi feita com apoio de um LLM (Claude). O autor verificou uma amostra de 5 respostas do prompt v2 (`testes/verificacao_amostra.csv`).

## Verificação automática das citações

`verificar_citacoes()` (`src/rag.py`) assinala artigos que não existem, artigos que não foram recuperados e números que não existem no artigo. Não deteta um artigo real usado no sítio errado.

## O que não foi usado, e porquê

- **RAGAS:** exige um LLM como juiz. No CPU seria muito lento e um modelo de 7B é pouco fiável a avaliar raciocínio jurídico.
- **BLEU e ROUGE:** medem palavras em comum com uma resposta de referência, e não se a resposta é juridicamente correta.
