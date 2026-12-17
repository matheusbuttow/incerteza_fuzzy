# Cabeça fuzzy no lugar da softmax (dados tabulares)

Código do artigo novo: um sistema fuzzy (SCBRF) que **escolhe a classe no lugar da softmax**, lendo o comportamento da rede camada por camada.

## Como funciona

```
exemplo (linha da tabela)
   │
1. REDE: MLP de 6 camadas, treinada e congelada
   │
2. SONDAS: em cada camada, uma regressão logística responde
   "se a rede parasse aqui, que classe daria?"
   │
3. FEATURES (no caminho das sondas)
   • por classe k: apoio a k nas primeiras camadas, no meio e no fim (A_k), conflito, coerência, esforço
   • globais: oscilação, confiança, conflito, convergência, esforço, familiaridade
   │
4. FAMÍLIAS: features parecidas viram um número só (média ou integral de Choquet)
   │
5. SISTEMA FUZZY
   • regras com as features POR CLASSE escolhem a classe
   • um calibrador TSK com as features GLOBAIS só ajusta a confiança (não muda a classe)
```

## Como rodar

```bash
# nos seus datasets (CSV, a última coluna é a classe), com ruído de 0%, 20% e 40% nos rótulos de treino da rede
python cabeca_fuzzy/analise_features.py dados_tabulares/*.csv --ruido 0 0.2 0.4 --saida saida_cabeca_fuzzy

# nos datasets públicos do PMLB (baixa sozinho)
python cabeca_fuzzy/analise_features.py --pmlb satimage segmentation page_blocks waveform_40 texture vehicle --ruido 0 0.2 0.4
```

Roda na CPU. Cada dataset × semente leva de 5 a 30 segundos.

**Divisão dos dados:** 60% treinam a rede (com o ruído, se houver), 20% treinam o sistema fuzzy (rótulos limpos) e 20% são o teste (rótulos limpos).

## O que sai

- `resultados.csv`: acurácia, NLL, ECE e AUROC do erro para cada configuração, dataset, semente e nível de ruído.
- `shapley.csv`: valores de Shapley e interações da integral de Choquet em cada família.
- `regras_calibracao.csv`: os pesos das regras do calibrador ("se a família está baixa/média/alta, a confiança muda em w").
- `informacao_por_classe.csv` e `conferencia.csv`: AUROC de cada feature por classe; acurácia da rede e ruído real em cada rodada.

**Configurações comparadas:**

| Configuração | O que é |
|---|---|
| softmax da rede | a rede sozinha |
| softmax + temperatura | a rede com um T ajustado nos 20% limpos (comparação justa de calibração) |
| só A_k | fuzzy só com o apoio das últimas camadas a cada classe |
| globais nas regras | features globais junto nas regras |
| globais na calibração | features globais só no calibrador |
| + camadas do meio | também o apoio a cada classe nas primeiras camadas e no meio |
| + camadas do meio (Choquet) | idem, com as famílias juntadas pela integral de Choquet |

## Resultados nos datasets públicos

Em `resultados_pmlb/` (6 datasets do PMLB × 3 sementes); o relatório completo é o `REPORT.md`, seção 7. Todas as versões rodaram nas mesmas condições. Acurácia média:

| Ruído | softmax + temperatura | v1 inicial (média) | v5 fuzzy + camadas do meio (média) | v5 (Choquet) | LR condicional | LR multinomial |
|---|---|---|---|---|---|---|
| 0% | 0,910 | 0,910 | 0,909 | 0,910 | 0,916 | 0,914 |
| 20% | 0,845 | 0,864 | 0,877 | 0,877 | 0,874 | 0,877 |
| 40% | 0,789 | 0,809 | 0,836 | 0,834 | 0,831 | 0,832 |

- **Com ruído, a v5 ganha da rede e das versões anteriores** (Wilcoxon com Holm, p ≤ 0,034 com 40%).
- **Empata com regressões logísticas que usam as mesmas features:** o ganho vem das features das primeiras camadas e do meio. O fuzzy acrescenta regras legíveis.
- **A integral de Choquet empata com a média.**

Para rodar todas as versões e métricas: o script já inclui tudo (as `CONFIGS` em `analise_features.py`, mais as duas logísticas).
