# Classificadores fuzzy conhecidos contra a logística para detectar o erro da rede

29/12/2026. Branch `v9-z`, código em `cabeca_fuzzy/experimentos/` (`fuzzy_conhecidos.py`, `flr.py`, `fuzzy_lr.py`,
`analise_fz.py`, `tabelas_fz.py`, `rodar_triagem.sh`, `regra_confirmacao_fuzzy.md`).

## Resposta curta

1. **Com as mesmas 21 entradas, nenhum modelo passou da logística** (AUROC 0,791 a 40% de ruído, 36 datasets).
   Nem os não fuzzy: random forest 0,782 (14/22), gradient boosting 0,754 (10/26). Os melhores fuzzy só empatam:
   TSK de 2 regras ajustado de forma convexa 0,790 (16/20), modelo fuzzy aditivo 0,789, FLR por mínimos quadrados 0,789,
   bagging de árvores fuzzy 0,793 (20/16). Com estas entradas a logística já é o teto.
2. **O que ganha é colocar o risco do ensemble profundo como mais uma entrada.** Fuzzy aditivo + ensemble: 0,810
   (32/4 contra a logística, 29/7 contra o ensemble sozinho, Holm ≤ 0,002). TSK de 2 regras + ensemble: 0,807.
   **Confirmado em 11 datasets novos** do PMLB (regra congelada antes, ver `regra_confirmacao_fuzzy.md`): a 40% de ruído,
   0,856 contra 0,837 do ensemble (10/1, Holm 0,021) e 0,826 da logística (11/0).
3. **Ressalvas honestas.** (a) A logística com a mesma entrada extra também chega lá (0,8095; 0,855 nos novos): o ganho é
   da informação, não do fuzzy. (b) **Sem ruído o ensemble sozinho é o melhor** (0,840 contra 0,821 no desenvolvimento;
   0,875 contra 0,869 nos novos, 0/11). A 20% é empate. (c) O ensemble custa treinar 5 redes.
4. **Contra os métodos tradicionais de uma rede só** (softmax, DOCTOR, REL-U, MC dropout, ConfidNet), qualquer um dos
   bons fuzzy ganha com folga a 20% e 40%: a 40%, o TSK de 2 regras + ensemble ganha do ConfidNet em 11/11 datasets novos.

## Figura

![Desempenho contra número de regras](fuzzy_conhecidos.png)

Diferença pareada de AUROC para a logística (mesmas 21 entradas) contra o número de regras, 36 datasets de
desenvolvimento, 40% de ruído nos rótulos de treino da rede, 5 sementes. Barras: intervalo t de 95% da média das
diferenças por dataset (n = 36; 22 para as regras de 2 antecedentes, que eram lentas demais nos datasets grandes).
Regras = mediana por caso (folhas nas árvores; coeficientes fuzzy não nulos na FLR e nos modelos L1). Linhas cinzas:
ensemble profundo e ConfidNet. Só os dois modelos com o risco do ensemble ficam acima de zero.

## Números principais (AUROC médio; dataset = unidade)

| método | 0% | 20% | 40% | 40%, novos | contra a logística (40%) | contra o ensemble (40%) |
|---|---|---|---|---|---|---|
| fuzzy aditivo + ensemble | 0,821 | 0,816 | **0,810** | **0,856** | 32/4 | 29/7 |
| TSK 2 regras + ensemble | 0,818 | 0,809 | 0,807 | 0,853 | 29/7 | 29/7 |
| logística + ensemble (controle) | 0,825 | 0,817 | 0,809 | 0,855 | 33/3 | 30/6 |
| ensemble profundo (5 redes) | **0,840** | 0,817 | 0,777 | 0,837 | 16/20 | — |
| logística, 21 entradas | 0,808 | 0,794 | 0,791 | 0,826 | — | 20/16 |
| TSK 2 regras convexo | 0,805 | 0,788 | 0,790 | 0,826 | 16/20 | 22/14 |
| ConfidNet | 0,793 | 0,781 | 0,772 | 0,804 | 9/27 | 14/22 |
| softmax | 0,810 | 0,768 | 0,712 | 0,783 | 2/34 | 4/32 |

"a/b" = em quantos datasets o método ganha/perde. A tabela completa, com 27 métodos, pontos positivos e negativos,
regras, empates e tempo, está em `tabela_metodos_fuzzy.csv`; todos os testes (Wilcoxon pareado, Holm por ruído, AUROC,
AUGRC e acurácia a 80% de cobertura) em `testes_fuzzy_conhecidos.csv`.

Recusando os 20% mais arriscados a 40% de ruído, a acurácia aceita vai de 0,656 (sem recusa) para 0,729 com o fuzzy
aditivo + ensemble, contra 0,720 do ensemble, 0,723 da logística e 0,703 do softmax (desenvolvimento). Nos novos: 0,792
→ 0,871, contra 0,864 do ensemble e 0,847 do softmax.

## O que foi testado

- **Conhecidos:** árvore de decisão fuzzy ([Janikow 1998](https://doi.org/10.1109/3477.658573) (not read in full);
  pacote fuzzytree), bagging de árvores fuzzy, sistema fuzzy genético (ex-fuzzy), regressão logística fuzzy (FLR)
  possibilística ([Tanaka et al. 1982](https://doi.org/10.1109/TSMC.1982.4308925) (not read in full);
  [Pourahmad et al. 2011](https://doi.org/10.22111/ijfs.2011.232) (not read in full)) e por mínimos quadrados fuzzy
  ([Diamond 1988](https://doi.org/10.1016/0020-0255%2888%2990047-3) (not read in full)).
- **Novos nossos:** TSK de 2 e 3 regras com antecedentes fixos ajustado como logística convexa (contém a logística como
  caso particular); modelo fuzzy aditivo; logísticas L1 sobre graus fuzzy; regras de 1–2 antecedentes escolhidas por L1;
  kNN fuzzy de erro ([Keller et al. 1985](https://doi.org/10.1109/TSMC.1985.6313426) (not read in full)) como entrada; o
  risco do ensemble como entrada; e, a 0% de ruído, uma correção em cima do ensemble (logística 0,834 e fuzzy 0,831, contra
  0,840 do ensemble: empate, 17/16 e 18/16).
- **Não fuzzy:** random forest, gradient boosting, ensemble profundo, MC dropout.
- **FURIA** ([Hühn & Hüllermeier 2009](https://doi.org/10.1007/s10618-009-0131-8) (not read in full)) **não rodou**: o
  Weka e o pacote dele vêm do Maven Central, que a rede desta sessão recusou.

## O que aprendemos

- **A FLR da literatura não serve para rótulos 0/1.** A versão possibilística (programação linear de Tanaka) degenera:
  todos os coeficientes saem zero e o modelo vira um intervalo que cobre tudo (AUROC 0,5). Com rótulos fuzzy de Keller
  ela funciona, mas perde (0,775, 5/31). A versão de mínimos quadrados vira, na prática, uma regressão linear do logit
  e empata com a logística. O trabalho recente que diz que a FLR ganha de tudo em classificação
  ([Charizanos et al. 2024](https://doi.org/10.1186/s12874-024-02270-x) (not read in full)) estima os coeficientes por
  busca aleatória e relata MCC de 0,30 para os métodos de aprendizado de máquina; não vimos nada parecido aqui.
- **Treinar o TSK de forma convexa resolve a perda da v9-z.** Com antecedentes fixos, o logit é linear nos
  consequentes, e o ajuste vira uma logística. O TSK de 2 regras convexo (0,790) fica acima da v9-z treinada por
  gradiente (0,783, que perde 9/27 da logística). Em 35 dos 180 casos a validação escolheu "sem regras" (a logística);
  nos outros, as regras se dividem por "vizinhos limpos concordam" (78), "entropia" (34) e "margem" (33).
- **Regras demais sobreajustam no conjunto limpo pequeno.** TSK de 3 regras perde 8/28; 5 triangulares por entrada
  perdem 6/30; o genético, com inferência por regra vencedora, deixa 63% dos riscos empatados e é o pior fuzzy (0,725).
- **Não há espaço para modelo melhor, só para informação nova.** Com as 21 entradas, tudo converge para ~0,79; o kNN
  fuzzy de erro como 22ª entrada dá +0,0013 (n.s.); o risco do ensemble dá +0,019.

## Limites

- Os 12 datasets finais do artigo não foram usados. A confirmação usou 11 datasets novos (a regra pedia 12; o PMLB só
  serviu 11 que cabem na faixa de 500 a 12 000 linhas), olhados uma vez. Nos novos, a v9 e a v9-z antigas não
  rodaram (levavam 3 min por caso).
- O bagging de árvores fuzzy, a árvore, o genético e as L1 foram medidos só a 40%. As regras de 2 antecedentes só em
  22 dos 36 datasets.
- O genético teve gerações limitadas (100 gerações, população 50); a biblioteca quebra em conjuntos limpos pequenos, e
  nesses casos usamos partições fixas de 3 termos.
- "Not read in full": as citações acima foram conferidas pelo DOI e pelo resumo; os métodos foram implementados a
  partir das descrições, não do código dos autores.
