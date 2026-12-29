# Regra da confirmação (escrita antes de baixar os dados novos)

Escrita em 29/12/2026, por volta de 01h20 (Brasília), depois da triagem nos 36 datasets de desenvolvimento a 40% de
ruído e antes de baixar ou olhar qualquer dataset novo.

## Datasets
Os 12 primeiros da lista abaixo que o PMLB servir com 500 a 12 000 linhas, nesta ordem (nenhum está nos 36 de
desenvolvimento, nos 12 finais do artigo nem nas versões parecidas deles):
pendigits, ring, twonorm, magic, letter, wall_robot_navigation, ann_thyroid, led7, kr_vs_kp, dna, car_evaluation, pima,
coil2000, splice, titanic, nursery.

Mesmo protocolo dos outros: MLP 6x64 com dropout, ensemble de 4 redes extras e MC dropout já no cache, ruído simétrico
0/20/40% nos rótulos de treino da rede, sementes 42, 7, 2026, 1, 2, conjunto limpo pequeno, mesmas 21 entradas.

## Métodos congelados (nada é ajustado nos dados novos)
Focais:
- `cvx_gamfz_ens`: fuzzy aditivo convexo (logística + termos baixa/média/alta) com o risco do ensemble como 22ª entrada.
  Foi o melhor AUROC na triagem (0,810 contra 0,791 da logística de 21 entradas).
- `cvx_tsk2_ens`: TSK de 2 regras ajustado como logística convexa, com o risco do ensemble como entrada. O legível.
- `cvx_tsk2`: TSK de 2 regras convexo só com as 21 entradas.
Comparação: logística de 21 entradas (`lr_viz`), logística + risco do ensemble (`cvx_lr_rcv_ens`), ensemble profundo,
MC dropout, ConfidNet, softmax, DOCTOR, REL-U.

## Teste
Unidade = dataset (média das 5 sementes). Wilcoxon pareado e Holm por ruído, AUROC como métrica principal; AUGRC e
acurácia a 80% de cobertura como secundárias. A afirmação a confirmar: os focais com o ensemble ganham do ensemble
profundo, do ConfidNet, do softmax, do DOCTOR e do REL-U; contra a logística com as mesmas entradas, a expectativa é
empate. Os dados novos são olhados uma vez; o que sair é relatado como saiu.

## Mudanças antes de ver qualquer resultado dos dados novos (29/12, ~02h15)
- O PMLB serviu só 11 datasets que cabem na regra (wall_robot_navigation e pima não existem com esses nomes; magic,
  letter e nursery passam de 12 000 linhas). Ficam 11: pendigits, ring, twonorm, ann_thyroid, led7, kr_vs_kp, dna,
  car_evaluation, coil2000, splice, titanic.
- A v9 e a v9-z antigas (TSK treinados por gradiente) ficaram de fora: levavam 3 min por caso. Os outros concorrentes
  (softmax, DOCTOR, REL-U, ConfidNet, logística) são calculados como antes. Os 4 primeiros casos de ann_thyroid já
  tinham a v9; ela é ignorada na análise.
