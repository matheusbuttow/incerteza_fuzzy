# Métricas de trajetória nas sondas: famílias e fusão por Choquet

Análise feita em **6 datasets públicos do PMLB** que fazem o papel dos seus (satimage, segmentation, page_blocks, waveform_40, texture, vehicle; de 846 a 6.435 exemplos e de 3 a 11 classes), com **3 sementes** (42, 7, 2026): 18 rodadas. Os números servem para decidir o método; para o artigo, rode o `analise_features.py` nos seus datasets.

## Como foi feito

1. **Divisão** estratificada 60/20/20: treino da rede / treino do sistema fuzzy (FIS) / teste.
2. **Rede:** MLP comum, 6 camadas ocultas de 64 (ReLU), 100 épocas, Adam. **Sondas:** uma regressão logística por camada (entrada + 6 ocultas), alvo = decisão da rede, C = 0,1. A sonda da última camada concorda com a rede em 96,5% a 100% dos exemplos de teste.
3. **Espaço das sondas:** estado $z_\ell$ = clr das probabilidades da sonda; atualização $m_\ell = z_\ell - z_{\ell-1}$. Daí saem 18 métricas globais (as novas de trajetória e as suas: TV, D, H̄, A, J, ν, δ, mais a confiança p da softmax só como referência) e 7 por classe.
4. **Correlação** de Spearman em cada rodada (parte de teste), média das 18. Duplicata se |ρ| ≥ 0,95; bloco redundante se |ρ| ≥ 0,85.
5. **Informação:** AUROC de cada métrica global para o erro da rede e de cada métrica por classe para a classe verdadeira; "além do escore" = a mesma AUROC dentro de quintis de p (globais) ou do escore da classe (por classe).
6. **FIS:** SCBRF com base de 16 regras compartilhada pelas classes, gaussianas, t-norma produto, combinação aditiva no passo 3, $p_k \propto Y_k^\beta$. Cada família vira uma entrada de três jeitos: a melhor métrica da família, a média ou uma Choquet 2-aditiva (forma mín/máx) aprendida junto. Entradas normalizadas pela distribuição empírica da parte do FIS e orientadas (maior = mais da família).

## 1. Só três blocos se repetem; as métricas novas trazem sinais distintos

![Correlação entre métricas](correlacao.png)

Média de Spearman nas 18 rodadas, parte de teste. (a) 18 métricas globais, (b) 7 por classe; linhas pretas separam as famílias conceituais (base, oscilação, conflito, convergência, esforço, familiaridade). 

- **Duplicatas exatas:** curvatura e cosseno consecutivo (ρ = −1, por definição); escore final e A_k (ρ = 0,995).
- **Blocos redundantes:** TV e D (ρ = 0,93); p, H̄, A e J (|ρ| de 0,84 a 0,94): as quatro medem a mesma coisa, a confiança.
- **Métricas novas:** |ρ| ≤ 0,47 entre si e ≤ 0,36 com as antigas. Cada uma mede algo diferente.

As famílias conceituais não batiam com os dados (H̄, A e J estavam em três famílias diferentes), então o FIS usou as **famílias ajustadas**:

| Família | Métricas |
|---|---|
| oscilação | curvatura, TV, D |
| confiança | H̄, A, J |
| conflito | suporte contraditório, massa ortogonal, alinhamento |
| convergência | coerência, direção para o final |
| esforço | esforço tardio, comprimento de arco, magnitude máx. relativa |
| familiaridade | ν, δ |
| por classe | A_k; reversões e TV_k; suporte contraditório_k; coerência_k; esforço tardio_k |

Tabela completa, com AUROC e o motivo de cada remoção: `familias.csv`.

## 2. O que cada métrica informa

- **Globais, erro da rede** (AUROC média): p 0,88; H̄ 0,88; A 0,88; J 0,85; δ 0,74; ν 0,72; alinhamento 0,69; D 0,68. As métricas novas ficam entre 0,57 e 0,69.
- **Além de p** (dentro de quintis de confiança): H̄ 0,75, δ 0,71, A 0,71, J 0,67, ν 0,66, D 0,62, alinhamento 0,62; as outras novas entre 0,51 e 0,59.
- **Por classe:** A_k separa a classe verdadeira com AUROC 0,98; suporte contraditório_k 0,79 e coerência_k 0,83, mas **dentro** de faixas do escore caem para 0,44 e 0,49, e nenhuma métrica por classe passa de 0,56 além do escore: o que mostram vem quase todo do próprio escore.

## 3. Fusão: Choquet empata com a média; as duas superam o representante e a softmax em calibração

![Ablação da fusão](ablacao.png)

Cada ponto é uma rodada (18): valor do método menos o da softmax da mesma rede (linha tracejada); traço = mediana. NLL em escala symlog.

| Fusão | Acurácia | NLL | ECE |
|---|---|---|---|
| softmax da rede | 0,910 | 0,469 | 0,066 |
| representante | 0,903 | 0,284 | 0,041 |
| média | 0,911 | 0,253 | 0,034 |
| Choquet 2-aditiva | 0,908 | 0,255 | 0,033 |

Médias das 18 rodadas. Wilcoxon pareado (`testes_ablacao.csv`):

- **Choquet × média:** nenhuma diferença (p = 0,16 a 0,97).
- **Choquet e média × representante:** melhores em acurácia (mediana +0,006; p = 0,022 e 0,009) e NLL (p = 0,034 e 0,007).
- **Choquet e média × softmax:** NLL menor (mediana −0,047 e −0,045; p = 0,030 e 0,027) e ECE menor (−0,013 e −0,010; p = 0,003 e 0,004), sem diferença clara de acurácia (p = 0,36 e 0,55).

**A medida aprendida é quase aditiva:** |interação| > 0,1 em só 8 de 270 casos (família × par × rodada). Os Shapley médios (`shapley.csv`) espalham o peso pelas métricas de cada família, por exemplo: conflito, suporte contraditório 0,48, alinhamento 0,32, massa ortogonal 0,20; convergência, direção para o final 0,58, coerência 0,42. Com as famílias conceituais originais (antes do ajuste) o quadro foi o mesmo: Choquet 0,913 e média 0,910 de acurácia, sem diferença.

## 4. Tirando uma família por vez

O FIS (fusão pela média) foi treinado de novo nas 18 rodadas sem cada família, a partir das métricas já salvas, e comparado com a versão com todas (`selecao_familias.csv`; Wilcoxon pareado).

| Configuração | Acurácia | NLL | ECE | Efeito de tirar (mediana, p) |
|---|---|---|---|---|
| todas as famílias | 0,908 | 0,250 | 0,029 | referência |
| só o escore da classe (A_k) | 0,906 | 0,242 | 0,026 | nenhum (p ≥ 0,61) |
| sem oscilação_k | 0,912 | 0,241 | 0,031 | **acurácia +0,003 (p = 0,031); NLL −0,004 (p = 0,043)** |
| sem confiança | 0,911 | 0,286 | 0,034 | acurácia +0,001 (p = 0,064) |
| sem as outras 8 | 0,904 a 0,908 | 0,246 a 0,328 | 0,030 a 0,038 | nenhum (p ≥ 0,11) |

- **Só a oscilação por classe atrapalha** (reversões e TV_k): sem ela a acurácia sobe um pouco.
- **Só com A_k o FIS fica igual** à versão com tudo, e ainda melhor que a softmax em NLL (mediana −0,058; p = 0,003) e ECE (−0,024; p = 0,001), com a mesma acurácia (p = 0,43).
- **Por quê:** as features globais têm o mesmo valor para todas as classes, então mudam o quanto o FIS confia, mas quase nunca mudam qual classe vence. E as features novas por classe vêm quase todas do próprio escore (seção 2).

## 5. Os três ajustes: sem oscilação por classe, globais só na calibração, classe nas camadas do meio

O que mudou no `analise_features.py`:

1. **Saiu a oscilação por classe** (reversões, TV_k).
2. **As features globais saíram das regras** e foram para um **calibrador** à parte: um TSK aditivo de ordem zero, com termos baixa/média/alta, que multiplica a confiança ($p_k \propto Y_k^{\beta(x)}$). Como β(x) > 0, ele muda o quanto o FIS confia, mas nunca qual classe vence.
3. **Entraram features por classe das primeiras camadas e do meio da rede:** apoio a k no primeiro terço (inicio_k) e no terço do meio (meio_k), fração das camadas que votam em k (votos_k), em que ponto k passa a vencer até o fim (estabiliza_k) e quanto o apoio sobe só no fim (subida_k).

Médias das 18 rodadas, parte de teste. A coluna "AUROC do erro" mede o quanto a confiança do método separa os erros dos acertos:

| Configuração | Acurácia | NLL | ECE | AUROC do erro |
|---|---|---|---|---|
| softmax da rede | 0,910 | 0,469 | 0,066 | 0,878 |
| só A_k | 0,909 | 0,244 | 0,027 | 0,884 |
| globais nas regras | 0,910 | 0,252 | 0,034 | 0,893 |
| globais na calibração | 0,908 | 0,262 | 0,031 | 0,886 |
| + primeiras camadas e meio | 0,909 | 0,261 | 0,037 | 0,887 |
| + primeiras camadas e meio (Choquet) | 0,910 | 0,278 | 0,040 | 0,882 |

Wilcoxon pareado (`testes_fis.csv`):

- **Nenhum dos ajustes mudou algo com significância:** calibração × regras, p ≥ 0,13; com × sem as camadas do meio, p ≥ 0,17; Choquet × média, p ≥ 0,40.
- **As versões do FIS empatam com a softmax em acurácia** (médias de 0,908 a 0,910; nas três testadas contra ela, p ≥ 0,34). **Só A_k** é a mais simples e a mais bem calibrada: NLL −0,063 (p = 0,002) e ECE −0,011 (p = 0,004) em relação à softmax.
- **Detecção de erro:** os FIS ficam de 0,882 a 0,893 contra 0,878 da softmax, sem diferença significativa nas três testadas (p ≥ 0,21).
- **As features novas por classe** se parecem muito com A_k (ρ 0,89 no início e 0,98 no meio). Mas inicio_k separa a classe certa melhor que A_k dentro de faixas do escore (0,835 contra 0,774), e mesmo assim o FIS não ganhou acurácia com ela.
- **As regras do calibrador fazem sentido:** vizinhos que concordam (ν baixo) aumentam a confiança em todas as 18 rodadas (peso médio +0,46); indecisão alta (H̄) a reduz (−0,18).

## 6. Com rótulos ruidosos

Uma fração dos rótulos do **treino da rede** (60%) foi trocada por outra classe ao acaso: 0%, 20% ou 40%. As partes do FIS e de teste ficaram limpas, como num conjunto de validação confiável. Entrou também a comparação justa de calibração: a **softmax + temperatura**, com um T ajustado nos mesmos 20% que o FIS usa (Guo et al., 2017).

![Efeito do ruído](ruido.png)

Linha = média das 18 rodadas; pontos = rodadas. (a) acurácia, (b) NLL no teste.

| Ruído | Configuração | Acurácia | NLL | ECE | AUROC do erro |
|---|---|---|---|---|---|
| 0% | softmax + temperatura | 0,910 | 0,240 | 0,025 | 0,876 |
| 0% | FIS + camadas do meio | 0,909 | 0,261 | 0,037 | 0,887 |
| 20% | softmax + temperatura | 0,845 | 0,443 | 0,041 | 0,794 |
| 20% | FIS só A_k | 0,846 | 0,416 | 0,043 | 0,824 |
| 20% | FIS + globais na calibração | 0,864 | 0,371 | 0,036 | 0,850 |
| 20% | **FIS + camadas do meio** | **0,877** | **0,332** | 0,040 | **0,856** |
| 40% | softmax + temperatura | 0,789 | 0,605 | 0,052 | 0,749 |
| 40% | FIS só A_k | 0,787 | 0,551 | 0,042 | 0,792 |
| 40% | FIS + globais na calibração | 0,800 | 0,500 | 0,047 | 0,822 |
| 40% | **FIS + camadas do meio** | **0,836** | **0,446** | 0,041 | **0,838** |

Wilcoxon pareado (`testes_ruido.csv`):

- **Sem ruído, a softmax + temperatura empata com os FIS.** A vantagem de calibração das seções 3 a 5 vinha de o FIS usar os 20% limpos que a softmax pura não usava.
- **Com ruído, o FIS + camadas do meio supera a softmax + temperatura.** Em 20%: acurácia mediana +0,012 (p = 0,002) e NLL −0,064 (p = 0,0001). Em 40%: acurácia +0,017 (p = 0,004) e NLL −0,199 (menor nas 18 rodadas, p < 0,001).
- **O ganho vem das camadas do meio:** contra o FIS sem elas, +0,006 (p < 0,001) com 20% e +0,009 (p = 0,009) com 40%. O FIS só com A_k, que usa os mesmos dados limpos, não ganha acurácia (p ≥ 0,15).
- **Choquet × média:** sem diferença de acurácia (p ≥ 0,26).
- **Por dataset, com 40%:** waveform_40 0,517 → 0,649; vehicle 0,551 → 0,659; segmentation 0,895 → 0,926; texture e satimage +0,01; page_blocks −0,010.

Leitura: com ruído, a rede decora os rótulos errados nas últimas camadas, enquanto as primeiras camadas e as do meio ainda apontam para a classe certa. O FIS aprende com poucas regras quando confiar nelas.

## Limites

- Datasets públicos, não os seus; MLP de 6 camadas (com redes mais rasas o caminho fica curto).
- As 18 rodadas não são independentes (3 sementes por dataset), então os p são indicativos.
- O passo 3 do FIS ficou fixo na combinação aditiva; a comparação das 7 agregações ainda não foi feita.
- As comparações de calibração das seções 3 a 5 são contra a softmax sem temperatura; a comparação justa é a da seção 6.
- O FIS usa 20% de dados com rótulos limpos. Falta um concorrente que use os mesmos dados e as mesmas entradas sem ser fuzzy (por exemplo, uma regressão logística sobre as features por classe).
- J usa a probabilidade da softmax da rede; se o artigo disser que a softmax sai, J precisa ser repensada.

## Arquivos

- `analise_features.py`: o script inteiro. Uso: `python analise_features.py dados/*.csv --saida saida/` (cada CSV: última coluna = classe).
- `metricas_<dataset>.csv.gz`: uma linha por exemplo × classe (partes FIS e teste), com as métricas globais repetidas nas classes.
- `resultados_ruido.csv`, `testes_ruido.csv`, `conferencia_ruido.csv`, `resultados_fis.csv`, `testes_fis.csv`, `regras_calibracao_por_rodada.csv`, `informacao_por_classe_v2.csv`, `familias.csv`, `selecao_familias.csv`, `selecao_familias_rodadas.csv`, `informacao_por_rodada.csv`, `ablacao.csv`, `testes_ablacao.csv`, `shapley.csv`, `shapley_por_rodada.csv`, `conferencia.csv`.
