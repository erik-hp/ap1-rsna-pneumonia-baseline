# AP2 — Ablações de ajuste fino (Seção 4) e de aumento de dados (Seção 5) no DINOv2

As ablações usam o melhor modelo do ajuste fino, o DINOv2 ViT-B/14 (AUC 0,892). Tudo o que não é o fator em estudo
fica igual à configuração principal (`docs/ap2_finetune.md`): a mesma partição por paciente NIH (seed 42), 224 px,
8 épocas, lote 64, AdamW com wd 0,05, 3 sementes (42, 43, 44), checkpoint e limiar escolhidos na validação e o mesmo
bootstrap pareado (2.000 reamostragens de pacientes NIH, seed 42). As 5.637 imagens de teste dos 2.352 pacientes
são as mesmas dos baselines, e nenhuma imagem foi excluída. Por isso todos os `bootstrap_test.csv` são pareados
linha a linha com os do probe, do ajuste fino e do RF.

Execução: kernel privado `erikholanda/ap2-abl-dinov2` (`kaggle/ap2-abl-dinov2.py`, commit 021d2c5), uma
única sessão T4 sequencial com 8,2 h de duração. Cada treino de DINOv2 leva cerca de 34 min. A checagem da LR 1e-5
(abaixo) rodou nos kernels `ap2-abl-dinov2-lr1e5-*`.

## Seção 4: estratégia de ajuste fino

As três variantes pedidas pelo enunciado são todas ajuste fino completo com o aumento `main`:

| Variante | Agendador | Taxa por camada | Grade de LR (validação, seed 42) | LR escolhida |
| --- | --- | --- | --- | --- |
| `constant` | nenhum (taxa constante) | igual | {3e-5, 1e-4} | 3e-5 |
| `cosine` | warmup linear de 1 época + cosseno | igual | {3e-5, 1e-4}, depois {1e-5} | 1e-5 (ver abaixo) |
| `cosine_llrd` (principal) | warmup + cosseno | LLRD 0,75 | {5e-5, 1e-4} | 1e-4 |

Sem LLRD, a base da rede recebe a taxa cheia. Com LLRD 0,75 e 13 níveis, o patch embedding recebe 0,75^13 ≈ 1/42
da taxa da cabeça. Por isso a grade das variantes sem LLRD foi deslocada para baixo, mantendo o mesmo número de
tentativas (2).

### Resultados (teste, média de 3 sementes, IC 95% bootstrap de pacientes)

| Variante | LR | AUC-ROC | AUC-PR | Acurácia balanceada | DP sementes (AUC) | Melhor época |
| --- | --- | --- | --- | --- | --- | --- |
| `constant` | 3e-5 | 0,841 [0,826–0,855] | 0,618 [0,577–0,655] | 0,760 | 0,017 | 7, 8, 8 |
| `cosine` | 3e-5 | 0,883 [0,869–0,895] | 0,712 [0,676–0,742] | 0,795 | 0,002 | 8, 8, 8 |
| `cosine` | 1e-5 | 0,890 (só seed 42) | 0,724 (só seed 42) | 0,803 | — | 8 |
| **`cosine_llrd`** | 1e-4 | **0,892 [0,879–0,903]** | **0,729 [0,692–0,759]** | **0,805** | 0,001 | 6, 6, 5 |

Diferenças pareadas (`results/ap2_ablation/paired_differences.csv`), em AUC-ROC:

| Comparação | Diferença [IC 95%] |
| --- | --- |
| cosseno − constante (efeito do agendador) | +0,042 [0,034–0,049] |
| cosseno+LLRD − cosseno, com LR 3e-5 no cosseno | +0,009 [0,006–0,012] |
| cosseno+LLRD − cosseno, com LR 1e-5 no cosseno (só seed 42)¹ | +0,002 [−0,000–0,005] |
| cosseno+LLRD − constante | +0,051 [0,042–0,059] |

¹ Seed 42 contra seed 42 da principal, mesmo bootstrap de pacientes. Não está em `paired_differences.csv`, que
só tem as configurações de 3 sementes; foi calculado de `lr_check_1e-5/.../predictions_test.csv` com
`holdout.paired_bootstrap`.

### Leitura crítica

- **O agendador é o fator que pesa, com uma ressalva igual à do LLRD.** A variante `constant` também escolheu
  3e-5, a borda inferior da grade, e a taxa constante a 1e-5 ainda não rodou (kernel na fila). O argumento usado
  abaixo para descontar o LLRD vale aqui também, então o −0,05 é um limite superior do efeito do agendador até essa
  checagem terminar. Mesmo assim, é improvável que ele some: na validação, a `constant` a 3e-5 (0,652) fica bem
  abaixo da `cosine` a 3e-5 (0,708), na mesma LR. Com taxa constante, a AUC cai 0,04–0,05 e o desvio entre sementes sobe
  de 0,002 para 0,017. A seed 44 termina com perda de treino 0,85, contra 0,61 no cosseno. Com 1e-4 constante,
  a AUC-PR de validação ficou em 0,54. Sem warmup e sem decaimento, o ViT perde parte das representações
  pré-treinadas logo nas primeiras épocas (validação na época 1: 0,43 com 1e-4 contra 0,55 com 3e-5).
- **O ganho do LLRD é, em boa parte, um artefato da grade.** Com a grade {3e-5, 1e-4}, a variante `cosine` escolheu 3e-5,
  na borda inferior, e ficou 0,009 abaixo da principal. Testada a 1e-5, ela alcançou AUC-PR de validação 0,725,
  empatada com a principal (0,731 e 0,728 nas duas LRs dela), e a diferença no teste caiu para +0,002, com IC
  cruzando zero. A conclusão defensável é que o LLRD serve como **forma de escolher a taxa**: ele deixa a rede menos
  sensível a uma LR alta na base. Com a LR certa, ele não acrescenta desempenho mensurável. Ele continua sendo a
  estratégia final por ser a prática padrão em ViTs e por ter sido escolhido antes da ablação.
- **Orçamento de ajuste desigual (ressalva).** O `cosine` teve 3 LRs testadas, contra 2 da principal e do
  `constant`. A assimetria favorece o `cosine`, e mesmo assim ele não supera a principal. A LR 1e-5 também é
  borda, e a validação ainda subia na época 8, então o `cosine` pode estar limitado pelo orçamento de 8 épocas.
- **Variantes não testadas:** descongelamento gradual e LP-FT. O enunciado aceita LLRD como a 3ª variante.
  O regime "só a cabeça" é o linear probe (AUC 0,858).

## Seção 5: aumento de dados

O fator é o aumento. A estratégia (`cosine_llrd`) e a LR (1e-4, escolhida para a principal) ficam fixas, e não
há nova busca de LR. A grade visual está em `docs/figures/ap2_augmentation_grid.png`. Ela foi gerada com a mesma
`gpu_augment` do treino, com exemplos escolhidos por regra fixa: os 2 primeiros pacientes de treino de cada classe
na ordem de `patientId`.

| Política | Transformações | Por que preserva o rótulo |
| --- | --- | --- |
| `none` | — | — |
| `main` (principal) | rotação ±10°, escala 0,9–1,1, translação ±6%, gama e contraste 0,9–1,1, brilho ±0,1 | variações de posicionamento e exposição de um PA/AP real; sem espelhamento (o coração mudaria de lado) e sem recorte forte (a opacidade pode estar na periferia) |
| `alt` | recorte redimensionado (70–100% da área), rotação ±15°, desfoque binomial 5x5 (50%), ruído gaussiano σ≤0,03 | recorte moderado mantém os dois pulmões quase inteiros; ruído e desfoque simulam equipamentos portáteis (AP no leito) |

Nas duas políticas, o aumento serve à **regularização**, não ao rebalanceamento. O desbalanceamento é tratado
na perda (`pos_weight`).

| Política | AUC-ROC | AUC-PR | Acurácia balanceada | Melhor época | Perda final de treino |
| --- | --- | --- | --- | --- | --- |
| `none` | 0,885 [0,872–0,897] | 0,716 [0,680–0,747] | 0,800 | 4, 3, 2 | 0,18 |
| `alt` | 0,890 [0,876–0,901] | 0,729 [0,693–0,759] | 0,801 | 6, 7, 6 | 0,59 |
| **`main`** | **0,892 [0,879–0,903]** | **0,729 [0,692–0,759]** | **0,805** | 6, 6, 5 | 0,58 |

| Comparação | AUC-ROC [IC 95%] | AUC-PR [IC 95%] |
| --- | --- | --- |
| main − none | +0,007 [0,003–0,010] | +0,013 [0,006–0,019] |
| alt − none | +0,004 [0,001–0,007] | +0,013 [0,004–0,021] |
| main − alt | +0,002 [0,000–0,005] | −0,000 [−0,006–0,005] |

### Leitura crítica

- **Sem aumento, a rede memoriza.** A perda de treino cai a 0,18, e a AUC-PR de validação atinge o pico nas
  épocas 2–4 e depois cai (0,719 → 0,607 na seed 42). O ganho do aumento no teste é pequeno (+0,007 de AUC),
  porque a escolha de checkpoint na validação já funciona como early stopping. Sem esse mecanismo, a diferença
  seria muito maior: na época 8, a AUC-PR de validação é 0,61 sem aumento, contra 0,72 com aumento.
- **As duas políticas empatam.** A diferença de AUC-ROC entre `main` e `alt` tem IC que toca zero, e a de AUC-PR
  é nula. A escolha da `main` como principal se sustenta pela justificativa clínica (menos destrutiva), não pelo
  desempenho.
- **Ressalva:** a LR não foi reajustada por política. Sem aumento, uma LR menor ou menos épocas poderia
  reduzir o sobreajuste, embora o checkpoint pela validação já faça parte desse papel.

## Custo computacional (T4, fp16)

| Configuração | Treinos (grade + sementes) | Tempo total |
| --- | --- | --- |
| `constant` | 4 | 2,4 h |
| `cosine` | 4 (+1 na checagem de 1e-5) | 2,3 h (+0,5 h) |
| `cosine_llrd` + `none` | 3 | 1,7 h |
| `cosine_llrd` + `alt` | 3 | 1,8 h |

Parâmetros treináveis: 85,7 M em todas as configurações (ajuste fino completo).

## Arquivos

- `results/ap2_ablation/<config>/`: `grid.json` (curvas por época de cada LR), `runs.json`,
  `metrics_by_seed.csv`, `predictions_test.csv`, `bootstrap_test.csv`
- `results/ap2_ablation/summary.csv`, `paired_differences.csv`, `run_info.json`
- `results/ap2_ablation/lr_check_1e-5/`: `cosine` com LR 1e-5 (só seed 42)
- `docs/figures/ap2_augmentation_grid.png` e `scripts/make_augmentation_grid.py`
