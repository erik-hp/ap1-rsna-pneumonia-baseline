# AP2 — Ablações de ajuste fino (Seção 4) e de aumento de dados (Seção 5) no DINOv2

As ablações usam o melhor modelo do ajuste fino, o DINOv2 ViT-B/14 (AUC 0,892). Tudo o que não é o fator em estudo
fica igual à configuração principal (`docs/ap2_finetune.md`): a mesma partição por paciente NIH (seed 42), 224 px,
8 épocas, lote 64, AdamW com wd 0,05, 3 sementes (42, 43, 44), checkpoint e limiar escolhidos na validação e o mesmo
bootstrap pareado (2.000 reamostragens de pacientes NIH, seed 42). As 5.637 imagens de teste dos 2.352 pacientes
são as mesmas dos baselines, e nenhuma imagem foi excluída. Por isso todos os `bootstrap_test.csv` são pareados
linha a linha com os do probe, do ajuste fino e do RF.

**Execuções que entram nas tabelas.** São os kernels privados `erikholanda/ap2-abl-dinov2-weights-sched`
(constante e cosseno) e `-weights-aug` (`none` e `alt`), no commit c42755b, com `--save-weights`. Cada um usou uma
sessão T4, e os dois somam 7,1 h. A escolha da LR foi feita antes, só na validação, nas execuções de
`results/ap2_ablation/selecao_lr/` (ver abaixo). Os pesos estão publicados em
https://www.kaggle.com/datasets/erikholanda/ap2-rsna-pneumonia-weights-ablation, com `SHA256SUMS.txt` (cópia em
`results/ap2_ablation/SHA256SUMS.txt`). As predições, métricas e o bootstrap em `results/ap2_ablation/<config>/`
vêm do mesmo processo que salvou os pesos.

## Seção 4: estratégia de ajuste fino

As três variantes pedidas pelo enunciado são todas ajuste fino completo com o aumento `main`:

| Variante | Agendador | Taxa por camada | Grade de LR (AUC-PR de validação, seed 42) | LR escolhida |
| --- | --- | --- | --- | --- |
| `constant` | nenhum (taxa constante) | igual | 1e-4: 0,539 · 3e-5: 0,652 · **1e-5: 0,713** | 1e-5 |
| `cosine` | warmup linear de 1 época + cosseno | igual | 1e-4: 0,616 · 3e-5: 0,708 · **1e-5: 0,725** | 1e-5 |
| `cosine_llrd` (principal) | warmup + cosseno | LLRD 0,75 | 5e-5: 0,728 · **1e-4: 0,731** | 1e-4 |

Sem LLRD, a base da rede recebe a taxa cheia. Com LLRD 0,75 e 13 níveis, o patch embedding recebe 0,75^13 ≈ 1/42
da taxa da cabeça. Por isso a grade das variantes sem LLRD foi deslocada para baixo. A grade começou em
{3e-5, 1e-4}. As duas variantes escolheram 3e-5, que era a borda inferior, então a grade foi estendida a 1e-5,
sempre escolhendo pela validação da seed 42. O teste não participou dessa escolha.

### Resultados (teste, média de 3 sementes, IC 95% bootstrap de pacientes)

| Variante | LR | AUC-ROC | AUC-PR | Acurácia balanceada | DP sementes (AUC) | Melhor época |
| --- | --- | --- | --- | --- | --- | --- |
| `constant` | 1e-5 | 0,884 [0,870–0,895] | 0,714 [0,677–0,744] | 0,797 | 0,001 | 7, 8, 7 |
| `cosine` | 1e-5 | 0,889 [0,875–0,900] | 0,722 [0,686–0,753] | 0,803 | 0,002 | 8, 5, 8 |
| **`cosine_llrd`** | 1e-4 | **0,892 [0,879–0,903]** | **0,729 [0,692–0,759]** | **0,805** | 0,001 | 6, 6, 5 |

Diferenças pareadas (`results/ap2_ablation/paired_differences.csv`):

| Comparação | AUC-ROC [IC 95%] | AUC-PR [IC 95%] |
| --- | --- | --- |
| cosseno − constante (efeito do agendador) | +0,005 [0,003–0,008] | +0,009 [0,002–0,015] |
| cosseno+LLRD − cosseno (efeito do LLRD) | +0,003 [0,001–0,005] | +0,006 [0,002–0,012] |
| cosseno+LLRD − constante | +0,008 [0,005–0,011] | +0,015 [0,008–0,023] |

### Leitura crítica

- **Com a LR ajustada, as três estratégias ficam a menos de 0,01 de AUC umas das outras.** A ordem é a esperada
  (constante < cosseno < cosseno+LLRD), e os IC das diferenças pareadas ficam fora de zero. Mas a variação entre
  reexecuções da mesma configuração chega a 0,005 de AUC (ver "Reprodutibilidade" abaixo). Por isso, só o efeito
  combinado (+0,008) é robusto. Os efeitos isolados do agendador (+0,005) e do LLRD (+0,003) estão no mesmo
  tamanho do ruído de treino. O bootstrap de pacientes não captura esse ruído.
- **O fator dominante é a LR, não a estratégia.** Na mesma estratégia constante, passar de 3e-5 para 1e-5 sobe a
  AUC de 0,841 para 0,884 (+0,042 [0,035–0,050]). Essa diferença é 5 vezes maior que qualquer diferença entre
  estratégias. A primeira versão desta ablação (PR #12) atribuía −0,05 ao agendador e −0,009 ao LLRD, mas os dois
  números eram artefato da LR na borda da grade. A leitura que fica para o artigo: o LLRD e o warmup + cosseno
  tornam o ajuste fino **menos sensível à LR**. Com 1e-4, o cosseno+LLRD funciona, enquanto o cosseno sem LLRD
  fica em 0,616 de AUC-PR de validação e a taxa constante em 0,539. Com a LR certa, o ganho que sobra é pequeno.
- **Ressalvas.** (1) As variantes sem LLRD tiveram 3 LRs testadas, contra 2 da principal. A assimetria favorece
  as variantes, e mesmo assim elas ficam abaixo. (2) 1e-5 continua sendo a borda inferior da grade, e no
  cosseno a validação ainda sobe até a época 8 em duas sementes. Uma LR menor com mais épocas poderia ajudar as
  variantes, mas isso muda o orçamento de treino. (3) Descongelamento gradual e LP-FT não foram testados. O
  enunciado aceita LLRD como a 3ª variante, e o regime "só a cabeça" é o linear probe (AUC 0,858).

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

| Política | AUC-ROC | AUC-PR | Acurácia balanceada | DP sementes (AUC) | Melhor época | Perda final de treino |
| --- | --- | --- | --- | --- | --- | --- |
| `none` | 0,881 [0,867–0,892] | 0,706 [0,669–0,737] | 0,791 | 0,003 | 4, 3, 4 | 0,18 |
| `alt` | 0,891 [0,877–0,902] | 0,729 [0,693–0,761] | 0,802 | 0,001 | 6, 6, 6 | 0,59 |
| **`main`** | **0,892 [0,879–0,903]** | **0,729 [0,692–0,759]** | **0,805** | 0,001 | 6, 6, 5 | 0,58 |

| Comparação | AUC-ROC [IC 95%] | AUC-PR [IC 95%] |
| --- | --- | --- |
| main − none | +0,011 [0,008–0,015] | +0,023 [0,016–0,031] |
| alt − none | +0,010 [0,006–0,014] | +0,024 [0,015–0,033] |
| main − alt | +0,001 [−0,001–0,004] | −0,001 [−0,006–0,005] |

### Leitura crítica

- **Sem aumento, a rede memoriza.** A perda de treino cai a 0,18, e a AUC-PR de validação atinge o pico nas
  épocas 3–4 e depois cai (0,719 → 0,618 na seed 42). O aumento vale cerca de +0,01 de AUC no teste, mesmo com
  o checkpoint escolhido na validação funcionando como early stopping. Sem esse mecanismo, a diferença seria muito
  maior: na época 8, a AUC-PR de validação fica em 0,61–0,64 sem aumento, contra 0,72 com aumento.
- **As duas políticas empatam.** As duas diferenças de `main` − `alt` têm IC que cruza zero. A escolha da `main`
  como principal se sustenta pela justificativa clínica (menos destrutiva), não pelo desempenho.
- **Ressalva:** a LR não foi reajustada por política. Sem aumento, uma LR menor ou menos épocas poderia
  reduzir o sobreajuste.

## Reprodutibilidade entre reexecuções

As variantes de aumento rodaram duas vezes com a mesma configuração e as mesmas sementes. A primeira execução foi
no kernel `ap2-abl-dinov2`, sem pesos, e está em `results/ap2_ablation/execucao1_sem_pesos/`. A segunda é a
que entra nas tabelas. O treino em GPU não é determinístico (fp16, kernels cuDNN):

| Configuração | Execução 1 | Execução 2 | Diferença pareada (1 − 2) |
| --- | --- | --- | --- |
| `none` | 0,885 | 0,881 | +0,005 [0,003–0,007] |
| `alt` | 0,890 | 0,891 | −0,001 [−0,002, −0,000] |

Já com o checkpoint nas épocas finais, como no `alt`, a reexecução muda a AUC em cerca de 0,001. Com o checkpoint
cedo, como no `none` (épocas 2–4, quando a curva de validação ainda oscila), ela chega a 0,005. Diferenças
desse tamanho entre configurações não devem ser lidas como efeito do fator, mesmo com IC de bootstrap fora de zero.
Na seed 42, as rodadas de seleção da LR 1e-5 reproduziram a validação das rodadas finais (constante 0,7129 contra
0,7129; cosseno 0,7247 contra 0,7242).

## Custo computacional (T4, fp16)

| Execução | Treinos | Tempo |
| --- | --- | --- |
| Rodadas finais com pesos (`constant`, `cosine` a 1e-5) | 6 | 3,4 h |
| Rodadas finais com pesos (`none`, `alt`) | 6 | 3,7 h |
| Seleção da LR (grade {3e-5, 1e-4} com 3 sementes a 3e-5, e checagem de 1e-5) | 14 | 8,1 h |
| Execução 1 de `none`/`alt` (sem pesos) | 6 | 3,5 h |

Cada treino leva de 32 a 35 min. Parâmetros treináveis: 85,7 M em todas as configurações (ajuste fino completo).

## Arquivos

- `results/ap2_ablation/<config>/`: rodadas finais (as mesmas dos pesos publicados): `runs.json` (curva por
  época), `metrics_by_seed.csv`, `predictions_test.csv`, `bootstrap_test.csv`
- `results/ap2_ablation/summary.csv`, `paired_differences.csv`, `run_info.json`, `SHA256SUMS.txt`
- `results/ap2_ablation/selecao_lr/`: grade {3e-5, 1e-4} (`*_grade_3e-5_1e-4`, com `grid.json`) e checagens de
  1e-5 (seed 42 e seeds 43/44, em kernels separados; `scripts/combine_seed_runs.py` junta sementes de kernels
  diferentes)
- `results/ap2_ablation/execucao1_sem_pesos/`: 1ª execução de `none` e `alt`, com o `summary.csv` e o
  `paired_differences.csv` do PR #12
- `docs/figures/ap2_augmentation_grid.png` e `scripts/make_augmentation_grid.py`
- `kaggle/ap2-abl-dinov2.py`: modelo dos kernels (o `RUNS` e o `--save-weights` mudam por kernel; ver `kaggle/README.md`)
