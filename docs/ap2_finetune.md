# AP2 — Ajuste fino de ResNet50, DINOv2 e TorchXRayVision DenseNet121 (CheXpert)

Mesma partição (`splits/rsna_patient_split_seed42.csv`, agrupada por paciente
real do NIH), mesma entrada (cache uint8 224px de `dl_data.py`) e mesmo
bootstrap pareado (`holdout.paired_bootstrap`, seed 42, grupo
`nih_patient_id`) dos baselines e do linear probe. Os `bootstrap_test.csv` de
todos os modelos são pareados linha a linha, desde que nenhuma imagem de teste
seja excluída.

## Arquivos

| Arquivo | Função |
| --- | --- |
| `src/rsna_baseline/finetune.py` | modelos, adaptador de entrada, LLRD, agendadores, aumento na GPU, laço de treino |
| `scripts/run_finetune.py` | grade de LR na validação, 3 sementes, teste, bootstrap e resumo |
| `tests/test_finetune.py` | cobertura dos grupos de parâmetros, LLRD, aumento sem flip, pesos proibidos, treino curto |

## Protocolo da configuração principal

| Item | Valor |
| --- | --- |
| Resolução | 224x224 (mesma do probe) |
| Orçamento | 8 épocas, lote 64, todas as imagens de treino (18.303) |
| Otimizador | AdamW, weight decay 0,05 (sem decay em bias/norm/tokens) |
| Estratégia | `cosine_llrd`: warmup linear de 1 época, decaimento cosseno, LLRD 0,75 |
| Grade de LR (taxa da cabeça) | ResNet50 e DenseNet121 {1e-4, 3e-4}; DINOv2 {5e-5, 1e-4} |
| Escolha | LR pela AUC-PR de validação com a semente 42; sementes 43 e 44 reusam a LR |
| Checkpoint | época com melhor AUC-PR de validação |
| Limiar | Youden na validação, no checkpoint escolhido |
| Perda | BCE com `pos_weight = neg/pos` do treino |
| Aumento `main` | rotação ±10°, escala 0,9–1,1, translação ±6%, gama/contraste 0,9–1,1, brilho ±0,1; sem flip |
| Precisão | fp16 misto (T4) |
| Extras | stochastic depth 0,1 só no DINOv2; clip de gradiente 1,0 |

As variantes das ablações já estão no mesmo script:
`--strategy constant|cosine|cosine_llrd` (Seção 4 do enunciado) e
`--aug none|main|alt` (Seção 5).

## Resultados (Kaggle T4, commit b046551, 3 sementes, teste de 2.352 pacientes NIH)

Média das 3 sementes, com IC 95% por bootstrap de pacientes (2.000 reamostragens).
Os arquivos estão em `results/ap2_finetune/`.

| Modelo | Regime | AUC-ROC | AUC-PR | LR | Melhor época | Param. treináveis | Tempo (3 sementes) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HOG+LBP + RF | TP1 retreinado | 0,810 [0,793–0,826] | 0,547 [0,498–0,593] | — | — | — | — |
| ResNet50-IN1k | congelado (wd estendido) | 0,846 [0,831–0,860] | 0,621 [0,580–0,660] | — | — | 2.049 | — |
| DINOv2 ViT-B/14 | congelado (wd estendido) | 0,858 [0,843–0,871] | 0,652 [0,610–0,687] | — | — | 1.537 | — |
| ResNet50-IN1k | ajuste fino | 0,879 [0,864–0,891] | 0,711 [0,671–0,744] | 1e-4 | 3, 3, 3 | 23,5 M | 33 min |
| XRV DenseNet121-CheXpert | ajuste fino | 0,872 [0,857–0,885] | 0,684 [0,643–0,719] | 3e-3 | 7, 6, 8 | 6,9 M | 35 min |
| **DINOv2 ViT-B/14** | **ajuste fino** | **0,892 [0,879–0,903]** | **0,729 [0,692–0,759]** | 1e-4 | 6, 6, 5 | 85,7 M | 93 min |

O desvio entre sementes é de no máximo 0,002 de AUC. A incerteza relevante é
a do bootstrap.

Diferenças pareadas (`scripts/paired_differences.py`, mesmas reamostragens),
em AUC-ROC:

| Comparação | Diferença [IC 95%] |
| --- | --- |
| DINOv2 congelado − ResNet50 congelado | +0,013 [0,006–0,019] |
| DINOv2 ajuste fino − DINOv2 congelado | +0,034 [0,026–0,042] |
| ResNet50 ajuste fino − ResNet50 congelado | +0,033 [0,025–0,042] |
| DINOv2 ajuste fino − ResNet50 ajuste fino (ViT vs CNN) | +0,013 [0,008–0,018] |
| DINOv2 ajuste fino − XRV ajuste fino (geral vs médico) | +0,020 [0,013–0,027] |
| ResNet50 ajuste fino − XRV ajuste fino | +0,007 [0,001–0,013] |
| DINOv2 ajuste fino − RF | +0,082 [0,070–0,094] |

### Leitura crítica

- **Probe com grade estendida** (`results/ap2_linear_probe/`): o weight decay escolhido agora fica dentro da grade (3,0 no DINOv2 nas 3 sementes; 3,0, 0,3 e 0,1 no ResNet50), e as AUCs mudam no máximo +0,002 em relação à 1ª execução. A borda não escondia ganho. No ResNet50 a escolha oscila entre sementes, sinal de que a curva de validação é plana.

- O ajuste fino ajuda as duas famílias na mesma medida (cerca de +0,033). A vantagem do DINOv2 sobre o ResNet50 é pequena (+0,013), mas o IC fica fora de zero, tanto no regime congelado quanto no ajuste fino.
- **ResNet50 sobreajusta:** a melhor época foi a 3 nas 3 sementes, e a AUC-PR de validação cai depois dela. A LR escolhida (1e-4) é o limite inferior da grade.
- **XRV, 2ª execução:** a grade de 1e-4/3e-4 deixava o XRV subajustado (perda final de treino ~0,67; AUC 0,868). O XRV foi refeito com a grade {3e-4, 1e-3, 3e-3}, com escolha na validação e as mesmas sementes. A LR escolhida foi 3e-3: AUC 0,872, AUC-PR 0,684, perda final ~0,59. Ela ainda é o limite superior da grade, mas o ganho na validação encolhe (AUC-PR 0,652 → 0,673 → 0,683). O XRV segue abaixo do ResNet50 (−0,007 [−0,013 a −0,001], diferença pequena) e do DINOv2 (−0,020). Para o artigo: com este orçamento, o pré-treino médico não supera o geral. O XRV precisa de LR cerca de 10x maior que as redes ImageNet, provavelmente por ser uma DenseNet menor treinada com outra normalização. A 1ª execução está no histórico do git (commit ceb459a).
- No DINOv2, as duas LRs da grade empatam na validação (0,731 contra 0,728), então a escolha aí é ruído.

## Suposições a defender no artigo

- **F3 Modelo médico.** `densenet121-res224-chex` do TorchXRayVision 1.5.7, treinado só no CheXpert (Stanford). Os pesos `-all`, `-nih`, `-rsna` e o RAD-DINO foram descartados porque incluem o NIH ChestX-ray14, de onde vêm as imagens do RSNA. Os de MIMIC (`-mimic_ch`, `-mimic_nb`) e PadChest (`-pc`) não incluem o NIH (ver a docstring de `torchxrayvision.models`); também não foram usados, porque o modelo médico foi fixado no CheXpert antes de qualquer avaliação. O código recusa todos eles e diz o motivo. Ponto fraco: não verificamos sobreposição de pacientes entre CheXpert e NIH, só a origem institucional.
- **F2 Entrada do XRV.** O XRV espera [-1024, 1024] e 1 canal. Usamos a imagem já normalizada por percentis 1/99 e aplicamos `x*2048-1024`. O XRV original escala os 8 bits brutos, sem percentis. A diferença é pequena, mas existe.
- **F10 Grade de LR pequena (2 valores).** É a forma barata de escolher a taxa só na validação. Uma grade de 2 pontos pode cair na borda, como aconteceu no weight decay do probe; `grid.json` registra a curva por época para checar isso.
- **8 épocas.** Escolha de orçamento, não de convergência. Se a melhor época for a última na maioria das execuções, o orçamento é curto e isso precisa ser dito.
- **Seleção por AUC-PR de validação em todas as épocas.** É early stopping implícito na validação. É legítimo, mas a AUC-PR de validação fica otimista; só o teste é reportado.

## Como rodar no Kaggle (GPU T4, Internet ligada)

```bash
pip install timm==1.0.31
pip install --no-deps torchxrayvision==1.5.7
pip install --no-deps -e .
python scripts/run_finetune.py --data-dir /kaggle/input/rsna-pneumonia-detection-challenge \
  --split splits/rsna_patient_split_seed42.csv --out /kaggle/working/results_finetune \
  --models resnet50_in1k --save-weights
```

O cache inteiro (1,3 GB) vai para a GPU e o aumento é feito na GPU, então os
4 vCPUs do Kaggle não limitam o treino. O Kaggle aceita no máximo 2 sessões de
GPU em lote ao mesmo tempo, por isso há um kernel por modelo.
