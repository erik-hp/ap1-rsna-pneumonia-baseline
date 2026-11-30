# AP2: onde estão os pesos treinados

Todos os pesos são `state_dict` de `rsna_baseline.finetune.FineTuneClassifier`,
um arquivo por semente (`weights_seed{42,43,44}.pt`). Para carregar, use
`rsna_baseline.explain.load_finetuned(<arquitetura>, <arquivo>)`.

| Modelo | Onde (output de kernel Kaggle, usuário `erikholanda`) | Caminho dentro do output |
| --- | --- | --- |
| ResNet50 FT | `ap2-ft-resnet50` | `results_ft_resnet50/resnet50_in1k_ft_cosine_llrd_main/` |
| DINOv2 FT | `ap2-ft-dinov2` | `results_ft_dinov2/dinov2_vitb14_ft_cosine_llrd_main/` |
| XRV-CheXpert FT | **`ap2-xrv-weights-repaired`** | `xrv_weights_repaired/xrv_densenet121_chex_ft_cosine_llrd_main/` |
| Sonda linear (ResNet50 e DINOv2) | `ap2-linear-probe-rsna` | só features `.npy`; a cabeça é refeita com `train_probe` (determinística em semente e weight decay) |

## XRV: não use os pesos de `ap2-ft-xrv-chex-lr2`

Eles foram salvos em fp16, e a `running_var` de `features.norm0` estourou
para `inf` (59, 59 e 62 dos 64 canais nas sementes 42, 43 e 44). Carregados
assim, não reproduzem as predições publicadas: no caso da semente 42, o
Spearman fica em 0,29. Os pesos de `ap2-xrv-weights-repaired` reestimam só
esses canais, com 2.048 imagens de TREINO sob o aumento `main`, e salvam BN em
fp32. O teste nunca é usado no reparo. A conferência contra
`results/ap2_finetune/xrv_densenet121_chex_ft_cosine_llrd_main/predictions_test.csv`
está em `results/ap2_finetune/xrv_weights_repair_report.json`:

| Semente | máx \|dif\| | Spearman | concordância da classe | SHA-256 (prefixo) |
| --- | --- | --- | --- | --- |
| 42 | 0,006 | 0,999998 | 99,93% | 125f55c0 |
| 43 | 0,016 | 0,99998 | 99,84% | 3214ce42 |
| 44 | 0,023 | 0,99997 | 99,79% | a59ea027 |

As métricas do artigo continuam sendo as de `predictions_test.csv`, que foram
calculadas antes do salvamento. Os pesos reparados as reproduzem dentro da
tolerância acima, mas não bit a bit.

A causa foi corrigida em `run_finetune.py` (`compact_state_dict`: BN em
fp32), então novas execuções já salvam pesos utilizáveis.

## Pendência para o artigo

Os outputs de kernel são **privados**. O enunciado pede os pesos "disponibilizados
por link". Falta publicar um link público (por exemplo, um Kaggle Dataset
público criado a partir desses outputs, ou o Hugging Face) e citá-lo no
README e no artigo.
