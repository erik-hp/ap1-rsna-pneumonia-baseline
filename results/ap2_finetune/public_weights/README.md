# AP2 RSNA Pneumonia: pesos treinados

Pesos dos classificadores de pneumonia (imagem inteira, saída binária) do
trabalho AP2, treinados no RSNA Pneumonia Detection Challenge com o split
agrupado por paciente NIH `splits/rsna_patient_split_seed42.csv`.

Código, métricas e predições: https://github.com/erik-hp/ap1-rsna-pneumonia-baseline
(ver `docs/ap2_pesos.md`).

| Pasta | Modelo | Sementes |
| --- | --- | --- |
| `resnet50_in1k_ft_cosine_llrd_main/` | ResNet50 (ImageNet-1k), ajuste fino completo | 42, 43, 44 |
| `dinov2_vitb14_ft_cosine_llrd_main/` | DINOv2 ViT-B/14, ajuste fino completo | 42, 43, 44 |
| `xrv_densenet121_chex_ft_cosine_llrd_main/` | TorchXRayVision DenseNet121-CheXpert, ajuste fino completo (BN reparada, ver abaixo) | 42, 43, 44 |

Cada arquivo é o `state_dict` de `rsna_baseline.finetune.FineTuneClassifier`
(pesos em fp16, estatísticas de BN em fp32). Para carregar:

```python
from rsna_baseline.explain import load_finetuned
model = load_finetuned("dinov2_vitb14", "dinov2_vitb14_ft_cosine_llrd_main/weights_seed42.pt", "cuda")
# arquiteturas: "resnet50_in1k", "dinov2_vitb14", "xrv_densenet121_chex"
```

Entrada: radiografia em tons de cinza 224x224, valores em [0, 1], tensor
(N, 1, 224, 224). A normalização de cada backbone é feita dentro do modelo.
Saída: logit; use `sigmoid`. Os limiares por semente estão em
`results/ap2_finetune/<config>/metrics_by_seed.csv` no repositório.

**XRV.** Os pesos originais foram salvos em fp16 e a `running_var` de
`features.norm0` estourou para `inf`. Aqui, só os canais afetados foram
reestimados com 2.048 imagens de treino (nenhuma de teste). Os pesos
reproduzem as predições publicadas com Spearman >= 0,99997 e concordância da
classe >= 99,79% (`results/ap2_finetune/xrv_weights_repair_report.json`).

**Sonda linear (DINOv2/ResNet50 congelados).** Não há pesos aqui: a cabeça
logística é refeita a partir das features com `train_probe` no repositório.

Integridade: `sha256sum -c SHA256SUMS.txt`.

Uso: pesquisa e ensino, não comercial, sem uso clínico. Os termos dos dados
RSNA/NIH continuam valendo.
