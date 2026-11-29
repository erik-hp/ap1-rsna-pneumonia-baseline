# AP2 — Linear probe (extrator congelado) ResNet50 e DINOv2

Testado em CPU com 33 testes e uma execução ponta a ponta com DICOMs sintéticos
(`--no-pretrained`). Os pesos reais ainda não rodaram aqui: a primeira execução
real é no Kaggle. A partição vem de `splits/rsna_patient_split_seed42.csv`,
descrita em `docs/ap2_particao_e_baselines.md`.

## Arquivos

| Arquivo | Função |
| --- | --- |
| `src/rsna_baseline/dl_data.py` | DICOM -> cache uint8 224px -> tensor 3 canais normalizado |
| `src/rsna_baseline/linear_probe.py` | backbones congelados, extração, cabeça linear, limiar, bootstrap |
| `scripts/run_linear_probe.py` | roda tudo no Kaggle e grava métricas, predições e custos |
| `tests/test_linear_probe.py` | testes do split publicado, dataset (sem flip), shapes, probe e cluster bootstrap |

## Suposições (S1 a S10), todas revisáveis

- **S1/S2** Partição: ver `docs/ap2_particao_e_baselines.md` (grupo = paciente real do NIH).
- **S3** Sem CLAHE e sem o pré-processamento do TP1: só inversão MONOCHROME1, percentis 1/99 para [0,1] e depois média/desvio do pré-treino (ImageNet nos dois modelos, lido do timm).
- **S4** 1 para 3 canais por replicação.
- **S5** Resize direto 1024 para 224 (interpolação de área), feito uma vez num cache `.npy` de cerca de 1,3 GB.
- Sem flip horizontal. No probe não há nenhum aumento, porque as features são extraídas uma vez só.
- **S6** ResNet50 = `resnet50.tv_in1k` (supervisionado, ImageNet-1k), GAP 2048-d.
- **S7** DINOv2 = `vit_base_patch14_dinov2.lvd142m` com `img_size=224`. O timm interpola as posições de 37x37 para 16x16. Feature = [CLS; média dos patches], 1536-d.
- **S8** Cabeça linear em PyTorch (AdamW), e não `LogisticRegression`. Ver o ponto fraco abaixo.
- **S9** BCE com `pos_weight = neg/pos`, o análogo do `class_weight` do TP1.
- **S10** Weight decay em {0, 1e-4, 1e-3, 1e-2, 1e-1} escolhido na validação por AUC-PR (o critério do TP1), com early stopping na validação e limiar de Youden na validação. O teste só é usado na avaliação final.

## Pontos fracos que vocês vão ouvir na banca

1. **Três sementes num probe congelado quase não medem nada.** O extrator é determinístico e o problema é convexo. A semente só muda a inicialização e a ordem dos minibatches, então o desvio entre sementes sai perto de zero por construção. Isso cumpre a regra, mas o artigo precisa dizer isso, e a incerteza real vem do IC por bootstrap de pacientes NIH (2000 reamostras). O IC usa o mesmo estimador e a mesma semente dos baselines (`holdout.paired_bootstrap`): média das métricas por semente, com limiar de cada semente, e as mesmas reamostragens de pacientes, desde que nenhuma imagem de teste seja excluída. Assim todas as métricas da tabela principal têm IC e os `bootstrap_test.csv` de modelos diferentes ficam pareados.
2. **224px no RSNA.** Opacidades pequenas podem sumir. No DINOv2 o patch de 14px a 224 vira cerca de 64px na imagem original. A resolução nativa do DINOv2 é 518, então a 224 ele roda fora da resolução de pré-treino.
3. **Split e bootstrap por paciente real do NIH (atualizado).** O mapeamento oficial RSNA para NIH mostra 11.452 pacientes reais nas 26.684 imagens. Agrupando por patientId, 3.743 das imagens de teste tinham o mesmo paciente em treino ou validação. A versão oficial do split agora agrupa por `nih_patient_id` (ver `docs/ap2_particao_e_baselines.md`). Contagens: treino 7.932 pacientes / 18.303 imagens, val 1.168 / 2.744, teste 2.352 / 5.637. O probe usa `nih_patient_id` quando a coluna existe, tanto no cluster bootstrap do IC quanto na coluna `group` das predições salvas, e avisa quando ela falta.
4. **DeLong ainda não existe.** O bootstrap pareado já sai em `bootstrap_test.csv` (por backbone) e `results/ap2_baselines/bootstrap_test_*.csv`, com as mesmas reamostragens; falta só o script que subtrai as colunas e reporta o IC da diferença.
5. **Pesos via HF Hub**: o notebook do Kaggle precisa de Internet ligada.

## Como rodar no Kaggle (GPU T4/P100, Internet ligada)

```bash
pip install timm==1.0.31  # não reinstale o torch do Kaggle (CUDA já casada)
pip install -e .
python scripts/run_linear_probe.py --data-dir /kaggle/input/rsna-pneumonia-detection-challenge \
  --split splits/rsna_patient_split_seed42.csv --out /kaggle/working/results_linear_probe
```

Estimativa sem medição: cache de 26.684 DICOMs em poucos minutos e extração de
1 a 3 min por modelo em fp16. O probe roda em segundos.
