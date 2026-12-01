# Kernels do Kaggle (AP2)

Scripts enviados como kernels privados (GPU T4, Internet ligada, competição rsna-pneumonia-detection-challenge anexada). Cada um clona o repositório num commit fixo, roda um script de `scripts/` e imprime as saídas pequenas (sem pesos) como tar.gz em base64 no log. Os pesos `weights_seed*.pt` ficam em `/kaggle/working` de cada kernel. O Kaggle aceita no máximo 2 sessões de GPU em lote ao mesmo tempo.

## Explicabilidade (AP2, Seção 6)

| Kernel | Commit | O que faz |
| --- | --- | --- |
| `ap2-explain` | 74e8a6e | `run_explain.py` completo (Grad-CAM, IG base preta, rollout, randomização, bordas) nos 4 modelos, 2,1 h |
| `ap2-explain-xrv` | 1a0854b | só o XRV, com os canais de BN não finitos reestimados no treino (X13), 11 min |
| `ap2-ig-convergence` | c54e90e | `ig_convergence.py`: 32 a 512 passos, base preta x borrada, 16 positivos |
| `ap2-explain-igblur` | c54e90e | `run_explain.py --ig-only --ig-baseline blur` nos 4 modelos |
| `ap2-explain-export` | — | só CPU; reexporta arquivos de `ap2-explain` em pedaços com SHA-256, porque o log da API devolve só os ~5 MB finais |
| `ap2-xrv-weights-repaired` | 7386b74 | só CPU; `repair_xrv_weights.py`: repara a BN das 3 sementes do XRV, confere contra `predictions_test.csv` e salva os pesos corrigidos (ver `docs/ap2_pesos.md`) |

Os kernels de explicabilidade anexam como dados (`kernelDataSources`) as saídas de `ap2-ft-resnet50`, `ap2-ft-dinov2`, `ap2-ft-xrv-chex-lr2` e `ap2-linear-probe-rsna`, e leem de lá os `weights_seed42.pt` e as features do probe. Nada é retreinado. As três execuções são juntadas por `scripts/merge_explain.py` em `results/ap2_explain/`.

## Ablações (AP2, Seções 4 e 5)

Ablações do DINOv2 (`ap2-abl-dinov2.py`): uma sessão sequencial (8,2 h). O log do Kaggle guarda só o final, então os
blocos base64 das primeiras configurações se perderam. As saídas foram exportadas por um kernel CPU
(`ap2-abl-dinov2-export`) que anexa o kernel como dados e imprime um tar.xz por arquivo grande. A checagem da LR
1e-5 usa o mesmo script com `RUNS = [("cosine"|"constant", "main", "1e-5")]` e `--seeds 42` (ou `43,44`).

## Reprodução a partir dos pesos (AP2, Seção 7)

`ap2-reproduce.py` (versão 4, commit 3e9ccc6, CPU, com os outputs de `ap2-infer-shard0..4` anexados como cache de escores; versão 1, commit 3276bb3, em GPU): executa `notebooks/ap2_reproducao_pesos.ipynb` com `nbconvert`, anexando a
competição e o dataset público `erikholanda/ap2-rsna-pneumonia-weights`; imprime a conferência e o notebook
executado (tar.xz em base64) no log. 13 min numa T4. Ver `docs/ap2_reproducao.md`.

Rodadas finais da ablação, com pesos (`ap2-abl-dinov2-weights-sched.py` e `-aug.py`, commit c42755b): constante e
cosseno a 1e-5; `none` e `alt` a 1e-4; 3 sementes; `--save-weights`. As saídas e os hashes foram exportados por
`ap2-abl-weights-export` (CPU), e os 12 `.pt` foram enviados ao dataset público
`erikholanda/ap2-rsna-pneumonia-weights-ablation` por `ap2-abl-weights-upload`, pelo mesmo caminho de blobs do
dataset principal.

`ap2-infer-shard.py` (`ap2-infer-shard0` a `ap2-infer-shard4`, commit 3e9ccc6, CPU, ~3,4 h cada em paralelo): só a
inferência de val + teste dos 21 arquivos de pesos, dividida em 5 fatias por `scripts/infer_scores.py`, gravando
`score_cache/<sha256>.npz`. Usado quando não há cota de GPU.
