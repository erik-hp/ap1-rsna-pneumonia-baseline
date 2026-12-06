# Kernels do Kaggle (AP2)

Scripts enviados como kernels privados (GPU T4, Internet ligada, competição rsna-pneumonia-detection-challenge anexada). Cada um clona o repositório num commit fixo, roda um script de `scripts/` e imprime as saídas pequenas (sem pesos) como tar.gz em base64 no log. Os pesos `weights_seed*.pt` ficam em `/kaggle/working` de cada kernel. O Kaggle aceita no máximo 2 sessões de GPU em lote ao mesmo tempo.

## Índice de todos os kernels

Para reproduzir numa conta nova: criar um notebook/script no Kaggle com o conteúdo do arquivo, anexar a competição
`rsna-pneumonia-detection-challenge` (é preciso ter aceitado as regras dela), ligar a Internet e escolher o acelerador
indicado. Onde está `COMMIT = "__COMMIT__"`, troque pelo commit da tabela. Kernels que leem pesos de outros kernels
(`kernelDataSources`) devem anexar os seus próprios outputs ou os datasets públicos de pesos
(`erikholanda/ap2-rsna-pneumonia-weights` e `-ablation`); os scripts procuram `**/<config>/weights_seed<k>.pt`.

| Kernel (arquivo) | Commit | Acelerador e tempo | Script | Saída / uso |
| --- | --- | --- | --- | --- |
| `ap2-linear-probe-rsna` | b046551 | T4, 12 min | `run_linear_probe.py` | `results/ap2_linear_probe/` (sonda congelada, 2 modelos × 3 sementes) |
| `ap2-ft-resnet50` | b046551 | T4, 33 min | `run_finetune.py --models resnet50_in1k --save-weights` | `results/ap2_finetune/resnet50_*` e pesos |
| `ap2-ft-dinov2` | b046551 | T4, 93 min | `run_finetune.py --models dinov2_vitb14 --save-weights` | `results/ap2_finetune/dinov2_*` e pesos |
| `ap2-ft-xrv-chex` | b046551 | T4 | `run_finetune.py --models xrv_densenet121_chex` | 1ª execução do XRV (grade de LR baixa), substituída pela seguinte; ver `docs/ap2_finetune.md` |
| `ap2-ft-xrv-chex-lr2` | 5f215ae | T4, 35 min | idem, grade {3e-4, 1e-3, 3e-3} | `results/ap2_finetune/xrv_*` (métricas do artigo) |
| `ap2-xrv-weights-repaired` | 7386b74 | CPU | `repair_xrv_weights.py` | pesos publicados do XRV (BN de `norm0` reestimada; ver `docs/ap2_pesos.md`) |
| `ap2-abl-dinov2` | 021d2c5 | T4, 8,2 h | `run_finetune.py` (4 variantes, sem pesos) | `results/ap2_ablation/execucao1_sem_pesos/` e seleção de LR |
| `ap2-abl-dinov2-weights-sched` | c42755b | T4, 3,6 h | `run_finetune.py` (constante e cosseno a 1e-5, `--save-weights`) | `results/ap2_ablation/` e dataset `-ablation` |
| `ap2-abl-dinov2-weights-aug` | c42755b | T4, 3,4 h | `run_finetune.py` (aumento `none` e `alt` a 1e-4, `--save-weights`) | idem |
| `ap2-explain` | 74e8a6e | T4, 2,1 h | `run_explain.py` | `results/ap2_explain/` |
| `ap2-explain-xrv` | 1a0854b | T4, 11 min | `run_explain.py` (só XRV) | idem |
| `ap2-explain-igblur` | c54e90e | T4 | `run_explain.py --ig-only --ig-baseline blur` | idem |
| `ap2-ig-convergence` | c54e90e | T4 | `ig_convergence.py` | `results/ap2_explain/ig_convergence/` |
| `ap2-explain-export` | — | CPU | — | só reexporta arquivos grandes de `ap2-explain` pelo log |
| `ap2-infer-shard` (×5) | 3e9ccc6 | CPU, ~3,4 h cada | `infer_scores.py` | cache de escores para o notebook quando não há GPU |
| `ap2-reproduce` | 3e9ccc6 | T4 ~25 min (ou CPU com o cache acima) | executa `notebooks/ap2_reproducao_pesos.ipynb` | `results/ap2_reproducao/` |

Os kernels `ap2-abl-dinov2-export`, `ap2-abl-weights-export` e `ap2-abl-weights-upload`, citados abaixo, só
reexportaram saídas e enviaram os pesos ao dataset público; não fazem parte da reprodução e não estão versionados.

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
