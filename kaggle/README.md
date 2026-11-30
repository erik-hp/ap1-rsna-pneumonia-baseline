# Kernels do Kaggle (AP2)

Scripts enviados como kernels privados (GPU T4, Internet ligada, competição rsna-pneumonia-detection-challenge anexada). Cada um clona o repositório num commit fixo, roda um script de `scripts/` e imprime as saídas pequenas (sem pesos) como tar.gz em base64 no log. Os pesos `weights_seed*.pt` ficam em `/kaggle/working` de cada kernel. O Kaggle aceita no máximo 2 sessões de GPU em lote ao mesmo tempo.

Ablações do DINOv2 (`ap2-abl-dinov2.py`): uma sessão sequencial (8,2 h). O log do Kaggle guarda só o final, então os
blocos base64 das primeiras configurações se perderam. As saídas foram exportadas por um kernel CPU
(`ap2-abl-dinov2-export`) que anexa o kernel como dados e imprime um tar.xz por arquivo grande. A checagem da LR
1e-5 usa o mesmo script com `RUNS = [("cosine"|"constant", "main", "1e-5")]` e `--seeds 42` (ou `43,44`).
