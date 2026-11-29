# Kernels do Kaggle (AP2)

Scripts enviados como kernels privados (GPU T4, Internet ligada, competição rsna-pneumonia-detection-challenge anexada). Cada um clona o repositório num commit fixo, roda um script de `scripts/` e imprime as saídas pequenas (sem pesos) como tar.gz em base64 no log. Os pesos `weights_seed*.pt` ficam em `/kaggle/working` de cada kernel. O Kaggle aceita no máximo 2 sessões de GPU em lote ao mesmo tempo.
