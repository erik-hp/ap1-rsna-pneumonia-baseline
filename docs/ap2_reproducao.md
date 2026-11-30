# AP2: notebook de reprodução a partir dos pesos

Atende à Seção 7 do enunciado ("um notebook que regenera as tabelas e figuras do
artigo a partir desses pesos, sem retreinar").

- Notebook: `notebooks/ap2_reproducao_pesos.ipynb` (gerado por
  `notebooks/build_ap2_reproducao.py`; edite o gerador, não o `.ipynb`).
- Funções: `src/rsna_baseline/reproduce.py` (testes em `tests/test_reproduce.py`).
- Pesos: https://www.kaggle.com/datasets/erikholanda/ap2-rsna-pneumonia-weights
  (`docs/ap2_pesos.md`).

## Como rodar

No Kaggle: novo notebook, *File → Import Notebook* com o `.ipynb`; *Add Input*
com a competição `rsna-pneumonia-detection-challenge` e o dataset
`erikholanda/ap2-rsna-pneumonia-weights`; GPU T4; Internet ligada; *Run All*.
O notebook clona o repositório (ramo `main`, ou `AP2_REPO_REF`) se não estiver
rodando dentro de uma cópia dele.

Fora do Kaggle, rode de dentro de `notebooks/` com `AP2_DATA_DIR` (pasta com
`stage_2_train_images/` e `stage_2_train_labels.csv`) e `AP2_WEIGHTS_DIR`
(pasta do dataset de pesos).

O kernel `kaggle/ap2-reproduce.py` executa o notebook com `nbconvert` e imprime
o notebook executado e a conferência no log.

## O que é regenerado e o que é lido

| Item | Origem |
| --- | --- |
| Escores de validação e teste, 3 modelos de ajuste fino × 3 sementes | regenerado (inferência dos pesos) |
| Limiar de Youden, métricas, média ± DP, IC 95% por paciente NIH | regenerado |
| Diferenças pareadas entre modelos de ajuste fino | regenerado |
| RF do TP1 e sondas lineares (linhas da tabela e lado "b" das diferenças) | lido de `results/` (exigem treino) |
| Ablações | lido dos `predictions_test.csv` salvos, com métricas e IC recalculados; a configuração principal entra regenerada |
| Grad-CAM: pointing game, energia e IoU nos 1.324 positivos | regenerado (semente 42) |
| Figura de casos (`fig_casos_artigo.png`) | regenerada; a coluna "DINOv2 congelado" vem dos mapas salvos |
| IG e rollout em todos os positivos, cascata de randomização, `fig_pointing.png`, `fig_randomizacao.png` | lido de `results/ap2_explain/` (2,1 h de GPU) |

A reprodução não é bit a bit. Os pesos de ResNet50 e DINOv2 estão em fp16 e os
do XRV têm a BN de `norm0` reestimada, enquanto as predições publicadas vieram
dos modelos em memória (`docs/ap2_pesos.md`). Cada número regenerado é
comparado com o publicado, com as tolerâncias de `reproduce.TOL`: Spearman dos
escores ≥ 0,9999; AUC-ROC e AUC-PR (média e limites do IC) a até 0,002;
métricas de limiar a até 0,02; diferenças pareadas de AUC a até 0,002;
localização a até 0,03; Spearman dos mapas ≥ 0,98. O resumo fica na Seção 8 do
notebook e em `validacao.csv`.

## Resultado da execução de referência

Preenchido após a execução no Kaggle (ver abaixo).
