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
| Ablações | regenerado dos pesos para cada variante publicada no dataset (conferido contra a execução salva); as execuções sem pesos são lidas dos `predictions_test.csv`, com métricas e IC recalculados; a configuração principal entra regenerada |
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

Kernel privado `erikholanda/ap2-reproduce` (T4, commit 3276bb3, 12,9 min de
notebook, 30/11/2026). O notebook executado, com todas as saídas, está em
`notebooks/ap2_reproducao_pesos_executado.ipynb`; as tabelas e a conferência,
em `results/ap2_reproducao/`.

| Conferência | Itens | Dentro da tolerância |
| --- | --- | --- |
| SHA-256 dos 9 pesos | 9 | 9 |
| Fidelidade dos escores (Spearman ≥ 0,99997 em todas as sementes) | 9 | 9 |
| Tabela principal, ajuste fino (média e IC das 6 métricas) | 18 | 18 |
| Diferenças pareadas da tabela principal | 44 | 44 |
| Ablação: métricas recalculadas das predições salvas | 24 | 24 |
| Ablação: diferenças pareadas (principal regenerada) | 24 | 24 |
| Grad-CAM: acerto, energia e IoU nos 1.324 positivos, e referências | 13 | 13 |
| Figura de casos: mapas regenerados x salvos | 7 | 7 |

O que isso mostra e o que não mostra:

- AUC-ROC e AUC-PR regeneradas batem com as publicadas na 4ª casa (diferença
  máxima 0,0004, no IC da AUC-PR do XRV). As tabelas de `docs/ap2_finetune.md`
  saem idênticas com 3 casas.
- As métricas de limiar variam até 0,0026 (sensibilidade do ResNet50), porque o
  limiar de Youden recalculado com os pesos fp16 muda na 3ª casa (ex.: XRV
  seed 43, 0,524 contra 0,509). A concordância da classe prevista fica entre
  99,0% e 100%.
- O Grad-CAM e os mapas da figura de casos são reproduzidos praticamente
  exatos (diferença máxima de 3e-7 na localização; Spearman dos mapas 1,000).
- As ablações e as linhas de RF e sondas não são regeneradas dos pesos, só
  recalculadas das predições salvas. Isso confere a aritmética das tabelas, não
  o treino. O mesmo vale para IG e rollout em todos os positivos e para a
  cascata de randomização.
