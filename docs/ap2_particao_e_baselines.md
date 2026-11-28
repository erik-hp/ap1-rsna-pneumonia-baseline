# AP2 — partição fixa e baselines do TP1 retreinados

## Suposição declarada: classificação como tarefa principal

**SUPOSIÇÃO A1 (pendente de confirmação com o grupo/professor):** a tarefa
principal da AP2 é a classificação por imagem (`Target` 0/1). A detecção de
caixas não é avaliada aqui.

Consequência para o caso de avaliação do enunciado (seção 2): o teste oficial
do RSNA não tem rótulos públicos e a submissão tardia no Kaggle pontua mAP de
detecção, não classificação. Por isso usamos o terceiro caso, a **partição por
paciente do treino completo, fixa e publicada**. Se o grupo decidir que a
detecção é a tarefa principal, a submissão tardia passa a ser obrigatória e
este documento precisa ser revisto.

## Partição

- Arquivo versionado: `splits/rsna_patient_split_seed42.csv`
  (colunas `patientId, nih_patient_id, nih_img_id, Target, class, split`).
- SHA-256: `16f9bdd543936f756da0d9f128d8fc9e28b4bfcc90fa575e0a55bf6412cce2fe`.
- Gerado por `scripts/make_patient_split.py` (semente 42):
  `StratifiedGroupKFold(5)` → fold 0 = teste; nos 80% restantes
  `StratifiedGroupKFold(8)` → fold 0 = validação. Estratificação pela classe
  detalhada (`Normal`, `No Lung Opacity / Not Normal`, `Lung Opacity`).

### Vazamento corrigido: o grupo é o paciente do NIH, não o `patientId`

No RSNA, `patientId` é um identificador anônimo **por imagem** (26.684
`patientId` = 26.684 imagens). As imagens vêm do NIH ChestX-ray14, em que um
paciente real tem vários exames de seguimento. O mapeamento oficial da RSNA
([pneumonia-challenge-dataset-mappings_2018.json](https://s3.amazonaws.com/east1.public.rsna.org/AI/2018/pneumonia-challenge-dataset-mappings_2018.json),
`img_id` do NIH no formato `<paciente>_<exame>.png`) mostra que as 26.684
imagens pertencem a **11.452 pacientes reais**; 4.355 deles têm mais de uma
imagem, somando 19.587 imagens.

Agrupar por `patientId` deixaria **3.743 das 5.337 imagens de teste (70%)**
com o mesmo paciente real no treino ou na validação. A partição usa
`nih_patient_id` como grupo, e `check_split` falha se um paciente NIH aparecer
em mais de uma partição.

### Contagens (para o artigo)

| Partição | Pacientes (NIH) | Imagens = exames | Positivos | Prevalência |
| --- | ---: | ---: | ---: | ---: |
| treino | 7.932 | 18.303 | 4.020 | 0,220 |
| validação | 1.168 | 2.744 | 668 | 0,243 |
| teste | 2.352 | 5.637 | 1.324 | 0,235 |
| **total** | **11.452** | **26.684** | **6.012** | 0,225 |

No RSNA cada exame tem uma única imagem (PA ou AP), então imagens = exames.
Arquivos excluídos na extração: **0** (`excluded_files.csv`).

## Features

`scripts/extract_features.py --sampling all --skip-regions`: mesmo
pré-processamento e descritores do TP1 (256 px, percentis 1/99, CLAHE;
HOG/LBP/GLCM sobre a imagem reduzida a 64 px). As features regionais
(175 janelas por imagem, cerca de 4,7 milhões de regiões) não são extraídas no
treino completo.

## Protocolo dos baselines (`scripts/run_holdout_baselines.py`)

- Configurações do TP1: `DummyClassifier(prior)` e **HOG+LBP + Random Forest**
  (maior PR-AUC média no TP1).
- Hiperparâmetros: `GridSearchCV` com `StratifiedGroupKFold(3)` agrupado por
  paciente NIH, **só no treino**, por Average Precision; mesma grade do TP1.
- Limiar: Youden **na validação**. O teste é usado uma única vez por semente.
- Sementes: 42, 43 e 44.
- IC 95%: bootstrap **por paciente NIH** (cluster bootstrap, 2.000
  reamostras, semente 42) da métrica média entre sementes. Os índices de
  reamostragem são os mesmos para todos os modelos, para comparações pareadas.

Resultados: `results/ap2_baselines/` (`summary_test.csv`,
`metrics_per_seed.csv`, `predictions.csv`, `best_params.json`, `manifest.json`).

## Resultados no teste (5.637 imagens, 2.352 pacientes NIH)

Média de 3 sementes ± desvio entre sementes; IC 95% por bootstrap de pacientes.
Limiar de Youden escolhido na validação.

| Modelo | AUC-ROC | AUC-PR | Sensibilidade | Especificidade | F1 | Acurácia balanceada |
| --- | --- | --- | --- | --- | --- | --- |
| Dummy (prior) | 0,500 | 0,235 [0,213–0,256] | 0,000 | 1,000 | 0,000 | 0,500 |
| HOG+LBP + RF | 0,810 ± 0,000 [0,793–0,826] | 0,547 ± 0,001 [0,498–0,593] | 0,743 ± 0,023 [0,704–0,777] | 0,741 ± 0,019 [0,717–0,764] | 0,575 ± 0,001 [0,540–0,603] | 0,742 ± 0,002 [0,725–0,757] |

Hiperparâmetros escolhidos no treino: `n_estimators=400`, `min_samples_leaf=4`,
`max_depth=20` (sementes 42 e 43) ou `None` (semente 44). Os dois primeiros
estão na borda da grade do TP1; mantivemos a grade para o retreino ser fiel ao
TP1.
