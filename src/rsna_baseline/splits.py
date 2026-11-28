"""Partição fixa por paciente sobre o treino oficial completo (AP2).

O TP1 não tinha partição fixa: usava CV aninhado (StratifiedGroupKFold, seed 42)
sobre uma amostra de 500 pacientes. A AP2 exige o treino completo e, na falta de
rótulos do teste oficial, "uma partição por paciente do treino completo, fixa e
publicada". Este módulo gera essa partição com o mesmo mecanismo e a mesma
semente do TP1, para que todos os modelos (incluindo os baselines do TP1
retreinados) sejam avaliados nos mesmos pacientes.

SUPOSIÇÃO S1: proporção 70/10/20 (treino/validação/teste), obtida com
StratifiedGroupKFold(5) -> fold 0 = teste; nos 80% restantes,
StratifiedGroupKFold(8) -> fold 0 = validação (10% do total).
CORREÇÃO DE VAZAMENTO: no RSNA o patientId é um ID anônimo por imagem
(26.684 patientIds = 26.684 imagens). As imagens vêm do NIH ChestX-ray14, em
que um paciente real tem vários exames de seguimento. Usando o mapeamento
oficial da RSNA (pneumonia-challenge-dataset-mappings_2018.json, img_id NIH
"<paciente>_<exame>.png"), as 26.684 imagens pertencem a 11.452 pacientes
reais. Agrupar por patientId deixaria ~70% das imagens de teste com o mesmo
paciente no treino/validação. Por isso o grupo é o paciente do NIH.

SUPOSIÇÃO S2: estratificação pela classe detalhada (Normal, No Lung Opacity /
Not Normal, Lung Opacity) quando o CSV detalhado estiver disponível; isso
preserva a prevalência de Target e equilibra o subgrupo usado na análise
estratificada.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SPLIT_SEED = 42
SPLIT_COLUMNS = ["patientId", "nih_patient_id", "nih_img_id", "Target", "class", "split"]
MAPPING_URL = (
    "https://s3.amazonaws.com/east1.public.rsna.org/AI/2018/"
    "pneumonia-challenge-dataset-mappings_2018.json"
)


def load_nih_mapping(mapping_json: str | Path) -> pd.DataFrame:
    """patientId do RSNA -> paciente e imagem originais do NIH."""
    m = pd.read_json(mapping_json)
    out = pd.DataFrame({
        "patientId": m["subset_img_id"],
        "nih_img_id": m["img_id"],
        "nih_patient_id": m["img_id"].str.split("_").str[0],
    })
    if out["patientId"].duplicated().any():
        raise ValueError("Mapeamento com patientId duplicado.")
    return out


def patient_table(
    labels_csv: str | Path,
    detailed_csv: str | Path | None = None,
    mapping_json: str | Path | None = None,
) -> pd.DataFrame:
    """Uma linha por imagem (patientId). O CSV de rótulos tem uma linha por caixa.

    Sem `mapping_json`, o grupo cai para o próprio patientId (só para testes:
    no RSNA real isso vaza pacientes entre partições).
    """
    labels = pd.read_csv(labels_csv)
    pat = labels.groupby("patientId", as_index=False)["Target"].max()
    if detailed_csv is not None and Path(detailed_csv).exists():
        detail = pd.read_csv(detailed_csv).drop_duplicates("patientId")
        pat = pat.merge(detail[["patientId", "class"]], on="patientId", how="left")
        if pat["class"].isna().any():
            raise ValueError("Pacientes sem classe detalhada.")
    else:
        pat["class"] = pat["Target"].map({0: "neg", 1: "Lung Opacity"})
    if mapping_json is not None:
        pat = pat.merge(load_nih_mapping(mapping_json), on="patientId", how="left")
        if pat["nih_patient_id"].isna().any():
            raise ValueError("Imagens sem mapeamento para o NIH.")
    else:
        pat["nih_img_id"] = ""
        pat["nih_patient_id"] = pat["patientId"]
    return pat.sort_values("patientId").reset_index(drop=True)


def make_patient_split(pat: pd.DataFrame, seed: int = SPLIT_SEED) -> pd.DataFrame:
    pat = pat.sort_values("patientId").reset_index(drop=True).copy()
    strat = pat["class"].astype(str)
    groups = pat["nih_patient_id"] if "nih_patient_id" in pat else pat["patientId"]

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(outer.split(pat, strat, groups))

    dev = pat.iloc[dev_idx]
    inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed + 1)
    tr_rel, va_rel = next(inner.split(dev, strat.iloc[dev_idx], groups.iloc[dev_idx]))

    split = np.empty(len(pat), dtype=object)
    split[test_idx] = "test"
    split[dev_idx[tr_rel]] = "train"
    split[dev_idx[va_rel]] = "val"
    pat["split"] = split
    check_split(pat)
    if "nih_patient_id" not in pat:
        pat["nih_patient_id"], pat["nih_img_id"] = pat["patientId"], ""
    return pat[SPLIT_COLUMNS]


def check_split(split: pd.DataFrame) -> None:
    if split["split"].isna().any():
        raise ValueError("Pacientes sem partição.")
    key = "nih_patient_id" if "nih_patient_id" in split else "patientId"
    seen: dict[str, set] = {s: set(g[key]) for s, g in split.groupby("split")}
    names = list(seen)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = seen[a] & seen[b]
            if inter:
                raise RuntimeError(f"Vazamento {a}/{b}: {sorted(inter)[:5]}")
    for name, frame in split.groupby("split"):
        if frame["Target"].nunique() < 2:
            raise ValueError(f"Partição {name} sem as duas classes.")


def split_summary(split: pd.DataFrame) -> pd.DataFrame:
    return (
        split.groupby("split")
        .agg(
            patients=("nih_patient_id", "nunique"),
            images=("patientId", "nunique"),
            positives=("Target", "sum"),
            prevalence=("Target", "mean"),
        )
        .reset_index()
    )
