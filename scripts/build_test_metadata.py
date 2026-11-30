"""Metadados das 5.637 imagens de teste para a análise por subgrupo (sem pixels).

Junta, por patientId: grupo (paciente NIH) e classe do RSNA (das predições
salvas), incidência, sexo e idade (cabeçalho DICOM, via image_manifest.csv do
TP1) e número de caixas e área da união das caixas (stage_2_train_labels.csv).
Os tercis de área são calculados nos positivos do TESTE.

  python scripts/build_test_metadata.py --manifest image_manifest.csv \
      --labels stage_2_train_labels.csv --out results/ap2_stats/test_metadata.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from rsna_baseline.stats import age_band, box_features

ROOT = Path(__file__).resolve().parents[1]
REF = str(ROOT) + "/results/ap2_finetune/dinov2_vitb14_ft_cosine_llrd_main/predictions_test.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = pd.read_csv(REF)
    ref = ref[ref.seed == 42][["patientId", "group", "class", "y_true"]]
    man = pd.read_csv(a.manifest, usecols=["patientId", "ViewPosition", "PatientSex", "PatientAge"])
    man = man.rename(columns={"ViewPosition": "view", "PatientSex": "sex", "PatientAge": "age"})
    box = box_features(pd.read_csv(a.labels))
    meta = ref.merge(man, on="patientId", how="left", validate="1:1").merge(box, on="patientId", how="left")
    assert meta.view.notna().all() and len(meta) == 5637
    assert (meta.n_boxes.notna() == (meta.y_true == 1)).all(), "caixas devem existir só nos positivos"
    meta["age_band"] = age_band(meta.age).to_numpy()
    pos = meta.y_true == 1
    meta.loc[pos, "n_boxes_cat"] = meta.loc[pos, "n_boxes"].map(lambda k: "1" if k == 1 else ">=2")
    meta.loc[pos, "box_area_cat"] = pd.qcut(meta.loc[pos, "box_area_frac"], 3,
                                            labels=["T1 pequena", "T2 media", "T3 grande"]).astype(str)
    q = meta.loc[pos, "box_area_frac"].quantile([1 / 3, 2 / 3]).round(4).tolist()
    print(f"tercis de área (fração da imagem): {q}; idades inválidas: {meta.age_band.isna().sum()}")
    meta.to_csv(a.out, index=False)
    print(meta.drop(columns=["patientId", "group"]).describe(include="all").T.iloc[:, :4])


if __name__ == "__main__":
    main()
