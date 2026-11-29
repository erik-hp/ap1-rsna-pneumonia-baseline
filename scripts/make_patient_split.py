"""Gera e publica a partição fixa por paciente do treino oficial completo.

Uso (Kaggle):
  python scripts/make_patient_split.py \
    --data-dir /kaggle/input/rsna-pneumonia-detection-challenge \
    --mapping pneumonia-challenge-dataset-mappings_2018.json \
    --out splits/rsna_patient_split_seed42.csv
O CSV gerado deve ser versionado no repositório: é a partição "fixa e publicada".
"""
import argparse
from pathlib import Path

from rsna_baseline.splits import make_patient_split, patient_table, split_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="splits/rsna_patient_split_seed42.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--mapping",
        required=True,
        help="pneumonia-challenge-dataset-mappings_2018.json da RSNA (ver rsna_baseline.splits.MAPPING_URL).",
    )
    args = ap.parse_args()

    d = Path(args.data_dir)
    pat = patient_table(d / "stage_2_train_labels.csv", d / "stage_2_detailed_class_info.csv", args.mapping)
    split = make_patient_split(pat, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(out, index=False)
    print(split_summary(split).to_string(index=False))
    print(split.groupby(["split", "class"]).size().unstack())


if __name__ == "__main__":
    main()
