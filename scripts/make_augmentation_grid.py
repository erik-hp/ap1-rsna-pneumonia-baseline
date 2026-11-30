"""Grade visual de exemplos aumentados (Seção 5 do enunciado).

Usa o mesmo cache uint8 224px e a mesma função `gpu_augment` do treino, então
a figura mostra exatamente o que a rede vê. Os exemplos são escolhidos por uma
regra fixa (os primeiros k pacientes de treino de cada classe na ordem de
patientId), não por aparência.

Uso:
  python scripts/make_augmentation_grid.py --cache <rsna_224_uint8.npy> \
    --split splits/rsna_patient_split_seed42.csv --out docs/figures/ap2_augmentation_grid.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rsna_baseline.finetune import gpu_augment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--n-aug", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cache = Path(args.cache)
    ids = cache.with_suffix(".ids.txt").read_text().split()
    pos = {p: i for i, p in enumerate(ids)}
    images = np.load(cache, mmap_mode="r")
    split = pd.read_csv(args.split, dtype={"patientId": str}).sort_values("patientId")
    tr = split[split["split"] == "train"]
    chosen = pd.concat([tr[tr["Target"] == t].head(args.per_class) for t in (1, 0)])

    gen = torch.Generator().manual_seed(args.seed)
    cols = ["original"] + [f"main #{k + 1}" for k in range(args.n_aug)] + [f"alt #{k + 1}" for k in range(args.n_aug)]
    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(1.9 * len(cols), 1.9 * len(chosen)))
    for r, (_, row) in enumerate(chosen.iterrows()):
        x = torch.from_numpy(np.array(images[pos[row["patientId"]]])).float().div(255)[None, None]
        tiles = [x]
        for policy in ("main", "alt"):
            tiles += [gpu_augment(x, policy, gen) for _ in range(args.n_aug)]
        for c, t in enumerate(tiles):
            ax = axes[r, c]
            ax.imshow(t[0, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(f"Target={row['Target']}\n{row['class'][:18]}", fontsize=7)
    fig.suptitle("Aumento de dados no treino (sem espelhamento): política principal e alternativa", fontsize=10)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print("salvo", args.out, "pacientes:", ",".join(chosen["patientId"]))


if __name__ == "__main__":
    main()
