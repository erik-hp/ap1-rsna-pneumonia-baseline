"""Só a inferência (val + teste) dos pesos publicados, dividida em fatias.

Gera <out>/score_cache/<sha256 dos pesos>.npz no formato de
`reproduce.cached_scores`, para o notebook de reprodução ler quando a
inferência não cabe numa sessão (por exemplo, CPU sem cota de GPU). Mesmo
cache de imagens, mesma ordem (val e depois teste, por patientId) e mesma
rotina de inferência do notebook.

  python scripts/infer_scores.py --data-dir <dir RSNA> --split splits/rsna_patient_split_seed42.csv \
    --weights-root /kaggle/input --shard 0 --n-shards 5 --out /kaggle/working
"""
import argparse
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rsna_baseline import reproduce as R
from rsna_baseline.dl_data import build_image_cache
from rsna_baseline.explain import load_finetuned, nonfinite_bn
from rsna_baseline.finetune import MODELS
from rsna_baseline.splits import check_split


def shards(paths, n):
    """Divisão determinística por custo (ViT = 4, CNN = 1), maior primeiro."""
    cost = {p: 4 if "dinov2" in Path(p).parent.name else 1 for p in paths}
    out = [[] for _ in range(n)]
    load = [0] * n
    for p in sorted(paths, key=lambda q: (-cost[q], q)):
        i = int(np.argmin(load))
        out[i].append(p)
        load[i] += cost[p]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--weights-root", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/kaggle/tmp/ap2_cache/rsna_valtest_224_uint8.npy")
    a = ap.parse_args()

    paths = sorted(glob.glob(str(Path(a.weights_root) / "**" / "weights_seed*.pt"), recursive=True))
    mine = shards(paths, a.n_shards)[a.shard]
    print(f"fatia {a.shard}/{a.n_shards}: {len(mine)} de {len(paths)} arquivos", flush=True)
    split = pd.read_csv(a.split, dtype={"patientId": str, "nih_patient_id": str})
    check_split(split)
    split = split.sort_values("patientId").reset_index(drop=True)
    ids = split[split.split == "val"].patientId.tolist() + split[split.split == "test"].patientId.tolist()
    n_va = int((split.split == "val").sum())
    imgs, fails = build_image_cache(ids, Path(a.data_dir) / "stage_2_train_images", a.cache, 224, n_jobs=-1)
    assert len(fails) == 0, fails
    images = torch.from_numpy(np.array(imgs))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    images = images.to(dev)
    ids_hash = R.ids_digest(ids)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for p in mine:
        arch = next(k for k in MODELS if Path(p).parent.name.startswith(k))
        t = time.time()

        def compute():
            m = load_finetuned(arch, p, dev)
            assert not nonfinite_bn(m), p
            return R.predict_uint8(m, images[:n_va]), R.predict_uint8(m, images[n_va:])

        R.cached_scores(p, compute, (), Path(a.out) / "score_cache", ids_hash)
        print(f"{p}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
