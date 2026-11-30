"""Convergência do Integrated Gradients (diagnóstico da decisão X4).

Na rodada principal, com 32 passos, o erro relativo de completude ficou abaixo
de 10% em 79% (ResNet) e 95% (XRV) das imagens, mas só em 6% (DINOv2 FT) e 2%
(DINOv2 congelado). Este script mede, num subconjunto fixo de positivos do
teste, como o erro e o mapa mudam com o número de passos e com a linha de base
(preta x radiografia borrada), para escolher o número de passos do ViT com
evidência, e não por gosto.

  python scripts/ig_convergence.py --data-dir ... --split ... --weights-root ... --probe-root ... --out ...
Saída: <out>/ig_convergence.csv (modelo, base, passos, imagem, erro, Spearman
com o mapa de mais passos, acerto do pointing game) e o resumo impresso.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from run_explain import FT_CONFIGS, PROBE, find_one  # noqa: E402

from rsna_baseline import explain as X  # noqa: E402
from rsna_baseline.dl_data import build_image_cache  # noqa: E402
from rsna_baseline.linear_probe import ProbeConfig, standardize, train_probe  # noqa: E402


def blur(x, sigma=16.0):
    r = int(3 * sigma)
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = (k / k.sum())
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--weights-root", required=True)
    ap.add_argument("--probe-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/kaggle/tmp_cache/rsna_test_224_uint8.npy")
    ap.add_argument("--models", default="dinov2_ft,dinov2_frozen,resnet50_ft")
    ap.add_argument("--steps", default="32,64,128,256,512")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    split = pd.read_csv(a.split, dtype={"patientId": str, "nih_patient_id": str}).sort_values("patientId")
    split = split.reset_index(drop=True)
    te = split[split.split == "test"].reset_index(drop=True)
    imgs, fl = build_image_cache(te.patientId.tolist(), Path(a.data_dir) / "stage_2_train_images", a.cache, X.IMG,
                                 n_jobs=a.n_jobs)
    labels = pd.read_csv(Path(a.data_dir) / "stage_2_train_labels.csv")
    boxes = {p: g[["x", "y", "width", "height"]].to_numpy(float) for p, g in labels[labels.Target == 1].groupby("patientId")}
    pos = np.where(te.Target.to_numpy() == 1)[0]
    sub = np.sort(np.random.default_rng(a.seed + 1).choice(pos, size=min(a.n, len(pos)), replace=False))
    xs = (torch.from_numpy(np.array(imgs[sub])).float() / 255.0).unsqueeze(1).to(dev)
    masks = [X.box_mask(boxes[te.patientId[i]]) for i in sub]
    steps = [int(s) for s in a.steps.split(",")]

    rows = []
    for key in a.models.split(","):
        if key == PROBE[0]:
            _, arch, rdir = PROBE
            feats = {s: np.load(find_one(a.probe_root, f"{arch}/features_{s}.npy")) for s in ("train", "val")}
            row = pd.read_csv(f"{rdir}/metrics_by_seed.csv").query("seed == @a.seed").iloc[0]
            ys = {s: split.loc[split.split == s, "Target"].to_numpy() for s in ("train", "val")}
            Xtr, Xva = standardize(feats["train"], feats["val"])
            head, _, _ = train_probe(Xtr, ys["train"], Xva, ys["val"], float(row.weight_decay), a.seed,
                                     ProbeConfig(seeds=(a.seed,)))
            w, b = X.fold_standardization(head.weight.detach().cpu().numpy(), head.bias.item(),
                                          feats["train"].mean(0), feats["train"].std(0) + 1e-6)
            m = X.frozen_probe_model(arch, w, b, pretrained=not a.no_pretrained, device=dev)
        else:
            arch, config, _ = FT_CONFIGS[key]
            m = X.load_finetuned(arch, find_one(a.weights_root, f"{config}/weights_seed{a.seed}.pt"), dev)
        for p in m.parameters():
            p.requires_grad_(False)
        for base_name in ("preta", "borrada"):
            base = torch.zeros_like(xs) if base_name == "preta" else blur(xs)
            maps = {}
            for st in steps:
                t0 = time.time()
                attrs, errs = [], []
                for i in range(len(sub)):
                    at, er = X.integrated_gradients(m, xs[i:i + 1], steps=st, baseline=base[i:i + 1], chunk=32)
                    attrs.append(at)
                    errs.append(er[0])
                ev = X.ig_eval_map(torch.cat(attrs)).cpu().numpy()
                maps[st] = ev
                for j in range(len(sub)):
                    rows.append({"model": key, "baseline": base_name, "steps": st, "image": j,
                                 "completeness_rel_err": errs[j], "hit": X.localization_metrics(ev[j], masks[j])["hit"],
                                 "energy_in": X.localization_metrics(ev[j], masks[j])["energy_in"],
                                 "seconds_per_image": (time.time() - t0) / len(sub)})
                print(key, base_name, st, f"erro mediano {np.median(errs):.3f}", f"{time.time() - t0:.0f}s", flush=True)
            ref = maps[steps[-1]]
            for r in rows:
                if r["model"] == key and r["baseline"] == base_name:
                    r["spearman_vs_max_steps"] = X.map_similarity(maps[r["steps"]][r["image"]], ref[r["image"]])["spearman"]
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(out / "ig_convergence.csv", index=False)
    print(df.groupby(["model", "baseline", "steps"]).agg(
        err_median=("completeness_rel_err", "median"), err_lt10=("completeness_rel_err", lambda s: (s < 0.1).mean()),
        spearman_vs_max=("spearman_vs_max_steps", "mean"), hit=("hit", "mean"), energy=("energy_in", "mean"),
        s_img=("seconds_per_image", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
