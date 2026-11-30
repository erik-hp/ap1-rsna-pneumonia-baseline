"""Explicabilidade da AP2 a partir dos pesos salvos (sem retreinar os modelos).

Protocolo e decisões X1-X12 em src/rsna_baseline/explain.py e
docs/ap2_explicabilidade.md. Uso (Kaggle, GPU, com os outputs dos kernels de
ajuste fino e do probe anexados como dados):

  python scripts/run_explain.py --data-dir <dir com stage_2_train_images> \
    --split splits/rsna_patient_split_seed42.csv --weights-root /kaggle/input \
    --probe-root /kaggle/input --out /kaggle/working/results_explain

Saídas em <out>/:
  fidelity.csv          escores recalculados dos pesos vs predictions_test.csv
  selected_cases.csv    casos das figuras (X11)
  localization.csv      por imagem positiva x modelo x método (X8, X9)
  localization_summary.csv, localization_paired.csv
  shortcut_border.csv   energia de borda do Grad-CAM em todo o teste (X12)
  randomization.csv, randomization_summary.csv  (X10)
  ig_completeness.csv
  maps_cases.npz        imagens, caixas e mapas dos casos selecionados
  maps_positives.npz    Grad-CAM/rollout na resolução nativa, todos os positivos
  maps_randomization.npz  exemplo de cascata (1 imagem)
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from rsna_baseline import explain as X
from rsna_baseline.dl_data import build_image_cache
from rsna_baseline.linear_probe import ProbeConfig, standardize, train_probe
from rsna_baseline.splits import check_split

FT_CONFIGS = {
    "resnet50_ft": ("resnet50_in1k", "resnet50_in1k_ft_cosine_llrd_main", "results/ap2_finetune"),
    "dinov2_ft": ("dinov2_vitb14", "dinov2_vitb14_ft_cosine_llrd_main", "results/ap2_finetune"),
    "xrv_ft": ("xrv_densenet121_chex", "xrv_densenet121_chex_ft_cosine_llrd_main", "results/ap2_finetune"),
}
PROBE = ("dinov2_frozen", "dinov2_vitb14", "results/ap2_linear_probe/dinov2_vitb14")
REFERENCE = "dinov2_ft"


def find_one(root, pattern):
    hits = sorted(glob.glob(str(Path(root) / "**" / pattern), recursive=True))
    if len(hits) != 1:
        raise FileNotFoundError(f"{pattern}: esperado 1 arquivo em {root}, achei {hits}")
    return hits[0]


def small(a):
    """Mapas 224 -> 112 (média 2x2) só para armazenar/exportar figuras."""
    a = np.asarray(a, dtype=np.float32)
    sh = a.shape[:-2] + (a.shape[-2] // 2, 2, a.shape[-1] // 2, 2)
    return a.reshape(sh).mean(axis=(-3, -1)).astype(np.float16)


def batches(n, bs):
    for i in range(0, n, bs):
        yield slice(i, min(n, i + bs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--weights-root", required=True)
    ap.add_argument("--probe-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/kaggle/tmp_cache/rsna_test_224_uint8.npy")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", default="resnet50_ft,xrv_ft,dinov2_ft,dinov2_frozen")
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--n-rand", type=int, default=64)
    ap.add_argument("--k-cases", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-pos", type=int, default=None, help="só para teste de fumaça")
    ap.add_argument("--no-pretrained", action="store_true", help="só para teste de fumaça")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--ig-baseline", default="black", choices=["black", "blur"])
    ap.add_argument("--ig-only", action="store_true", help="só IG (localização + randomização)")
    ap.add_argument("--n-bn", type=int, default=2048, help="imagens de treino para reestimar BN não finita (X13)")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False

    split = pd.read_csv(args.split, dtype={"patientId": str, "nih_patient_id": str})
    check_split(split)
    split = split.sort_values("patientId").reset_index(drop=True)
    te = split[split["split"] == "test"].reset_index(drop=True)
    labels = pd.read_csv(Path(args.data_dir) / "stage_2_train_labels.csv")
    boxes = {pid: g[["x", "y", "width", "height"]].to_numpy(float) for pid, g in labels[labels.Target == 1].groupby("patientId")}

    imgs_np, failures = build_image_cache(te["patientId"].tolist(), Path(args.data_dir) / "stage_2_train_images",
                                          args.cache, X.IMG, n_jobs=args.n_jobs)
    assert len(failures) == 0, failures
    images = torch.from_numpy(np.array(imgs_np))

    def xb(ix):
        return (images[ix].float() / 255.0).unsqueeze(1).to(dev)

    y = te["Target"].to_numpy()
    grp = te["nih_patient_id"].to_numpy()
    pos = np.where(y == 1)[0]
    if args.max_pos:
        pos = pos[:args.max_pos]
    masks = {i: X.box_mask(boxes[te.patientId[i]]) for i in pos}

    # prior (X8): média das máscaras GT dos positivos de TREINO
    tr_pos = split[(split.split == "train") & (split.Target == 1)].patientId
    prior = np.mean([X.box_mask(boxes[p]) for p in tr_pos], axis=0)

    ig_name = "ig" if args.ig_baseline == "black" else "ig_blur"

    def ig(model, x):
        base = None if args.ig_baseline == "black" else X.blurred_baseline(x)
        return X.integrated_gradients(model, x, steps=args.ig_steps, baseline=base)

    # ---------------------------------------------------------- modelos (X1)
    models, ref_pred, thr, repairs = {}, {}, {}, {}

    def train_batches():
        """X13: 2.048 imagens de treino sorteadas (semente fixa), aumento `main`."""
        from rsna_baseline.finetune import gpu_augment
        tr = split[split.split == "train"].patientId.to_numpy()
        pick = np.sort(np.random.default_rng(args.seed).choice(len(tr), size=min(args.n_bn, len(tr)), replace=False))
        arr, fl = build_image_cache([tr[i] for i in pick], Path(args.data_dir) / "stage_2_train_images",
                                    Path(args.cache).with_name("bn_train_224_uint8.npy"), X.IMG, n_jobs=args.n_jobs)
        assert len(fl) == 0, fl
        arr = torch.from_numpy(np.array(arr))
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        for b in batches(len(arr), 64):
            yield gpu_augment((arr[b].float() / 255.0).unsqueeze(1).to(dev), "main", gen)
    names = args.models.split(",")
    for key in names:
        if key == PROBE[0]:
            continue
        arch, config, rdir = FT_CONFIGS[key]
        w = find_one(args.weights_root, f"{config}/weights_seed{args.seed}.pt")
        print(key, "<-", w, flush=True)
        models[key] = X.load_finetuned(arch, w, dev)
        if X.nonfinite_bn(models[key]):
            print(f"{key}: BN não finita em {X.nonfinite_bn(models[key])}; reestimando com imagens de treino", flush=True)
            fixed = X.repair_bn_stats(models[key], train_batches())
            print(f"{key}: canais reestimados {fixed}", flush=True)
            repairs[key] = fixed
        ref_pred[key] = pd.read_csv(f"{rdir}/{config}/predictions_test.csv", dtype={"patientId": str})
        mt = pd.read_csv(f"{rdir}/{config}/metrics_by_seed.csv")
        thr[key] = float(mt.loc[mt.seed == args.seed, "threshold"].iloc[0])
    if PROBE[0] in names:
        key, arch, rdir = PROBE
        feats = {s: np.load(find_one(args.probe_root, f"{arch}/features_{s}.npy")) for s in ("train", "val", "test")}
        mt = pd.read_csv(f"{rdir}/metrics_by_seed.csv")
        row = mt.loc[mt.seed == args.seed].iloc[0]
        ys = {s: split.loc[split.split == s, "Target"].to_numpy() for s in ("train", "val")}
        for s in feats:
            assert len(feats[s]) == (split.split == s).sum(), (s, feats[s].shape)
        mu = feats["train"].mean(axis=0)
        sd = feats["train"].std(axis=0) + 1e-6
        Xtr, Xva = standardize(feats["train"], feats["val"])
        cfg = ProbeConfig(seeds=(args.seed,))
        head, ap_va, ep = train_probe(Xtr, ys["train"], Xva, ys["val"], float(row.weight_decay), args.seed, cfg)
        print(f"probe refeito: wd={row.weight_decay} AUC-PR val {ap_va:.4f} (publicado {row.val_auc_pr:.4f}), ep {ep}")
        wv, bv = X.fold_standardization(head.weight.detach().cpu().numpy(), head.bias.item(), mu, sd)
        models[key] = X.frozen_probe_model(arch, wv, bv, pretrained=not args.no_pretrained, device=dev)
        ref_pred[key] = pd.read_csv(f"{rdir}/predictions_test.csv", dtype={"patientId": str})
        thr[key] = float(row.threshold)
        # fidelidade do probe a partir das features salvas, independente da imagem
        s_feat = 1 / (1 + np.exp(-(feats["test"] @ wv + bv)))
        r = ref_pred[key]
        r = r[r.seed == args.seed].set_index("patientId").loc[te.patientId, "y_score"].to_numpy()
        print(f"probe (features salvas) vs publicado: max |dif| {np.abs(s_feat - r).max():.2e}", flush=True)
    for m in models.values():
        for p in m.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------- fidelidade
    scores, fid = {}, []
    for key, m in models.items():
        s = []
        with torch.no_grad():
            for b in batches(len(te), 128):
                s.append(torch.sigmoid(m(xb(b))).cpu().numpy())
        scores[key] = np.concatenate(s)
        r = ref_pred[key]
        r = r[r.seed == args.seed].set_index("patientId").loc[te.patientId, "y_score"].to_numpy()
        from scipy.stats import spearmanr
        fid.append({"model": key, "max_abs_diff": float(np.abs(scores[key] - r).max()),
                    "mean_abs_diff": float(np.abs(scores[key] - r).mean()),
                    "spearman": float(spearmanr(scores[key], r)[0]),
                    "pred_agreement": float(((scores[key] >= thr[key]) == (r >= thr[key])).mean())})
        print(fid[-1], flush=True)
    pd.DataFrame(fid).to_csv(out / "fidelity.csv", index=False)

    # ----------------------------------------------------- seleção (X11)
    arch, config, rdir = FT_CONFIGS[REFERENCE]
    mt = pd.read_csv(f"{rdir}/{config}/metrics_by_seed.csv")
    ref_thr = float(mt.loc[mt.seed == args.seed, "threshold"].iloc[0])
    r = pd.read_csv(f"{rdir}/{config}/predictions_test.csv", dtype={"patientId": str})
    r = r[r.seed == args.seed].set_index("patientId").loc[te.patientId, "y_score"].to_numpy()
    cases = X.select_cases(r, y, ref_thr, args.k_cases)
    cdf = pd.DataFrame([{"idx": i, "category": c, "patientId": te.patientId[i], "y_true": int(y[i]),
                         "ref_score": float(r[i])} for i, c in cases])
    cdf.to_csv(out / "selected_cases.csv", index=False)
    case_idx = cdf.idx.to_numpy()

    # ---------------------------------------------- mapas, localização, bordas
    loc_rows, border_rows, ig_rows = [], [], []
    cases_npz = {"images": images[case_idx].numpy(), "patientId": cdf.patientId.to_numpy(),
                 "category": cdf.category.to_numpy(), "prior": prior.astype(np.float32)}
    for i in case_idx:
        cases_npz[f"boxes_{i}"] = boxes.get(te.patientId[i], np.zeros((0, 4)))
    pos_npz = {"idx": pos, "patientId": te.patientId.to_numpy()[pos]}
    for key, m in models.items():
        vit = X.is_vit(m)
        methods = [] if args.ig_only else ["gradcam"] + (["rollout"] if vit else [])
        native = {mt: [] for mt in methods}
        tm = time.time()
        for b in (batches(len(te), args.bs) if methods else []):
            x = xb(b)
            maps = {"gradcam": X.gradcam(m, x)[0]}
            if vit:
                maps["rollout"] = X.attention_rollout(m, x)
            for mt, mp in maps.items():
                native[mt].append(mp.cpu().numpy().astype(np.float32))
        for mt in methods:
            native[mt] = np.concatenate(native[mt])
            up = X.upsample(torch.from_numpy(native[mt])).numpy()
            for i in range(len(te)):
                border_rows.append({"model": key, "method": mt, "patientId": te.patientId[i], "group": grp[i],
                                    "y_true": int(y[i]), "score": float(scores[key][i]),
                                    "y_pred": int(scores[key][i] >= thr[key]),
                                    "border_energy": X.border_energy(up[i])})
            for i in pos:
                loc_rows.append({"model": key, "method": mt, "patientId": te.patientId[i], "group": grp[i],
                                 "score": float(scores[key][i]), "y_pred": int(scores[key][i] >= thr[key]),
                                 **X.localization_metrics(up[i], masks[i])})
            pos_npz[f"{key}__{mt}"] = native[mt][pos].astype(np.float16)
            cases_npz[f"{key}__{mt}"] = native[mt][case_idx].astype(np.float32)
        print(f"{key}: Grad-CAM/rollout em {time.time() - tm:.0f}s", flush=True)

        # IG: positivos (localização) + casos selecionados (figuras)
        tm = time.time()
        need = np.unique(np.concatenate([pos, case_idx]))
        ig_case = {}
        case_set = set(case_idx.tolist())
        for b in batches(len(need), 8):
            ii = need[b]
            attr, delta = ig(m, xb(ii))
            ev = X.ig_eval_map(attr).cpu().numpy()
            raw = attr[:, 0].cpu().numpy()
            for j, i in enumerate(ii):
                ig_rows.append({"model": key, "method": ig_name, "patientId": te.patientId[i], "completeness_rel_err": float(delta[j])})
                if y[i] == 1 and i in masks:
                    loc_rows.append({"model": key, "method": ig_name, "patientId": te.patientId[i], "group": grp[i],
                                     "score": float(scores[key][i]), "y_pred": int(scores[key][i] >= thr[key]),
                                     **X.localization_metrics(ev[j], masks[i])})
                if i in case_set:
                    ig_case[i] = (raw[j], ev[j])
        cases_npz[f"{key}__{ig_name}_raw"] = small(np.stack([ig_case[i][0] for i in case_idx]))
        cases_npz[f"{key}__{ig_name}"] = small(np.stack([ig_case[i][1] for i in case_idx]))
        print(f"{key}: IG em {len(need)} imagens, {time.time() - tm:.0f}s", flush=True)
        if dev == "cuda":
            torch.cuda.empty_cache()

    for i in pos:  # referência a priori, uma vez
        loc_rows.append({"model": "prior_treino", "method": "prior", "patientId": te.patientId[i], "group": grp[i],
                         "score": np.nan, "y_pred": np.nan, **X.localization_metrics(prior, masks[i])})
    loc = pd.DataFrame(loc_rows)
    loc.to_csv(out / "localization.csv", index=False)
    pd.DataFrame(border_rows).to_csv(out / "shortcut_border.csv", index=False)
    pd.DataFrame(ig_rows).to_csv(out / "ig_completeness.csv", index=False)
    np.savez_compressed(out / "maps_cases.npz", **cases_npz)
    np.savez_compressed(out / "maps_positives.npz", **pos_npz)

    summ, pair = X.summarize_localization(loc)
    summ.to_csv(out / "localization_summary.csv", index=False)
    pair.to_csv(out / "localization_paired.csv", index=False)
    X.localization_by_prediction(loc).to_csv(out / "localization_by_prediction.csv", index=False)

    # ----------------------------------------------- randomização (X10)
    rng = np.random.default_rng(args.seed)
    sub = np.sort(rng.choice(pos, size=min(args.n_rand, len(pos)), replace=False))
    perm = np.roll(np.arange(len(sub)), 1)  # referência: mapa de outra imagem
    xs = xb(sub)
    xs_base = X.blurred_baseline(xs) if args.ig_baseline == "blur" else torch.zeros_like(xs)
    rand_rows, rand_npz = [], {"idx": sub, "image0": images[sub[0]].numpy()}

    def all_maps(model):
        res = {}
        if not args.ig_only:
            res["gradcam"] = X.upsample(X.gradcam(model, xs)[0]).cpu().numpy()
            if X.is_vit(model):
                res["rollout"] = X.upsample(X.attention_rollout(model, xs)).cpu().numpy()
        att = []
        for b in batches(len(sub), 8):
            att.append(ig(model, xs[b])[0])
        att = torch.cat(att)
        res[ig_name] = X.ig_eval_map(att).cpu().numpy()
        res[f"{ig_name}_abs"] = att[:, 0].abs().cpu().numpy()
        return res

    for key, m in models.items():
        tm = time.time()
        orig = all_maps(m)
        for mt, mp in orig.items():
            for j in range(len(sub)):
                refs = [("ref_outra_imagem", mp[perm[j]]), ("ref_intensidade", xs[j, 0].cpu().numpy())]
                if mt.startswith("ig") and args.ig_baseline == "blur":
                    refs.append(("ref_x_menos_base", (xs[j, 0] - xs_base[j, 0]).abs().cpu().numpy()))
                for lvl, other in refs:
                    rand_rows.append({"model": key, "method": mt, "level": lvl, "depth": np.nan, "image": j,
                                      **X.map_similarity(mp[j], other)})
            rand_npz[f"{key}__{mt}__orig"] = small(mp[0])
        for step, (depth, mr) in enumerate(X.cascade(m, seed=args.seed)):
            for p in mr.parameters():
                p.requires_grad_(False)
            rm = all_maps(mr)
            for mt, mp in rm.items():
                for j in range(len(sub)):
                    rand_rows.append({"model": key, "method": mt, "level": f"ate_prof_{depth}", "depth": depth,
                                      "step": step + 1, "image": j, **X.map_similarity(orig[mt][j], mp[j])})
                rand_npz[f"{key}__{mt}__d{depth}"] = small(mp[0])
            del mr
        print(f"{key}: randomização em {time.time() - tm:.0f}s", flush=True)
        if dev == "cuda":
            torch.cuda.empty_cache()
    rnd = pd.DataFrame(rand_rows)
    rnd.to_csv(out / "randomization.csv", index=False)
    rs = X.summarize_randomization(rnd)
    rs.to_csv(out / "randomization_summary.csv", index=False)
    np.savez_compressed(out / "maps_randomization.npz", **rand_npz)

    (out / "run_info.json").write_text(json.dumps({
        "seconds": time.time() - t0, "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "torch": torch.__version__, "n_test": len(te), "n_pos": int(len(pos)), "n_rand": int(len(sub)),
        "ig_steps": args.ig_steps, "ig_baseline": args.ig_baseline, "thresholds": thr, "bn_repairs": repairs}, indent=2))
    print(summ.to_string(index=False))
    print(rs.to_string(index=False))


if __name__ == "__main__":
    main()
