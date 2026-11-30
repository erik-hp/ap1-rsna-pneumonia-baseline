"""Figuras de explicabilidade a partir das saídas de scripts/run_explain.py
(não precisa de GPU nem de imagens: tudo vem dos .npz/.csv).

  python scripts/plot_explanations.py --res results/ap2_explain --out figures/ap2_explain

Figuras:
  fig_casos_completo.png  15 casos pré-registrados x 8 mapas, com caixa GT
  fig_casos_artigo.png    1 caso por categoria x 6 mapas (para o artigo)
  fig_pointing.png        pointing game e energia na caixa com IC 95%
  fig_randomizacao.png    curvas da cascata + exemplo visual
Convenções: caixa GT em verde; contorno ciano = região mapa >= 0,5 max (a
"predição" de região); x = argmax do mapa (ponto do pointing game). Mapa em
sobreposição de um só matiz (opacidade proporcional ao valor), sem arco-íris.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from rsna_baseline.explain import ig_eval_map, upsample  # noqa: E402

MODELS = ["resnet50_ft", "xrv_ft", "dinov2_ft", "dinov2_frozen"]
LABEL = {"resnet50_ft": "ResNet50 FT", "xrv_ft": "XRV-CheXpert FT", "dinov2_ft": "DINOv2 FT",
         "dinov2_frozen": "DINOv2 congelado", "prior_treino": "a priori (treino)"}
COLOR = {"resnet50_ft": "#257de0", "xrv_ft": "#f47230", "dinov2_ft": "#00b894", "dinov2_frozen": "#f2a600"}
METHOD = {"gradcam": "Grad-CAM", "ig": "IG (base preta)", "ig_blur": "IG (base borrada)", "rollout": "Rollout",
          "ig_abs": "|IG|"}
CAT = {"VP": "VP", "FP": "FP", "FN": "FN", "VN": "VN", "limiar": "perto do limiar"}
OVER = LinearSegmentedColormap.from_list("over", [(1, 0.25, 0.1, 0.0), (1, 0.25, 0.1, 0.85)])


def to224(m):
    t = torch.as_tensor(np.asarray(m, dtype=np.float32))
    if t.ndim == 2:
        t = t[None]
    return upsample(t).numpy()[0]


def panel(ax, img, sal=None, boxes=(), title=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if sal is not None:
        s = np.clip(sal, 0, None)
        mx = s.max()
        if mx > 0:
            s = s / mx
            ax.imshow(s, cmap=OVER, vmin=0, vmax=1)
            ax.contour(s >= 0.5, levels=[0.5], colors="#00e5ff", linewidths=0.8)
            r, c = np.unravel_index(np.argmax(s), s.shape)
            ax.plot(c, r, marker="x", color="white", ms=6, mew=1.6)
    k = 224 / 1024
    for x, y, w, h in boxes:
        ax.add_patch(Rectangle((x * k, y * k), w * k, h * k, fill=False, ec="#39d353", lw=1.4))
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=7)


def load_cases(res):
    z = np.load(res / "maps_cases.npz", allow_pickle=True)
    cases = pd.read_csv(res / "selected_cases.csv")
    return z, cases


def case_maps(z, j, key, method):
    name = f"{key}__{method}"
    if name not in z:
        return None
    a = z[name][j].astype(np.float32)
    return to224(a)


def scores_by_case(res, cases):
    sc = pd.read_csv(res / "shortcut_border.csv", usecols=["model", "method", "patientId", "score", "y_pred"])
    sc = sc[sc.method == "gradcam"]
    return {(m, p): s for m, p, s in zip(sc.model, sc.patientId, sc.score)}


def fig_cases(res, out, columns, rows_sel, fname, width=1.25, dpi=200):
    z, cases = load_cases(res)
    sc = scores_by_case(res, cases)
    rows = rows_sel(cases)
    fig, axes = plt.subplots(len(rows), len(columns) + 1, figsize=(width * (len(columns) + 1), width * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (j, row) in enumerate(rows.iterrows()):
        pos = cases.index.get_loc(j)
        img = z["images"][pos]
        boxes = z[f"boxes_{row.idx}"] if f"boxes_{row.idx}" in z else np.zeros((0, 4))
        panel(axes[r, 0], img, None, boxes)
        axes[r, 0].set_ylabel(f"{CAT[row.category]}\ny={row.y_true}", fontsize=7)
        for c, (key, method) in enumerate(columns, start=1):
            m = case_maps(z, pos, key, method)
            s = sc.get((key, row.patientId))
            t = f"p={s:.2f}" if s is not None else None
            panel(axes[r, c], img, m, boxes, t)
    axes[0, 0].set_title("radiografia + GT", fontsize=7)
    for c, (key, method) in enumerate(columns, start=1):
        p = axes[0, c].get_title()
        axes[0, c].set_title(f"{LABEL[key]}\n{METHOD[method]}" + (f"\n{p}" if p else ""), fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / fname, dpi=dpi)
    plt.close(fig)


def fig_pointing(res, out):
    s = pd.read_csv(res / "localization_summary.csv")
    chance = s[s.model == "acaso_uniforme"]["mean"].iloc[0]
    prior = s[(s.model == "prior_treino")].set_index("metric")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
    for ax, metric, ttl in ((axes[0], "hit", "Pointing game (acerto)"), (axes[1], "energy_in", "Energia dentro da caixa")):
        d = s[(s.metric == metric) & s.model.isin(MODELS)]
        x, labels = 0, []
        for method in ("gradcam", "ig", "ig_blur", "rollout"):
            for key in MODELS:
                r = d[(d.model == key) & (d.method == method)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.bar(x, r["mean"], width=0.8, color=COLOR[key], edgecolor="white", linewidth=1)
                ax.errorbar(x, r["mean"], yerr=[[r["mean"] - r.ci95_low], [r.ci95_high - r["mean"]]],
                            color="#333", lw=1, capsize=2)
                labels.append((x, METHOD[method]))
                x += 1
            x += 0.6
        ax.axhline(chance, color="#777", ls=":", lw=1)
        ax.text(x - 0.5, chance, " acaso", va="bottom", ha="right", fontsize=7, color="#555")
        if metric in prior.index:
            pv = prior.loc[metric, "mean"]
            ax.axhline(pv, color="#555", ls="--", lw=1)
            ax.text(x - 0.5, pv, " a priori", va="bottom", ha="right", fontsize=7, color="#333")
        ax.set_title(ttl, fontsize=9)
        groups = {}
        for xx, lab in labels:
            groups.setdefault(lab, []).append(xx)
        ax.set_xticks([np.mean(v) for v in groups.values()], list(groups))
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    handles = [Rectangle((0, 0), 1, 1, color=COLOR[k]) for k in MODELS]
    fig.legend(handles, [LABEL[k] for k in MODELS], loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig_pointing.png", dpi=200)
    plt.close(fig)


def fig_randomization(res, out):
    rs = pd.read_csv(res / "randomization_summary.csv")
    methods = [m for m in ("gradcam", "ig", "ig_blur", "rollout") if m in set(rs.method)]
    fig, axes = plt.subplots(1, len(methods), figsize=(2.6 * len(methods), 2.5), sharey=True)
    for ax, method in zip(np.atleast_1d(axes), methods):
        for key in MODELS:
            d = rs[(rs.model == key) & (rs.method == method) & rs.level.str.startswith("ate_prof")].sort_values("step")
            if d.empty:
                continue
            n = d.step.max()
            ax.plot(np.r_[0, d.step / n], np.r_[1.0, d.spearman0], color=COLOR[key], lw=2, marker="o", ms=3, label=LABEL[key])
            ref = rs[(rs.model == key) & (rs.method == method) & (rs.level == "ref_outra_imagem")]
            if not ref.empty:
                ax.axhline(ref.spearman0.iloc[0], color=COLOR[key], ls=":", lw=1)
        ax.set_title(f"{METHOD[method]}", fontsize=9)
        ax.set_xlabel("fração da rede randomizada (topo -> base)", fontsize=7)
        ax.set_ylim(-0.4, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e5e5e5", lw=0.6)
    np.atleast_1d(axes)[0].set_ylabel("Spearman com o mapa original", fontsize=7)
    np.atleast_1d(axes)[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_randomizacao.png", dpi=200)
    plt.close(fig)

    z = np.load(res / "maps_randomization.npz", allow_pickle=True)
    img = z["image0"]
    rows = [(k, m) for k in ("resnet50_ft", "dinov2_ft") for m in ("gradcam", "ig_blur") if f"{k}__{m}__orig" in z]
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 6, figsize=(7.5, 1.4 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (k, m) in enumerate(rows):
        depths = sorted({int(n.split("__d")[1]) for n in z.files if n.startswith(f"{k}__{m}__d")}, reverse=True)
        pick = [depths[i] for i in np.unique(np.linspace(0, len(depths) - 1, 5).round().astype(int))]
        keys = [("orig", f"{k}__{m}__orig")] + [(f"até prof. {d}", f"{k}__{m}__d{d}") for d in pick]
        for c, (lab, name) in enumerate(keys[:6]):
            panel(axes[r, c], img, to224(z[name]), (), lab)
        axes[r, 0].set_ylabel(f"{LABEL[k]}\n{METHOD[m]}", fontsize=7)
        for c in range(len(keys), 6):
            axes[r, c].axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_randomizacao_exemplo.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, out = Path(a.res), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    full = [("resnet50_ft", "gradcam"), ("xrv_ft", "gradcam"), ("dinov2_ft", "gradcam"), ("dinov2_frozen", "gradcam"),
            ("resnet50_ft", "ig_blur"), ("xrv_ft", "ig_blur"), ("dinov2_ft", "ig_blur"), ("dinov2_frozen", "ig_blur"),
            ("dinov2_ft", "ig"), ("dinov2_ft", "rollout"), ("dinov2_frozen", "rollout")]
    fig_cases(res, out, full, lambda c: c, "fig_casos_completo.png", dpi=110)
    paper = [("resnet50_ft", "gradcam"), ("xrv_ft", "gradcam"), ("dinov2_ft", "gradcam"), ("dinov2_frozen", "gradcam"),
             ("dinov2_ft", "ig_blur"), ("dinov2_ft", "rollout")]
    fig_cases(res, out, paper, lambda c: c.groupby("category", sort=False).head(1), "fig_casos_artigo.png", 1.4)
    fig_pointing(res, out)
    fig_randomization(res, out)


if __name__ == "__main__":
    main()
