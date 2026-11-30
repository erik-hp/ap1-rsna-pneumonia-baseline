"""Seção 7 do enunciado: DeLong pareado + Holm, subgrupos com IC e taxas de erro.

Só lê predições salvas (nada é retreinado) e `results/ap2_stats/test_metadata.csv`
(gerado por scripts/build_test_metadata.py). Decisões E1 a E6 em
`src/rsna_baseline/stats.py`.

  python scripts/run_stats.py --out results/ap2_stats
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rsna_baseline import stats as S

ROOT = Path(__file__).resolve().parents[1]
FT = str(ROOT) + "/results/ap2_finetune/{}/predictions_test.csv"
LP = str(ROOT) + "/results/ap2_linear_probe/{}/predictions_test.csv"
MODELS = {  # ordem = ordem das tabelas
    "rf_tp1": (str(ROOT) + "/results/ap2_baselines/predictions.csv", "hog_lbp_random_forest"),
    "resnet50_lp": (LP.format("resnet50_in1k"), None),
    "dinov2_lp": (LP.format("dinov2_vitb14"), None),
    "xrv_ft": (FT.format("xrv_densenet121_chex_ft_cosine_llrd_main"), None),
    "resnet50_ft": (FT.format("resnet50_in1k_ft_cosine_llrd_main"), None),
    "dinov2_ft": (FT.format("dinov2_vitb14_ft_cosine_llrd_main"), None),
}
SUBGROUP_MODELS = ["rf_tp1", "dinov2_lp", "xrv_ft", "resnet50_ft", "dinov2_ft"]
DIFFS = [("dinov2_ft", "resnet50_ft"), ("dinov2_ft", "xrv_ft"), ("resnet50_ft", "xrv_ft"),
         ("dinov2_ft", "dinov2_lp")]
FT_MODELS = ["xrv_ft", "resnet50_ft", "dinov2_ft"]


def load(meta: pd.DataFrame):
    scores, preds, by_seed = {}, {}, {}
    order = meta.patientId
    for name, (path, cfg) in MODELS.items():
        p = pd.read_csv(path)
        if cfg is not None:
            p = p[(p.config == cfg) & (p.eval_set == "test")]
        piv_s = p.pivot(index="patientId", columns="seed", values="y_score").loc[order]
        piv_p = p.pivot(index="patientId", columns="seed", values="y_pred").loc[order]
        yt = p.drop_duplicates("patientId").set_index("patientId").y_true.loc[order].to_numpy()
        assert (yt == meta.y_true.to_numpy()).all() and piv_s.notna().all().all() and piv_s.shape[1] == 3, name
        scores[name] = piv_s.mean(axis=1).to_numpy()
        preds[name] = [piv_p[c].to_numpy().astype(int) for c in piv_p.columns]
        by_seed[name] = [piv_s[c].to_numpy() for c in piv_s.columns]
    return scores, preds, by_seed


def fn_logistic(meta: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """Entre os positivos: P(FN) ~ tercil de área + nº de caixas + incidência + sexo + faixa etária.

    Erros-padrão robustos agrupados por paciente NIH. Mostra se o efeito da área
    sobrevive a ajustar pela incidência (área e AP andam juntas).
    """
    import statsmodels.formula.api as smf
    d = meta[meta.y_true == 1].copy()
    d["fn"] = 1 - pred[d.index]
    d = d.dropna(subset=["age_band"])
    d["area"] = d.box_area_cat.str[:2]
    d["caixas2"] = (d.n_boxes_cat == ">=2").astype(int)
    d["age_band"] = pd.Categorical(d.age_band, ["45-59", "<30", "30-44", ">=60"])
    fit = smf.logit("fn ~ C(area, Treatment('T2')) + caixas2 + C(view, Treatment('PA')) + C(sex) + C(age_band)",
                    d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.group)[0]})
    ci = fit.conf_int()
    return pd.DataFrame({"termo": fit.params.index, "odds_ratio": np.exp(fit.params.values),
                         "ic_low": np.exp(ci[0].values), "ic_high": np.exp(ci[1].values),
                         "p": fit.pvalues.values, "n": int(fit.nobs)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=str(ROOT / "results") + "/ap2_stats/test_metadata.csv")
    ap.add_argument("--out", default=str(ROOT / "results") + "/ap2_stats")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(a.meta, dtype={"group": str, "n_boxes_cat": str})
    scores, preds, by_seed = load(meta)
    y, groups = meta.y_true.to_numpy(), meta.group.to_numpy()

    # 1. DeLong pareado, todos os 15 pares, Holm
    names = list(MODELS)
    pairs = [(b, a) for i, a in enumerate(names) for b in names[i + 1:]]  # dif = mais novo - mais antigo
    dl = S.pairwise_delong(y, scores, groups, pairs)
    # robustez: o mesmo teste em cada semente isolada (escore de uma semente, não a média)
    for k in range(3):
        sk = {m: by_seed[m][k] for m in names}
        dk = S.pairwise_delong(y, sk, groups, pairs)
        dl[f"dif_semente{k}"], dl[f"p_holm_semente{k}"] = dk.dif.to_numpy(), dk.p_holm.to_numpy()
    dl["p_holm_max_sementes"] = dl[[f"p_holm_semente{k}" for k in range(3)]].max(axis=1)
    dl.to_csv(out / "delong_pareado.csv", index=False)
    print(dl[["a", "b", "dif", "ic_low", "ic_high", "p_agrupado", "p_holm", "p_iid", "razao_se", "p_holm_max_sementes"]].round(4).to_string())

    # 2. subgrupos
    sub_scores = {k: scores[k] for k in SUBGROUP_MODELS}
    sub_preds = {k: preds[k] for k in SUBGROUP_MODELS}
    tab, dif = S.subgroup_table(meta, sub_scores, sub_preds, a.n_boot, 42, DIFFS)
    tab.to_csv(out / "subgrupos.csv", index=False)
    # Holm dentro de cada comparação x métrica, sobre os estratos (família = estratos)
    dif["p_holm_estratos"] = dif.groupby(["comparacao", "metrica"]).p_bootstrap.transform(S.holm)
    dif.to_csv(out / "subgrupos_diferencas.csv", index=False)
    inter = pd.concat([S.interaction_table(meta, sub_scores, "view", "AP", "PA", a.n_boot),
                       S.interaction_table(meta, sub_scores, "sex", "F", "M", a.n_boot)])
    inter.to_csv(out / "subgrupos_contrastes.csv", index=False)
    print(tab[tab.modelo == "dinov2_ft"].round(3).to_string())
    print(inter.round(3).to_string())

    # 3. erros (voto das 3 sementes)
    ft_preds = {k: preds[k] for k in FT_MODELS}
    rates = pd.concat([S.error_rates(meta, ft_preds | {"rf_tp1": preds["rf_tp1"]}, by)
                       for by in ["class", "view", "sex", "age_band", "n_boxes_cat", "box_area_cat"]])
    rates.to_csv(out / "taxas_de_erro.csv", index=False)
    S.error_overlap(y, ft_preds).to_csv(out / "sobreposicao_erros_ft.csv", index=False)
    lg = fn_logistic(meta, S.majority_pred(preds["dinov2_ft"]))
    lg.to_csv(out / "fn_logistica_dinov2_ft.csv", index=False)
    print(lg.round(3).to_string())


if __name__ == "__main__":
    main()
