"""Testes de comparação de AUC e análise por subgrupo (AP2, Seção 7).

Decisões (fixadas antes de rodar, citar no artigo):
- E1 Escore por imagem = média das 3 sementes (o mesmo de `auc_por_vista.csv`).
  A variação entre sementes (DP da AUC ≤ 0,001) é desprezível frente à de
  amostragem; o teste compara modelos, não sementes.
- E2 DeLong pareado (DeLong et al., 1988; algoritmo de Sun e Xu, 2014) com
  componentes estruturais (placements). Como 5.637 imagens vêm de 2.352
  pacientes NIH, a independência entre imagens não vale. Por isso a versão
  principal é a de Obuchowski (1997) para dados agrupados: os placements são
  somados por paciente e a variância vem da variação entre pacientes. Com
  um paciente por imagem ela coincide com o DeLong comum (testado). O DeLong
  comum também é relatado, para mostrar o quanto ele subestima a variância.
- E3 Comparações múltiplas: Holm (1979) sobre a família de todos os pares de
  modelos principais, para cada métrica testada (só AUC-ROC tem teste de DeLong).
- E4 Subgrupos: incidência (AP/PA), sexo, faixa etária (<30, 30–44, 45–59,
  ≥60; idade > 100 tratada como inválida e excluída do estrato), e, só entre
  os positivos, número de caixas (1 vs ≥2) e área da união das caixas (tercis
  calculados nos positivos do teste). Nos estratos de caixa a AUC é a dos
  positivos do estrato contra TODOS os negativos do teste, e a métrica direta
  é a sensibilidade.
- E5 IC 95% por bootstrap de pacientes NIH (2.000 reamostragens, semente 42),
  com o estrato recortado dentro de cada reamostragem.
- E6 Métricas de limiar (sensibilidade, especificidade) usam o y_pred de cada
  semente (limiar de Youden da validação daquela semente) e a média entre as
  3 sementes, como em todo o resto da AP2.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

AGE_BINS = [0, 30, 45, 60, 101]
AGE_LABELS = ["<30", "30-44", "45-59", ">=60"]


# --------------------------------------------------------------------------- DeLong

def placements(y, s):
    """Componentes estruturais de DeLong. Retorna (auc, v10 dos positivos, v01 dos negativos).

    v10_i = P(s_neg < s_i) + 0,5 P(s_neg = s_i) para o positivo i;
    v01_j = P(s_pos > s_j) + 0,5 P(s_pos = s_j) para o negativo j.
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    pos, neg = np.sort(s[y]), np.sort(s[~y])
    sp, sn = s[y], s[~y]
    v10 = (np.searchsorted(neg, sp, "left") + np.searchsorted(neg, sp, "right")) / (2.0 * len(neg))
    v01 = 1.0 - (np.searchsorted(pos, sn, "left") + np.searchsorted(pos, sn, "right")) / (2.0 * len(pos))
    return float(v10.mean()), v10, v01


def _cluster_sums(values, groups, n_groups):
    return np.bincount(groups, weights=values, minlength=n_groups)


def auc_covariance(y, scores: list, groups=None) -> tuple[np.ndarray, np.ndarray]:
    """AUCs e matriz de covariância (DeLong; Obuchowski se `groups` for dado).

    Obuchowski (1997): com V10_k e V01_k as somas dos placements no paciente k,
    m_k e n_k os números de positivos e negativos dele, M e N os totais e I o
    número de pacientes (I10 e I01: pacientes com
    ao menos um positivo / um negativo),
      S10 = I10/((I10-1) M) * sum_k (V10_k - m_k A)(V10_k' - m_k A')
      S01 = I01/((I01-1) N) * sum_k (V01_k - n_k A)(V01_k' - n_k A')
      S11 = I/(I-1)     * sum_k (V10_k - m_k A)(V01_k' - n_k A')
      cov = S10/M + S01/N + (S11 + S11')/(M N).
    Com um paciente por imagem, S11 = 0 e volta-se ao DeLong comum.
    """
    y = np.asarray(y).astype(bool)
    n = len(y)
    if groups is None:
        g = np.arange(n)
    else:
        g = pd.factorize(pd.Series(np.asarray(groups)), sort=True)[0]
    n_groups = int(g.max()) + 1
    gp, gn = g[y], g[~y]
    M, N = int(y.sum()), int((~y).sum())
    m_k = np.bincount(gp, minlength=n_groups).astype(float)
    n_k = np.bincount(gn, minlength=n_groups).astype(float)
    aucs, R10, R01 = [], [], []
    for s in scores:
        a, v10, v01 = placements(y, s)
        aucs.append(a)
        R10.append(_cluster_sums(v10, gp, n_groups) - m_k * a)
        R01.append(_cluster_sums(v01, gn, n_groups) - n_k * a)
    R10, R01 = np.array(R10), np.array(R01)
    if groups is None:
        # DeLong comum: os somatórios por "paciente" ficam só nos que têm a classe
        S10 = (R10[:, m_k > 0] @ R10[:, m_k > 0].T) / (M - 1)
        S01 = (R01[:, n_k > 0] @ R01[:, n_k > 0].T) / (N - 1)
        cov = S10 / M + S01 / N
    else:
        I10, I01, I = int((m_k > 0).sum()), int((n_k > 0).sum()), n_groups
        S10 = I10 / (I10 - 1) * (R10 @ R10.T) / M
        S01 = I01 / (I01 - 1) * (R01 @ R01.T) / N
        S11 = I / (I - 1) * (R10 @ R01.T)
        cov = S10 / M + S01 / N + (S11 + S11.T) / (M * N)
    return np.array(aucs), cov


def delong_test(y, s_a, s_b, groups=None) -> dict:
    """Teste pareado H0: AUC_a = AUC_b. Retorna diferença, IC 95% normal, z e p bilateral."""
    aucs, cov = auc_covariance(y, [s_a, s_b], groups)
    d = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = float(np.sqrt(max(var, 0.0)))
    z = d / se if se > 0 else (0.0 if d == 0 else np.inf * np.sign(d))
    p = float(2 * norm.sf(abs(z))) if se > 0 else float(d == 0)
    return {"auc_a": aucs[0], "auc_b": aucs[1], "dif": d, "se": se,
            "ic_low": d - 1.959964 * se, "ic_high": d + 1.959964 * se, "z": float(z), "p": p}


def holm(pvals) -> np.ndarray:
    """p ajustado de Holm (passo descendente, monotônico, limitado a 1)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def pairwise_delong(y, scores: dict, groups, pairs=None) -> pd.DataFrame:
    """Todos os pares (ou `pairs`), DeLong agrupado (principal) e comum, Holm em cada."""
    pairs = pairs or list(combinations(scores, 2))
    rows = []
    for a, b in pairs:
        cl = delong_test(y, scores[a], scores[b], groups)
        iid = delong_test(y, scores[a], scores[b], None)
        rows.append({"a": a, "b": b, "auc_a": cl["auc_a"], "auc_b": cl["auc_b"], "dif": cl["dif"],
                     "ic_low": cl["ic_low"], "ic_high": cl["ic_high"], "se_agrupado": cl["se"],
                     "p_agrupado": cl["p"], "se_iid": iid["se"], "p_iid": iid["p"]})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p_agrupado)
    df["p_holm_iid"] = holm(df.p_iid)
    df["razao_se"] = df.se_agrupado / df.se_iid
    return df


# --------------------------------------------------------------------------- subgrupos

def age_band(age) -> pd.Series:
    a = pd.to_numeric(pd.Series(age), errors="coerce")
    a = a.where((a >= 0) & (a <= 100))
    return pd.cut(a, AGE_BINS, right=False, labels=AGE_LABELS).astype(object)


def box_features(labels: pd.DataFrame, size: int = 1024) -> pd.DataFrame:
    """Número de caixas e fração da área da imagem coberta pela união das caixas."""
    pos = labels[labels.Target == 1]
    rows = []
    for pid, g in pos.groupby("patientId"):
        m = np.zeros((size, size), bool)
        for x, y, w, h in g[["x", "y", "width", "height"]].to_numpy(float):
            x0, y0 = int(max(x, 0)), int(max(y, 0))
            m[y0:int(min(y + h, size)), x0:int(min(x + w, size))] = True
        rows.append({"patientId": pid, "n_boxes": len(g), "box_area_frac": m.mean()})
    return pd.DataFrame(rows)


def _members(groups):
    codes = pd.factorize(pd.Series(np.asarray(groups)), sort=True)[0]
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)


def bootstrap_indices(groups, n_boot: int = 2000, seed: int = 42):
    """Mesmos índices para todos os modelos e estratos (pareamento)."""
    members = _members(groups)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        yield np.concatenate([members[k] for k in pick])


def _stratum_metrics(y, s, preds, sel_pos, sel_neg):
    """AUC (escore médio) e sens/espec (média entre sementes) no estrato."""
    yp, yn = y[sel_pos], y[sel_neg]
    out = {"n_pos": int(sel_pos.sum()), "n_neg": int(sel_neg.sum())}
    if out["n_pos"] and out["n_neg"]:
        keep = sel_pos | sel_neg
        out["auc_roc"] = roc_auc_score(y[keep], s[keep])
    else:
        out["auc_roc"] = np.nan
    out["sensitivity"] = float(np.mean([p[sel_pos].mean() for p in preds])) if out["n_pos"] else np.nan
    out["specificity"] = float(np.mean([1 - p[sel_neg].mean() for p in preds])) if out["n_neg"] else np.nan
    return out


def stratum_masks(meta: pd.DataFrame) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(variável, nível, máscara de positivos, máscara de negativos) por estrato."""
    y = meta.y_true.to_numpy().astype(bool)
    out = [("todos", "todos", y, ~y)]
    for var in ["view", "sex", "age_band"]:
        for lvl in sorted(meta[var].dropna().unique()):
            m = (meta[var] == lvl).to_numpy()
            out.append((var, str(lvl), y & m, ~y & m))
    for var in ["n_boxes_cat", "box_area_cat"]:
        for lvl in sorted(meta.loc[y, var].dropna().unique()):
            m = (meta[var] == lvl).to_numpy()
            out.append((var, str(lvl), y & m, ~y))  # positivos do estrato x todos os negativos
    return out


def subgroup_table(meta: pd.DataFrame, scores: dict, preds: dict, n_boot: int = 2000,
                   seed: int = 42, diffs=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Métricas por estrato com IC 95% (bootstrap de pacientes) e diferenças pareadas entre modelos.

    `scores[model]`: escore médio das sementes (alinhado a `meta`);
    `preds[model]`: lista de y_pred por semente; `diffs`: pares (a, b) para a - b no estrato.
    """
    y = meta.y_true.to_numpy().astype(int)
    strata = stratum_masks(meta)
    groups = meta.group.astype(str).to_numpy()
    point = {}
    for var, lvl, mp, mn in strata:
        for mdl in scores:
            point[(var, lvl, mdl)] = _stratum_metrics(y, scores[mdl], preds[mdl], mp, mn)
    boots = {k: [] for k in point}
    dboots = {(var, lvl, a, b): [] for var, lvl, _, _ in strata for a, b in diffs}
    for idx in bootstrap_indices(groups, n_boot, seed):
        yb = y[idx]
        for var, lvl, mp, mn in strata:
            vals = {}
            for mdl in scores:
                r = _stratum_metrics(yb, scores[mdl][idx], [p[idx] for p in preds[mdl]], mp[idx], mn[idx])
                boots[(var, lvl, mdl)].append(r)
                vals[mdl] = r
            for a, b in diffs:
                dboots[(var, lvl, a, b)].append({m: vals[a][m] - vals[b][m]
                                                 for m in ("auc_roc", "sensitivity", "specificity")})
    rows = []
    for (var, lvl, mdl), pt in point.items():
        bd = pd.DataFrame(boots[(var, lvl, mdl)])
        row = {"variavel": var, "nivel": lvl, "modelo": mdl, "n_pos": pt["n_pos"], "n_neg": pt["n_neg"]}
        for m in ("auc_roc", "sensitivity", "specificity"):
            row[m] = pt[m]
            row[f"{m}_low"], row[f"{m}_high"] = bd[m].quantile([.025, .975]).to_numpy()
        rows.append(row)
    drows = []
    for (var, lvl, a, b), lst in dboots.items():
        bd = pd.DataFrame(lst)
        for m in ("auc_roc", "sensitivity", "specificity"):
            d = bd[m].dropna().to_numpy()
            pa, pb = point[(var, lvl, a)][m], point[(var, lvl, b)][m]
            p = 2 * min((d <= 0).mean(), (d >= 0).mean()) if len(d) else np.nan
            drows.append({"variavel": var, "nivel": lvl, "comparacao": f"{a}-{b}", "metrica": m,
                          "dif": pa - pb, "ic_low": np.quantile(d, .025) if len(d) else np.nan,
                          "ic_high": np.quantile(d, .975) if len(d) else np.nan,
                          "p_bootstrap": min(p, 1.0)})
    return pd.DataFrame(rows), pd.DataFrame(drows)


def interaction_table(meta: pd.DataFrame, scores: dict, var: str, a: str, b: str,
                      n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """AUC(nível a) - AUC(nível b) da variável `var`, por modelo, com IC por bootstrap de pacientes."""
    y = meta.y_true.to_numpy().astype(int)
    ma, mb = (meta[var] == a).to_numpy(), (meta[var] == b).to_numpy()
    groups = meta.group.astype(str).to_numpy()
    rows = []
    for mdl, s in scores.items():
        pt = roc_auc_score(y[ma], s[ma]) - roc_auc_score(y[mb], s[mb])
        ds = []
        for idx in bootstrap_indices(groups, n_boot, seed):
            ia, ib = idx[ma[idx]], idx[mb[idx]]
            ds.append(roc_auc_score(y[ia], s[ia]) - roc_auc_score(y[ib], s[ib]))
        ds = np.array(ds)
        rows.append({"modelo": mdl, "contraste": f"{a}-{b}", "dif_auc": pt,
                     "ic_low": np.quantile(ds, .025), "ic_high": np.quantile(ds, .975)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- erros

def majority_pred(preds: list) -> np.ndarray:
    return (np.mean(preds, axis=0) >= 0.5).astype(int)


def error_rates(meta: pd.DataFrame, preds: dict, by: str) -> pd.DataFrame:
    """Taxa de FN entre positivos e de FP entre negativos por nível de `by` (voto das sementes)."""
    rows = []
    y = meta.y_true.to_numpy().astype(int)
    for mdl, plist in preds.items():
        yp = majority_pred(plist)
        for lvl, g in meta.groupby(by, dropna=True):
            idx = g.index.to_numpy()
            pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
            rows.append({"modelo": mdl, "variavel": by, "nivel": lvl,
                         "n_pos": len(pos), "taxa_fn": (1 - yp[pos]).mean() if len(pos) else np.nan,
                         "n_neg": len(neg), "taxa_fp": yp[neg].mean() if len(neg) else np.nan})
    return pd.DataFrame(rows)


def error_overlap(y, preds: dict) -> pd.DataFrame:
    """Quantos modelos erram cada imagem: distribuição separada para FN e FP."""
    y = np.asarray(y).astype(int)
    wrong = np.array([majority_pred(p) != y for p in preds.values()])
    k = wrong.sum(0)
    rows = []
    for cls, name in [(1, "FN"), (0, "FP")]:
        sel = y == cls
        for j in range(len(preds) + 1):
            rows.append({"tipo": name, "n_modelos_errando": j, "n_imagens": int((k[sel] == j).sum()),
                         "fracao_da_classe": float((k[sel] == j).mean())})
    return pd.DataFrame(rows)


def select_typical_errors(meta: pd.DataFrame, score: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    """Casos de erro TÍPICOS (não os extremos da figura de casos), regra fixada antes dos mapas.

    FN: em cada tercil de área de caixa, o FN de escore mais próximo da mediana
    dos FN daquele tercil. FP: em cada classe de negativo do RSNA ("Normal" e
    "No Lung Opacity / Not Normal") x incidência (AP, PA), o FP de escore mais
    próximo da mediana dos FP daquela célula. Empates: menor patientId.
    """
    m = meta.assign(score=score, pred=pred)
    out = []
    fn = m[(m.y_true == 1) & (m.pred == 0)]
    for lvl, g in fn.groupby("box_area_cat"):
        g = g.assign(d=(g.score - g.score.median()).abs()).sort_values(["d", "patientId"])
        out.append(g.iloc[0].to_dict() | {"categoria": "FN", "celula": f"area {lvl}"})
    fp = m[(m.y_true == 0) & (m.pred == 1)]
    for (cls, view), g in fp.groupby(["class", "view"]):
        g = g.assign(d=(g.score - g.score.median()).abs()).sort_values(["d", "patientId"])
        out.append(g.iloc[0].to_dict() | {"categoria": "FP", "celula": f"{cls} / {view}"})
    cols = ["categoria", "celula", "patientId", "group", "y_true", "score", "view", "sex", "age",
            "class", "n_boxes", "box_area_frac"]
    return pd.DataFrame(out)[cols]
