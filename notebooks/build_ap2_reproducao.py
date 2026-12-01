"""Gera notebooks/ap2_reproducao_pesos.ipynb (sem saídas).

O notebook é a fonte entregue; este script só existe para manter o .ipynb
revisável no git. Uso: python notebooks/build_ap2_reproducao.py
"""
from pathlib import Path

import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# AP2: reprodução das tabelas e figuras a partir dos pesos publicados

Este notebook atende à Seção 7 do enunciado: **regenera as tabelas e figuras do artigo a partir dos pesos
treinados, sem retreinar**. Pesos: Kaggle Dataset público
[`erikholanda/ap2-rsna-pneumonia-weights`](https://www.kaggle.com/datasets/erikholanda/ap2-rsna-pneumonia-weights)
(ResNet50-IN1k, DINOv2 ViT-B/14 e XRV DenseNet121-CheXpert, ajuste fino `cosine_llrd` + aumento `main`,
sementes 42, 43 e 44).

**Como rodar (Kaggle):** *Add Input* → competição `rsna-pneumonia-detection-challenge` e dataset
`erikholanda/ap2-rsna-pneumonia-weights` (e, para regenerar a ablação, `erikholanda/ap2-rsna-pneumonia-weights-ablation`); acelerador GPU T4; Internet ligada (clona o repositório e instala
`timm`/`torchxrayvision`). *Run All*. Tempo esperado numa T4: ~25 min (cache das imagens ~5 min, inferência
~3 min, bootstrap ~12 min em CPU, explicabilidade ~3 min). Fora do Kaggle, defina `AP2_DATA_DIR` (pasta com
`stage_2_train_images/` e `stage_2_train_labels.csv`) e `AP2_WEIGHTS_DIR`.

## O que é regenerado e o que é lido

| Item do artigo | Origem neste notebook |
| --- | --- |
| Escores de validação e teste dos 3 modelos de ajuste fino × 3 sementes | **Regenerado dos pesos** (inferência) |
| Limiar de Youden (validação), métricas por semente, média ± DP, IC 95% (bootstrap por paciente NIH) | **Regenerado** a partir dos escores acima |
| Diferenças pareadas entre modelos de ajuste fino | **Regenerado** |
| Diferenças pareadas contra RF (TP1) e sondas lineares | Ajuste fino **regenerado**; RF e sondas **lidos** de `results/` (o RF e a cabeça da sonda exigem treino; os pesos publicados são só do ajuste fino) |
| Tabelas de ablação (agendador, LLRD, aumento) | **Regenerado dos pesos** para cada variante cujos pesos estão no dataset e reproduzem a execução salva; as demais (por exemplo, checagens de LR sem pesos) são **lidas** de `predictions_test.csv`, com métricas e IC recalculados. A coluna `origem` da tabela diz qual. A configuração principal entra regenerada |
| Grad-CAM: pointing game e energia na caixa, todos os 1.324 positivos do teste | **Regenerado dos pesos** (semente 42) |
| Figura de casos (Grad-CAM dos 3 modelos, IG com base borrada e rollout do DINOv2 FT) | **Regenerado dos pesos**; a coluna *DINOv2 congelado* vem dos mapas salvos (a sonda não tem pesos publicados) |
| IG em todos os positivos, cascata de randomização, figuras `fig_pointing` e `fig_randomizacao` | **Lidos** de `results/ap2_explain/` (2,1 h de GPU; a parte barata do mesmo cálculo é regenerada acima e conferida) |

Toda saída regenerada é comparada com o valor publicado em `results/` (a fonte das tabelas em `docs/`), com as
tolerâncias de `rsna_baseline.reproduce.TOL`. A reprodução não é bit a bit: os pesos de ResNet50 e DINOv2
foram salvos em fp16 e os do XRV tiveram a BN de `norm0` reestimada (`docs/ap2_pesos.md`), enquanto as
predições publicadas vieram dos modelos em memória.
""")

code(r"""
import os, sys, glob, json, subprocess, time, importlib.util
from pathlib import Path

T0 = time.time()
REPO_URL = "https://github.com/erik-hp/ap1-rsna-pneumonia-baseline.git"
REPO_REF = os.environ.get("AP2_REPO_REF", "main")   # ramo, tag ou commit
N_BOOT = int(os.environ.get("AP2_N_BOOT", 2000))  # 2000 = publicado; menos só para teste rápido
RUN_EXPLAIN = True     # seção de explicabilidade (GPU recomendada)
IG_STEPS = 32          # igual ao publicado (X4)
KAGGLE = Path("/kaggle/input").exists()
OUT = Path(os.environ.get("AP2_OUT", "/kaggle/working/reproducao" if KAGGLE else "reproducao_out"))
OUT.mkdir(parents=True, exist_ok=True)


def find_repo():
    cands = [Path(os.environ["AP2_REPO_DIR"])] if os.environ.get("AP2_REPO_DIR") else []
    cands += [Path.cwd(), Path.cwd().parent]
    for c in cands:
        if (c / "src/rsna_baseline/reproduce.py").exists():
            return c.resolve()
    return None


REPO = find_repo()
if REPO is None:
    REPO = Path("/kaggle/tmp/ap2_repo" if KAGGLE else "ap2_repo").resolve()
    if not REPO.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "fetch", "-q", "origin", REPO_REF], check=False)
    subprocess.run(["git", "-C", str(REPO), "checkout", "-q", REPO_REF], check=True)
COMMIT = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("repositório:", REPO, "commit:", COMMIT)

for mod, pip_args in (("timm", ["timm==1.0.31"]), ("torchxrayvision", ["--no-deps", "torchxrayvision==1.5.7"])):
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pip_args], check=True)
sys.path.insert(0, str(REPO / "src"))
""")

code(r"""
import numpy as np
import pandas as pd
import torch
from IPython.display import Image, display

from rsna_baseline import explain as X
from rsna_baseline import reproduce as R
from rsna_baseline.dl_data import build_image_cache
from rsna_baseline.evaluation import classification_metrics
from rsna_baseline.splits import check_split

pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 60)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("dispositivo:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", "| torch", torch.__version__)


def locate(env, pattern, up):
    if os.environ.get(env):
        return Path(os.environ[env])
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} não encontrado: anexe o input ou defina {env}")
    p = Path(hits[0])
    for _ in range(up):
        p = p.parent
    return p


DATA_DIR = locate("AP2_DATA_DIR", "stage_2_train_labels.csv", 1)
WEIGHTS_ROOT = locate("AP2_WEIGHTS_DIR", "dinov2_vitb14_ft_cosine_llrd_main/weights_seed42.pt", 2)
RES = REPO / "results"
try:  # pesos das variantes da ablação (dataset erikholanda/ap2-rsna-pneumonia-weights-ablation), opcional
    ABL_WEIGHTS_ROOT = locate("AP2_ABL_WEIGHTS_DIR", "dinov2_vitb14_ft_cosine_llrd_alt/weights_seed42.pt", 2)
except FileNotFoundError:
    ABL_WEIGHTS_ROOT = None
print("dados:", DATA_DIR, "\npesos:", WEIGHTS_ROOT, "\npesos da ablação:", ABL_WEIGHTS_ROOT)
""")

md(r"""
## 1. Integridade dos pesos

`SHA256SUMS.txt` do dataset publicado (cópia em `results/ap2_finetune/public_weights/` no repositório).
""")

code(r"""
sha = [R.check_sha256(r / "SHA256SUMS.txt").assign(dataset=r.name)
       for r in (WEIGHTS_ROOT, ABL_WEIGHTS_ROOT) if r is not None and (r / "SHA256SUMS.txt").exists()]
sha = pd.concat(sha, ignore_index=True) if sha else pd.DataFrame(columns=["file", "ok", "dataset"])
display(sha)
assert len(sha) == 0 or sha.ok.all(), "SHA-256 divergente: pesos corrompidos ou de outra versão"
""")

md(r"""
## 2. Partição e imagens

Mesma partição fixa da AP2 (`splits/rsna_patient_split_seed42.csv`, 70/10/20 agrupada por paciente NIH) e o
mesmo pré-processamento do treino (`dl_data.dicom_to_uint8`: percentis 1/99, 224×224 por área, uint8).
Só validação e teste são carregados.
""")

code(r"""
split = pd.read_csv(REPO / "splits/rsna_patient_split_seed42.csv", dtype={"patientId": str, "nih_patient_id": str})
check_split(split)
split = split.sort_values("patientId").reset_index(drop=True)
va = split[split.split == "val"].reset_index(drop=True)
te = split[split.split == "test"].reset_index(drop=True)
display(split.groupby("split").agg(imagens=("patientId", "size"), pacientes_nih=("nih_patient_id", "nunique"),
                                    positivos=("Target", "sum")))

cache = Path("/kaggle/tmp/ap2_cache" if KAGGLE else OUT / "cache")
t = time.time()
imgs, fails = build_image_cache(va.patientId.tolist() + te.patientId.tolist(), DATA_DIR / "stage_2_train_images",
                                cache / "rsna_valtest_224_uint8.npy", 224, n_jobs=-1)
assert len(fails) == 0, fails
images = torch.from_numpy(np.array(imgs)).to(DEV)
img_va, img_te = images[:len(va)], images[len(va):]
y_va, y_te, grp_te = va.Target.to_numpy(), te.Target.to_numpy(), te.nih_patient_id.to_numpy()
print(f"cache {tuple(images.shape)} em {time.time() - t:.0f}s")
""")

md(r"""
## 3. Inferência a partir dos pesos (regenerado)

Mesma rotina de inferência do treino (`finetune.predict`: autocast fp16 na GPU). Nenhum parâmetro é atualizado.
""")

code(r"""
from rsna_baseline.explain import load_finetuned, nonfinite_bn

# Cache opcional de escores pela SHA-256 dos pesos (AP2_SCORE_CACHE: pastas separadas por ":").
# Serve para dividir a inferência em várias sessões de CPU; o cache só é aceito para o
# mesmo arquivo de pesos e a mesma ordem de imagens.
SCORE_CACHE = [Path(p) for p in os.environ.get("AP2_SCORE_CACHE", "").split(":") if p]
SCORE_CACHE += sorted({Path(p).parent for p in glob.glob("/kaggle/input/**/score_cache/*.npz", recursive=True)})
IDS_HASH = R.ids_digest(va.patientId.tolist() + te.patientId.tolist())
score_origin = []


def scores_from_weights(arch, path, keep=False):
    holder = {}

    def compute():
        m = load_finetuned(arch, path, DEV)
        assert not nonfinite_bn(m), path
        holder["m"] = m
        return R.predict_uint8(m, img_va), R.predict_uint8(m, img_te)

    t = time.time()
    v, s, origin = R.cached_scores(path, compute, SCORE_CACHE, OUT / "score_cache", IDS_HASH)
    score_origin.append({"pesos": str(Path(path).relative_to(Path(path).parents[1])), "origem": origin,
                         "segundos": round(time.time() - t)})
    m = holder.get("m")
    if keep and m is None:
        m = load_finetuned(arch, path, DEV)
    elif not keep:
        m = None
    return v, s, m


val_s, test_s, models42 = {}, {}, {}
for key, (arch, config) in R.FT_MODELS.items():
    val_s[key], test_s[key] = {}, {}
    for seed in R.SEEDS:
        val_s[key][seed], test_s[key][seed], m = scores_from_weights(
            arch, R.find_weights(WEIGHTS_ROOT, config, seed), keep=(seed == 42))
        if seed == 42:
            models42[key] = m
    pd.DataFrame({"patientId": te.patientId, "group": grp_te, "y_true": y_te,
                  **{f"y_score_seed{s}": test_s[key][s] for s in R.SEEDS}}).to_csv(OUT / f"pred_regen_{key}.csv", index=False)
display(pd.DataFrame(score_origin))
if DEV == "cuda":
    torch.cuda.empty_cache()
""")

md(r"""
### 3.1 Fidelidade: escores regenerados × `predictions_test.csv` publicados

O limiar regenerado é o de Youden na validação com os escores regenerados; o publicado vem de `metrics_by_seed.csv`.
""")

code(r"""
fid_rows, per_seed, thr, preds = [], {}, {}, {}
for key, (arch, config) in R.FT_MODELS.items():
    per_seed[key], thr[key], preds[key] = R.evaluate_seeds(y_va, val_s[key], y_te, test_s[key])
    _, ref_s, _ = R.predictions_from_csv(RES / "ap2_finetune" / config / "predictions_test.csv", te.patientId)
    ref_thr = pd.read_csv(RES / "ap2_finetune" / config / "metrics_by_seed.csv").set_index("seed").threshold
    for seed in R.SEEDS:
        fid_rows.append({"modelo": key, "seed": seed,
                         **R.fidelity(test_s[key][seed], ref_s[seed], thr[key][seed], ref_thr[seed])})
fid = pd.DataFrame(fid_rows)
fid["ok"] = fid.spearman >= R.TOL["spearman_min"]
display(fid.round(5))
""")

md(r"""
## 4. Tabela principal (ajuste fino regenerado; RF e sondas lidos)

Média das 3 sementes, IC 95% por bootstrap de pacientes NIH (2.000 reamostragens, semente 42; mesmo estimador e
mesmas reamostragens dos baselines e das sondas, por isso as diferenças da Seção 5 são pareadas).
""")

code(r"""
t = time.time()
summ, boots = {}, {}
for key, (arch, config) in R.FT_MODELS.items():
    s, b = R.bootstrap_summary(y_te, test_s[key], preds[key], grp_te, per_seed[key], n_boot=N_BOOT, seed=42)
    s.insert(0, "config", config)
    summ[key], boots[key] = s, b
    b.to_csv(OUT / f"bootstrap_regen_{key}.csv", index=False)
print(f"bootstrap em {time.time() - t:.0f}s")

pub = pd.read_csv(RES / "ap2_finetune/summary.csv")
cmp_main = R.compare_summary(pd.concat(summ.values()), pub)
display(cmp_main[["config", "metric", "mean_regen", "mean_pub", "ci95_low_regen", "ci95_low_pub",
                  "ci95_high_regen", "ci95_high_pub", "max_abs_diff", "ok"]].round(4))
""")

code(r"""
# RF (TP1 retreinado na partição da AP2) e sondas lineares: LIDOS de results/ (exigem treino)
rf = pd.read_csv(RES / "ap2_baselines/summary_test.csv").query("config == 'hog_lbp_random_forest'")
lp = pd.read_csv(RES / "ap2_linear_probe/summary.csv")
table = R.paper_table({
    "HOG+LBP + RF (lido)": rf,
    "ResNet50 congelado (lido)": lp[lp.config == "resnet50_in1k"],
    "DINOv2 congelado (lido)": lp[lp.config == "dinov2_vitb14"],
    "ResNet50 ajuste fino (regenerado)": summ["resnet_ft"],
    "XRV DenseNet121-CheXpert ajuste fino (regenerado)": summ["xrv_ft"],
    "DINOv2 ajuste fino (regenerado)": summ["dino_ft"],
})
seeds_tab = pd.concat([d.assign(modelo=k) for k, d in per_seed.items()])[
    ["modelo", "seed", "threshold", "auc_roc", "auc_pr", "sensitivity", "specificity", "f1", "balanced_accuracy"]]
table.to_csv(OUT / "tabela_principal.csv", index=False)
seeds_tab.to_csv(OUT / "metricas_por_semente_regen.csv", index=False)
display(table)
display(seeds_tab.round(4))
""")

md(r"""
## 5. Diferenças pareadas (bootstrap pareado por paciente NIH)

Linha *i* de cada `bootstrap_test.csv` é a mesma reamostragem de pacientes; a diferença linha a linha dá o IC
95% pareado e o p bilateral. Ajuste fino **regenerado**; RF e sondas **lidos**.
""")

code(r"""
boots_all = dict(boots)
boots_all["rf"] = pd.read_csv(RES / "ap2_baselines/bootstrap_test_hog_lbp_random_forest.csv")
boots_all["resnet_lp"] = pd.read_csv(RES / "ap2_linear_probe/resnet50_in1k/bootstrap_test.csv")
boots_all["dino_lp"] = pd.read_csv(RES / "ap2_linear_probe/dinov2_vitb14/bootstrap_test.csv")
pub_pd = pd.read_csv(RES / "ap2_finetune/paired_differences.csv")
pairs = [tuple(c.split("-")) for c in pub_pd.comparacao.unique()]
pd_regen = R.paired_differences(boots_all, pairs)
pd_regen.to_csv(OUT / "diferencas_pareadas_regen.csv", index=False)
cmp_pd = R.compare_paired(pd_regen, pub_pd)
display(cmp_pd[cmp_pd.metrica == "auc_roc"][["comparacao", "dif_media_regen", "ic_low_regen", "ic_high_regen",
                                              "dif_media_pub", "ic_low_pub", "ic_high_pub", "ok"]])
display(cmp_pd[~cmp_pd.ok])
""")

md(r"""
## 6. Ablações (regeneradas dos pesos quando publicados; senão, lidas)

Para cada execução de ablação salva em `results/ap2_ablation/**/predictions_test.csv`, o notebook procura no dataset
de pesos `<config>/weights_seed<k>.pt` de todas as suas sementes. Se existirem e os escores regenerados
reproduzirem os salvos (Spearman ≥ `TOL["spearman_min"]` em todas as sementes), a execução é **regenerada**:
escores de validação e teste, limiar de Youden na validação, métricas e IC. Se não houver pesos, ou se os pesos
publicados forem de outra execução com o mesmo nome de configuração (por exemplo, outra LR), a execução é **lida**:
métricas e IC recalculados das predições salvas. A coluna `origem` da tabela diz qual caso se aplica, e todo
conjunto de pesos de ablação publicado precisa corresponder a alguma execução salva. A configuração principal
(`cosine_llrd` + `main`) entra com os escores regenerados da Seção 3, e as diferenças pareadas usam as mesmas
sementes dos dois lados.
""")

code(r"""
ABL = RES / "ap2_ablation"
SHORT = {"constant_main": "constant", "cosine_main": "cosine", "cosine_llrd_none": "none", "cosine_llrd_alt": "alt"}


def short_name(p):
    rel = p.parent.relative_to(ABL)
    base = SHORT.get(rel.name.replace("dinov2_vitb14_ft_", ""), rel.name)
    return base if len(rel.parts) == 1 else f"{base}@{'/'.join(rel.parts[:-1])}"


abl_summ, abl_boot, abl_rows, abl_fid = {}, {}, [], []
main_boot_cache, infer_cache = {}, {}
ARCHS = {"dinov2_vitb14": "dinov2_vitb14", "resnet50_in1k": "resnet50_in1k", "xrv_densenet121_chex": "xrv_densenet121_chex"}


def ablation_weights(config, seeds):
    if ABL_WEIGHTS_ROOT is None:
        return None
    hits = {}
    for k in seeds:
        h = sorted(glob.glob(str(ABL_WEIGHTS_ROOT / "**" / config / f"weights_seed{k}.pt"), recursive=True))
        if len(h) != 1:
            return None
        hits[k] = h[0]
    return hits


def infer(path, arch):
    if path not in infer_cache:
        v, t_, _ = scores_from_weights(arch, path)
        infer_cache[path] = (v, t_)
        if DEV == "cuda":
            torch.cuda.empty_cache()
    return infer_cache[path]


t = time.time()
for p in sorted(ABL.glob("**/predictions_test.csv")):
    name, config = short_name(p), p.parent.name
    _, s, pr = R.predictions_from_csv(p, te.patientId)
    seeds = tuple(sorted(s))
    origem = "lido"
    w = ablation_weights(config, seeds)
    if w is not None:
        arch = next(a for a in ARCHS if config.startswith(a))
        vs, ts = {}, {}
        for k in seeds:
            vs[k], ts[k] = infer(w[k], arch)
        rho = {k: R.fidelity(ts[k], s[k], 0.5, 0.5)["spearman"] for k in seeds}
        match = min(rho.values()) >= R.TOL["spearman_min"]
        abl_fid += [{"variante": name, "config": config, "seed": k, "spearman": rho[k], "pesos": w[k],
                     "corresponde": match} for k in seeds]
        if match:
            origem = "regenerado"
            ps, _, pr = R.evaluate_seeds(y_va, vs, y_te, ts)
            s = ts
    if origem == "lido":
        ps = pd.DataFrame([{"seed": k, **classification_metrics(y_te, s[k], pr[k])} for k in seeds])
    summ_a, b = R.bootstrap_summary(y_te, s, pr, grp_te, ps, n_boot=N_BOOT, seed=42)
    summ_a.insert(0, "config", config)
    abl_summ[name], abl_boot[name] = summ_a, b
    if seeds not in main_boot_cache:  # principal regenerada, restrita às mesmas sementes
        main_boot_cache[seeds] = R.bootstrap_summary(
            y_te, {k: test_s["dino_ft"][k] for k in seeds}, {k: preds["dino_ft"][k] for k in seeds}, grp_te,
            per_seed["dino_ft"][per_seed["dino_ft"].seed.isin(seeds)], n_boot=N_BOOT, seed=42)[1]
    abl_rows.append({"variante": name, "sementes": ",".join(map(str, seeds)), "origem": origem,
                     "arquivo": str(p.relative_to(REPO))})
abl_fid = pd.DataFrame(abl_fid, columns=["variante", "config", "seed", "spearman", "pesos", "corresponde"])
# todo conjunto de pesos de ablação publicado precisa corresponder a alguma execução salva
pub_sets = set() if ABL_WEIGHTS_ROOT is None else {
    Path(f).parent.name for f in glob.glob(str(ABL_WEIGHTS_ROOT / "**" / "weights_seed*.pt"), recursive=True)}
pub_sets -= {c for _, c in R.FT_MODELS.values()}
cmp_abl_w = pd.DataFrame([{"pesos_publicados": c,
                           "ok": bool(abl_fid[(abl_fid.config == c) & abl_fid.corresponde].shape[0])}
                          for c in sorted(pub_sets)], columns=["pesos_publicados", "ok"])
display(abl_fid.drop(columns="pesos").round(6))
display(pd.DataFrame(score_origin))
display(cmp_abl_w)
print(f"ablações: {len(abl_summ)} configurações em {time.time() - t:.0f}s")

abl_pub = pd.read_csv(ABL / "summary.csv")
top = [s for n, s in abl_summ.items() if "@" not in n and s.config.iloc[0] in set(abl_pub.config)]
cmp_abl = R.compare_summary(pd.concat(top), abl_pub)
abl_table = R.paper_table({**{f"{k} ({r['origem']})": v for (k, v), r in zip(abl_summ.items(), abl_rows)},
                           "cosine_llrd + main, principal (regenerado)": summ["dino_ft"]})
abl_table.insert(1, "sementes", [r["sementes"] for r in abl_rows] + [",".join(map(str, R.SEEDS))])
abl_table.to_csv(OUT / "tabela_ablacao.csv", index=False)
display(abl_table)
display(cmp_abl[["config", "metric", "mean_regen", "mean_pub", "max_abs_diff", "ok"]].round(4))
""")

code(r"""
abl_boots = dict(abl_boot)
pairs_abl = []
for r in abl_rows:
    seeds = tuple(int(x) for x in r["sementes"].split(","))
    mname = "main" if seeds == tuple(R.SEEDS) else f"main[{r['sementes']}]"
    abl_boots[mname] = main_boot_cache[seeds]
    pairs_abl.append((mname, r["variante"]))
for a, b in (("cosine", "constant"), ("alt", "none")):
    if a in abl_boots and b in abl_boots:
        pairs_abl.append((a, b))
pd_abl = R.paired_differences(abl_boots, pairs_abl)
pd_abl.to_csv(OUT / "diferencas_pareadas_ablacao_regen.csv", index=False)
cmp_pd_abl = R.compare_paired(pd_abl, pd.read_csv(ABL / "paired_differences.csv"))
display(pd_abl[pd_abl.metrica.isin(["auc_roc", "auc_pr"])])
display(cmp_pd_abl[["comparacao", "metrica", "dif_media_regen", "dif_media_pub", "max_abs_diff", "ok"]])
""")

md(r"""
## 7. Explicabilidade

### 7.1 Grad-CAM nos 1.324 positivos do teste (regenerado dos pesos, semente 42)

Protocolo X3, X6–X9 (`src/rsna_baseline/explain.py`): Grad-CAM no último estágio, reamostrado para 224×224;
acerto do pointing game, energia dentro da caixa e IoU da região ≥ 0,5·máx; IC por paciente NIH. Referências:
acaso uniforme (fração de área) e o mapa *a priori* (média das caixas GT do treino).
""")

code(r"""
EXPL = RES / "ap2_explain"
NAMES = {"resnet_ft": "resnet50_ft", "xrv_ft": "xrv_ft", "dino_ft": "dinov2_ft"}  # nomes de results/ap2_explain
loc_pub = pd.read_csv(EXPL / "localization_summary.csv")
cmp_loc = pd.DataFrame(columns=["ok"])
if RUN_EXPLAIN:
    labels = pd.read_csv(DATA_DIR / "stage_2_train_labels.csv")
    boxes = {pid: g[["x", "y", "width", "height"]].to_numpy(float)
             for pid, g in labels[labels.Target == 1].groupby("patientId")}
    pos = np.where(y_te == 1)[0]
    masks = {i: X.box_mask(boxes[te.patientId[i]]) for i in pos}
    prior = np.mean([X.box_mask(boxes[p]) for p in split[(split.split == "train") & (split.Target == 1)].patientId], axis=0)
    for m in models42.values():
        m.float()
        for p in m.parameters():
            p.requires_grad_(False)
    t = time.time()
    loc_rows = []
    for key, m in models42.items():
        for i0 in range(0, len(pos), 32):
            ii = pos[i0:i0 + 32]
            cam = X.upsample(X.gradcam(m, (img_te[ii].float() / 255).unsqueeze(1))[0]).cpu().numpy()
            for j, i in enumerate(ii):
                s42 = test_s[key][42][i]
                loc_rows.append({"model": NAMES[key], "method": "gradcam", "patientId": te.patientId[i],
                                 "group": grp_te[i], "score": s42, "y_pred": int(s42 >= thr[key][42]),
                                 **X.localization_metrics(cam[j], masks[i])})
    for i in pos:
        loc_rows.append({"model": "prior_treino", "method": "prior", "patientId": te.patientId[i], "group": grp_te[i],
                         "score": np.nan, "y_pred": np.nan, **X.localization_metrics(prior, masks[i])})
    loc = pd.DataFrame(loc_rows)
    loc_summ, _ = X.summarize_localization(loc)
    loc_summ.to_csv(OUT / "localizacao_gradcam_regen.csv", index=False)
    print(f"Grad-CAM em {len(pos)} positivos x {len(models42)} modelos: {time.time() - t:.0f}s")
    cmp_loc = loc_summ.merge(loc_pub, on=["model", "method", "metric"], suffixes=("_regen", "_pub"))
    cmp_loc["max_abs_diff"] = np.max([np.abs(cmp_loc[f"{c}_regen"] - cmp_loc[f"{c}_pub"])
                                      for c in ("mean", "ci95_low", "ci95_high")], axis=0)
    cmp_loc["ok"] = cmp_loc.max_abs_diff <= R.TOL["pointing"]
    display(cmp_loc[["model", "method", "metric", "mean_regen", "ci95_low_regen", "ci95_high_regen",
                     "mean_pub", "max_abs_diff", "ok"]].round(3))
""")

md(r"""
### 7.2 Tabela de localização do artigo

Linhas de Grad-CAM e *a priori*: regeneradas acima. IG (bases preta e borrada) e rollout em todos os positivos:
**lidos** de `results/ap2_explain/localization_summary.csv` (2,1 h de GPU no kernel `ap2-explain`).
""")

code(r"""
loc_tab = loc_pub[loc_pub.metric.isin(["hit", "energy_in", "hit=energy_in"])].copy()
loc_tab["origem"] = "lido"
if RUN_EXPLAIN:
    regen = loc_summ[loc_summ.metric.isin(["hit", "energy_in", "hit=energy_in"])].assign(origem="regenerado")
    key = ["model", "method", "metric"]
    loc_tab = pd.concat([regen, loc_tab[~loc_tab.set_index(key).index.isin(regen.set_index(key).index)]])
loc_tab["valor"] = loc_tab.apply(R.fmt_ci, axis=1)
loc_tab = loc_tab.pivot_table(index=["model", "method", "origem"], columns="metric", values="valor", aggfunc="first")
loc_tab.to_csv(OUT / "tabela_localizacao.csv")
display(loc_tab)
""")

md(r"""
### 7.3 Figura de casos (regenerada dos pesos)

Os 15 casos de `selected_cases.csv` foram pré-registrados (X11) a partir das predições publicadas do DINOv2 FT.
Mapas regenerados: Grad-CAM dos três modelos, IG com base borrada (X14, 32 passos) e rollout do DINOv2 FT. A
coluna *DINOv2 congelado* usa os mapas salvos (a sonda não tem pesos publicados). Cada mapa regenerado é
comparado com o salvo em `maps_cases.npz` (Spearman após reamostrar para 224×224).
""")

code(r"""
cmp_maps = pd.DataFrame(columns=["ok"])
if RUN_EXPLAIN:
    cases = pd.read_csv(EXPL / "selected_cases.csv")
    assert (te.patientId.to_numpy()[cases.idx] == cases.patientId).all()
    saved = np.load(EXPL / "maps_cases.npz", allow_pickle=True)
    ci = cases.idx.to_numpy()
    xc = (img_te[ci].float() / 255).unsqueeze(1)

    def small(a):  # 224 -> 112 (média 2x2), o formato salvo pelo run_explain.py
        a = np.asarray(a, dtype=np.float32)
        return a.reshape(a.shape[0], 112, 2, 112, 2).mean(axis=(2, 4)).astype(np.float16)

    new = {k: saved[k] for k in ("images", "patientId", "category", "prior") + tuple(f"boxes_{i}" for i in ci)}
    new.update({k: saved[k] for k in saved.files if k.startswith("dinov2_frozen__")})
    for key, m in models42.items():
        n = NAMES[key]
        new[f"{n}__gradcam"] = X.gradcam(m, xc)[0].cpu().numpy().astype(np.float32)
        attr = torch.cat([X.integrated_gradients(m, xc[j:j + 1], steps=IG_STEPS, baseline=X.blurred_baseline(xc[j:j + 1]))[0]
                          for j in range(len(ci))])
        new[f"{n}__ig_blur"] = small(X.ig_eval_map(attr).cpu().numpy())
        if X.is_vit(m):
            new[f"{n}__rollout"] = X.attention_rollout(m, xc).cpu().numpy().astype(np.float32)
    REGEN_EXPL = OUT / "explain_regen"
    REGEN_EXPL.mkdir(exist_ok=True)
    np.savez_compressed(REGEN_EXPL / "maps_cases.npz", **new)
    cases.to_csv(REGEN_EXPL / "selected_cases.csv", index=False)
    sc = pd.concat([pd.DataFrame({"model": NAMES[k], "method": "gradcam", "patientId": cases.patientId,
                                  "score": test_s[k][42][ci], "y_pred": (test_s[k][42][ci] >= thr[k][42]).astype(int)})
                    for k in models42])
    sc_frozen = pd.read_csv(EXPL / "shortcut_border.csv", usecols=["model", "method", "patientId", "score", "y_pred"])
    sc_frozen = sc_frozen[(sc_frozen.model == "dinov2_frozen") & (sc_frozen.method == "gradcam")
                          & sc_frozen.patientId.isin(cases.patientId)]
    pd.concat([sc, sc_frozen]).to_csv(REGEN_EXPL / "shortcut_border.csv", index=False)

    rows = []
    for name in [k for k in new if "__" in k and not k.startswith("dinov2_frozen")]:
        a = X.upsample(torch.as_tensor(np.asarray(new[name], np.float32))).numpy()
        b = X.upsample(torch.as_tensor(np.asarray(saved[name], np.float32))).numpy()
        rho = [X.map_similarity(a[j], b[j])["spearman"] for j in range(len(ci))]
        rows.append({"mapa": name, "spearman_min": float(np.nanmin(rho)), "spearman_med": float(np.nanmedian(rho))})
    cmp_maps = pd.DataFrame(rows)
    cmp_maps["ok"] = cmp_maps.spearman_min >= R.TOL["map_spearman_min"]
    display(cmp_maps.round(4))
""")

code(r"""
spec = importlib.util.spec_from_file_location("plot_explanations", REPO / "scripts/plot_explanations.py")
PE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PE)
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)


def show(path, width=1000):
    from PIL import Image as PILImage
    im = PILImage.open(path)
    im.thumbnail((1400, 1400))
    prev = path.with_name(path.stem + "_preview.png")
    im.save(prev, optimize=True)
    display(Image(filename=str(prev), width=width))


if RUN_EXPLAIN:
    paper = [("resnet50_ft", "gradcam"), ("xrv_ft", "gradcam"), ("dinov2_ft", "gradcam"), ("dinov2_frozen", "gradcam"),
             ("dinov2_ft", "ig_blur"), ("dinov2_ft", "rollout")]
    PE.fig_cases(REGEN_EXPL, FIG, paper, lambda c: c.groupby("category", sort=False).head(1), "fig_casos_artigo.png", 1.4)
    print("fig_casos_artigo.png (REGENERADA dos pesos; coluna 'DINOv2 congelado' dos mapas salvos)")
    show(FIG / "fig_casos_artigo.png")
""")

md(r"""
### 7.4 Pointing game e randomização em cascata (lidos de resultados salvos)

Ambas dependem do IG em todos os positivos e da cascata de reinicializações (2,1 h de GPU). As figuras são
redesenhadas aqui a partir de `results/ap2_explain/*.csv|npz` com o mesmo `scripts/plot_explanations.py`.
""")

code(r"""
PE.fig_pointing(EXPL, FIG)
PE.fig_randomization(EXPL, FIG)
for f in ("fig_pointing.png", "fig_randomizacao.png"):
    print(f, "(lida de results/ap2_explain)")
    show(FIG / f, 900)
display(pd.read_csv(EXPL / "randomization_summary.csv").query("level == 'ref_outra_imagem'")
        [["model", "method", "spearman0", "ssim"]].round(3))
""")

md(r"""
### 7.5 Comparações estatísticas, subgrupos e erros típicos (`docs/ap2_estatistica.md`)

**Regenerado dos pesos:** DeLong pareado agrupado por paciente NIH (15 pares, Holm), com os escores do ajuste fino
regenerados acima (média das 3 sementes) e RF/sondas lidos; AUC e sensibilidade por subgrupo (estimativa pontual);
Grad-CAM dos 7 casos de erro típicos pré-registrados (`casos_erro_tipicos.csv`) e a figura `fig_erros_tipicos`.
**Lido:** os IC por bootstrap dos subgrupos (`subgrupos.csv`), redesenhados em `fig_subgrupos`.
""")

code(r"""
from rsna_baseline import stats as S

STATS = RES / "ap2_stats"
spec = importlib.util.spec_from_file_location("run_stats", REPO / "scripts/run_stats.py")
RS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RS)
meta = pd.read_csv(STATS / "test_metadata.csv", dtype={"group": str, "n_boxes_cat": str})
pos_te = pd.Series(np.arange(len(te)), index=te.patientId).loc[meta.patientId].to_numpy()
assert (y_te[pos_te] == meta.y_true.to_numpy()).all()
scores_st, preds_st, _ = RS.load(meta)           # publicados (RF e sondas continuam estes)
SHORT = {"resnet_ft": "resnet50_ft", "xrv_ft": "xrv_ft", "dino_ft": "dinov2_ft"}
for key, name in SHORT.items():
    scores_st[name] = np.mean([test_s[key][s][pos_te] for s in R.SEEDS], axis=0)
    preds_st[name] = [preds[key][s][pos_te] for s in R.SEEDS]
names = list(RS.MODELS)
pairs = [(b, a) for i, a in enumerate(names) for b in names[i + 1:]]
dl_new = S.pairwise_delong(meta.y_true.to_numpy(), scores_st, meta.group.to_numpy(), pairs)
dl_pub = pd.read_csv(STATS / "delong_pareado.csv")
cmp_delong = pd.DataFrame({"a": dl_new.a, "b": dl_new.b, "dif_regen": dl_new.dif, "dif_pub": dl_pub.dif,
                           "p_holm_regen": dl_new.p_holm, "p_holm_pub": dl_pub.p_holm})
cmp_delong["ok"] = ((cmp_delong.dif_regen - cmp_delong.dif_pub).abs() <= R.TOL["paired_diff"]) & \
    ((cmp_delong.p_holm_regen < 0.05) == (cmp_delong.p_holm_pub < 0.05))
display(cmp_delong.round(4))

sub_new, _ = S.subgroup_table(meta, {k: scores_st[k] for k in RS.SUBGROUP_MODELS},
                              {k: preds_st[k] for k in RS.SUBGROUP_MODELS}, n_boot=1)
sub_pub = pd.read_csv(STATS / "subgrupos.csv", dtype={"nivel": str})
cmp_sub = sub_new.merge(sub_pub, on=["variavel", "nivel", "modelo"], suffixes=("_regen", "_pub"))
cmp_sub = cmp_sub[cmp_sub.modelo.isin(SHORT.values())][["variavel", "nivel", "modelo", "auc_roc_regen", "auc_roc_pub",
                                                      "sensitivity_regen", "sensitivity_pub"]]
cmp_sub["ok"] = ((cmp_sub.auc_roc_regen - cmp_sub.auc_roc_pub).abs() <= R.TOL["auc"]) & \
    ((cmp_sub.sensitivity_regen - cmp_sub.sensitivity_pub).abs() <= R.TOL["threshold_metric"])
display(cmp_sub[cmp_sub.modelo == "dinov2_ft"].round(4))
""")

code(r"""
cmp_err = pd.DataFrame(columns=["ok"])
if RUN_EXPLAIN:
    cases_e = pd.read_csv(STATS / "casos_erro_tipicos.csv")
    ie = pd.Series(np.arange(len(te)), index=te.patientId).loc[cases_e.patientId].to_numpy()
    xe = (img_te[ie].float() / 255).unsqueeze(1).to(DEV)
    labels_all = pd.read_csv(DATA_DIR / "stage_2_train_labels.csv")
    saved_e = np.load(STATS / "maps_erros.npz", allow_pickle=True)
    new_e = {"images": img_te[ie].cpu().numpy(), "patientId": cases_e.patientId.to_numpy().astype(str),
             "categoria": cases_e.categoria.to_numpy().astype(str), "celula": cases_e.celula.to_numpy().astype(str)}
    for i, p in enumerate(cases_e.patientId):
        b = labels_all[(labels_all.patientId == p) & (labels_all.Target == 1)]
        new_e[f"boxes_{i}"] = b[["x", "y", "width", "height"]].to_numpy(float).reshape(-1, 4)
    rows = []
    for key, m in models42.items():
        n = SHORT[key]
        cam, logit = X.gradcam(m, xe)
        new_e[f"{n}__gradcam"] = cam.cpu().numpy().astype(np.float32)
        new_e[f"{n}__score"] = torch.sigmoid(logit).cpu().numpy()
        new_e[f"{n}__thr"] = np.float32(thr[key][42])
        a = new_e[f"{n}__gradcam"].reshape(len(ie), -1)
        b = saved_e[f"{n}__gradcam"].reshape(len(ie), -1).astype(np.float32)
        rel = np.abs(a - b).max(1) / np.maximum(np.maximum(a.max(1), b.max(1)), 1e-12)
        rows.append({"mapa": f"{n}__gradcam", "dif_rel_max": float(rel.max()),
                     "escore_max_abs_dif": float(np.abs(new_e[f"{n}__score"] - saved_e[f"{n}__score"]).max())})
    cmp_err = pd.DataFrame(rows)
    cmp_err["ok"] = (cmp_err.dif_rel_max <= 0.05) & (cmp_err.escore_max_abs_dif <= 0.02)
    display(cmp_err.round(5))
    REGEN_ST = OUT / "stats_regen"
    REGEN_ST.mkdir(exist_ok=True)
    np.savez_compressed(REGEN_ST / "maps_erros.npz", **new_e)

spec = importlib.util.spec_from_file_location("plot_stats", REPO / "scripts/plot_stats.py")
PS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PS)
PS.fig_subgroups(STATS, FIG)
print("fig_subgrupos.png (IC lidos de results/ap2_stats/subgrupos.csv)")
show(FIG / "fig_subgrupos.png", 900)
if RUN_EXPLAIN:
    PS.fig_error_cases(REGEN_ST, FIG)
    print("fig_erros_tipicos.png (REGENERADA dos pesos)")
    show(FIG / "fig_erros_tipicos.png")
""")

md(r"""
## 8. Resumo da conferência

Cada linha conta os itens dentro da tolerância (`rsna_baseline.reproduce.TOL`). Divergências aparecem listadas
abaixo, com o valor regenerado e o publicado.
""")

code(r"""
checks = R.all_checks({
    "fidelidade dos escores (Spearman)": fid,
    "tabela principal (ajuste fino)": cmp_main,
    "diferenças pareadas (principal)": cmp_pd,
    "ablação: métricas (regeneradas ou recalculadas)": cmp_abl,
    "ablação: pesos publicados correspondem a execuções salvas": cmp_abl_w,
    "ablação: diferenças pareadas": cmp_pd_abl,
    "Grad-CAM: localização": cmp_loc,
    "figura de casos: mapas": cmp_maps,
    "DeLong pareado (Seção 7)": cmp_delong,
    "subgrupos: AUC e sensibilidade": cmp_sub,
    "erros típicos: Grad-CAM": cmp_err,
})
checks.to_csv(OUT / "validacao.csv", index=False)
display(checks)
for name, df in (("principal", cmp_main), ("pareadas", cmp_pd), ("ablação", cmp_abl), ("ablação pareadas", cmp_pd_abl),
                 ("localização", cmp_loc), ("mapas", cmp_maps), ("DeLong", cmp_delong), ("subgrupos", cmp_sub),
                 ("erros típicos", cmp_err)):
    if len(df) and not df.ok.all():
        print("FORA DA TOLERÂNCIA:", name)
        display(df[~df.ok])
print("TODAS AS CONFERÊNCIAS DENTRO DA TOLERÂNCIA" if checks.ok.all() else "HÁ CONFERÊNCIAS FORA DA TOLERÂNCIA")
print(f"commit {COMMIT}; tempo total {(time.time() - T0) / 60:.1f} min; saídas em {OUT}")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).with_name("ap2_reproducao_pesos.ipynb")
nbf.write(nb, out)
print("escrito", out)
