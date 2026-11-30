"""Explicabilidade (AP2, Seção 6): Grad-CAM, Integrated Gradients, attention
rollout, teste de randomização em cascata e métricas de localização nas caixas GT.

Decisões fixadas ANTES de olhar qualquer mapa (X1 a X12, citar no artigo):
- X1 Modelos: melhor CNN (ResNet50-IN1k FT), melhor ViT (DINOv2 ViT-B/14 FT),
  o modelo médico (XRV DenseNet121-CheXpert FT) e o modelo congelado (DINOv2 +
  sonda linear). Todos com a semente 42; pesos fp16 do Kaggle carregados em fp32.
  O modelo congelado é reconstruído a partir das features salvas do probe
  (mesma semente, mesmo weight decay escolhido na validação), com a
  padronização dobrada na camada linear; a fidelidade é verificada contra o
  predictions_test.csv publicado.
- X2 Alvo da explicação: o logit da classe "pneumonia" (antes da sigmoide).
- X3 Grad-CAM (Selvaraju et al., 2017) na saída do último estágio
  convolucional (ResNet `layer4`, 7x7; DenseNet `features`/norm5, 7x7). No ViT,
  na saída do último bloco, com os 256 tokens de patch reorganizados em 16x16
  (o token CLS é descartado, como no pytorch-grad-cam). ReLU no fim.
- X4 Integrated Gradients (Sundararajan et al., 2017) no espaço de entrada
  [0, 1] (1 canal, antes da normalização do pré-treino), linha de base preta
  (zeros), 32 passos pelo ponto médio. Mapa de avaliação = parte positiva
  (evidência a favor de pneumonia) suavizada por gaussiana sigma = 4 px a
  224 px. O erro de completude (soma das atribuições vs f(x) - f(x0)) é medido.
  Limitação conhecida: com base preta, pixels pretos recebem atribuição zero.
- X5 Attention rollout (Abnar e Zuidema, 2020) só nos ViTs: média das cabeças,
  A <- 0,5 A + 0,5 I, linhas renormalizadas, produto do bloco 1 ao 12, linha do
  CLS sobre os patches. É agnóstico à classe e atenção não é atribuição; nossa
  cabeça usa [CLS; média dos patches], então o rollout do CLS cobre só metade
  da representação.
- X6 Mapas reamostrados para 224x224 por interpolação bilinear.
- X7 Caixas GT do RSNA em 1024x1024 (todas as imagens têm 1024x1024, conferido
  no manifesto) escaladas por 224/1024; máscara = união das caixas.
- X8 Pointing game (Zhang et al., 2018) sem tolerância: acerto se o argmax do
  mapa cai na máscara; mapa todo zero conta como erro. Energia na caixa = soma
  do mapa dentro da máscara / soma total (Wang et al., Score-CAM, 2020). IoU
  da região mapa >= 0,5 * máximo com a máscara. Referências de acaso: fração
  de área da máscara (= acerto esperado de um ponto uniforme) e um mapa a
  priori, a média das máscaras GT do TREINO, que mede quanto se acerta só por
  apontar para onde a pneumonia costuma estar.
- X9 Conjunto de localização: TODOS os positivos do teste (com caixa).
- X10 Teste de randomização em cascata (Adebayo et al., 2018): os níveis são
  as profundidades usadas no LLRD (`finetune.layer_id`), do topo (cabeça) para
  a base; cada nível reinicializa (reset_parameters, ou N(0; 0,02) para
  parâmetros soltos como cls_token/pos_embed/LayerScale) todos os parâmetros
  daquela profundidade, cumulativamente. Similaridade com o mapa original por
  correlação de Spearman e SSIM (mapas normalizados por máximo). Subconjunto
  de 64 positivos do teste sorteados com semente 42. Referências: Spearman
  entre o mapa de uma imagem e o de outra imagem (mesmo modelo) e entre o mapa
  e a própria intensidade da imagem.
- X11 Seleção dos casos para figuras, fixada antes dos mapas e só a partir de
  predictions_test.csv do DINOv2 FT (semente 42) e do seu limiar de Youden:
  k = 3 VP e FP de maior escore, FN e VN de menor escore e os k mais próximos
  do limiar. Os mesmos casos são mostrados para todos os modelos.
- X12 Atalhos (DeGrave et al., 2021; Zech et al., 2018): fração da energia do
  Grad-CAM na faixa de borda (10% de cada lado, 36% da área), em todo o teste.
- X13 Os pesos do XRV foram salvos em fp16 e a running_var de `norm0` (entrada
  em [-1024, 1024]) estourou para inf em 59 de 64 canais. Esses canais (e só
  eles) são reestimados com 2.048 imagens de TREINO sob o aumento `main`
  (`repair_bn_stats`); a fidelidade às predições publicadas é medida e
  relatada. O script de ajuste fino agora salva as estatísticas de BN em fp32.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .finetune import FineTuneClassifier, layer_id

IMG = 224
ORIG = 1024


# ------------------------------------------------------------------ modelos
def load_finetuned(name: str, weights_path, device="cpu") -> FineTuneClassifier:
    model = FineTuneClassifier(name, pretrained=False)
    sd = torch.load(weights_path, map_location="cpu")
    sd = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
    model.load_state_dict(sd)
    return model.to(device).eval()


def nonfinite_bn(model: nn.Module) -> list[str]:
    return [n for n, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._NormBase)
            and m.running_var is not None
            and not (torch.isfinite(m.running_var).all() and torch.isfinite(m.running_mean).all())]


@torch.no_grad()
def repair_bn_stats(model: nn.Module, batches) -> dict:
    """Reestima SÓ os canais não finitos das running stats de BN (X13).

    `batches`: iterável de tensores B x 1 x H x W em [0, 1] do TREINO (nunca do
    teste), com o mesmo aumento do treino. Média e variância não viesada da
    entrada de cada BN quebrada, acumuladas sobre todos os lotes; os demais
    canais e camadas ficam intactos. Devolve {camada: canais trocados}.
    """
    broken = {n: m for n, m in model.named_modules() if n in set(nonfinite_bn(model))}
    if not broken:
        return {}
    acc = {n: [0.0, 0.0, 0] for n in broken}
    hooks = []
    for n, m in broken.items():
        def hook(mod, inp, out, n=n):
            x = inp[0].double().transpose(0, 1).reshape(inp[0].shape[1], -1)
            a = acc[n]
            a[0] = a[0] + x.sum(1)
            a[1] = a[1] + (x * x).sum(1)
            a[2] += x.shape[1]
        hooks.append(m.register_forward_hook(hook))
    model.eval()
    try:
        for x in batches:
            model(x)
    finally:
        for h in hooks:
            h.remove()
    fixed = {}
    for n, m in broken.items():
        s1, s2, cnt = acc[n]
        mean = s1 / cnt
        var = (s2 - cnt * mean ** 2) / (cnt - 1)
        bad = ~(torch.isfinite(m.running_var) & torch.isfinite(m.running_mean))
        m.running_mean[bad] = mean.to(m.running_mean)[bad]
        m.running_var[bad] = var.to(m.running_var)[bad]
        fixed[n] = int(bad.sum())
    return fixed


def fold_standardization(head_w: np.ndarray, head_b: float, mu: np.ndarray, sd: np.ndarray):
    """w.((f - mu)/sd) + b = (w/sd).f + (b - sum(w mu / sd))."""
    w = np.asarray(head_w, dtype=np.float64).ravel() / np.asarray(sd, dtype=np.float64).ravel()
    b = float(head_b) - float((w * np.asarray(mu, dtype=np.float64).ravel()).sum())
    return w.astype(np.float32), np.float32(b)


def frozen_probe_model(name: str, w: np.ndarray, b: float, pretrained: bool = True, device="cpu"):
    """Backbone congelado do probe + cabeça linear com padronização dobrada."""
    model = FineTuneClassifier(name, pretrained=pretrained)
    with torch.no_grad():
        model.head.weight.copy_(torch.as_tensor(w).view(1, -1))
        model.head.bias.fill_(float(b))
    return model.to(device).eval()


def is_vit(model: FineTuneClassifier) -> bool:
    return getattr(model.backbone, "is_vit", False)


def cam_layer(model: FineTuneClassifier) -> nn.Module:
    if is_vit(model):
        return model.backbone.model.blocks[-1]
    if model.name.startswith("xrv"):
        return model.backbone.features
    return model.backbone.model.layer4


# ------------------------------------------------------------------ Grad-CAM
def gradcam(model: FineTuneClassifier, x: torch.Tensor):
    """x: B x 1 x H x W em [0, 1]. Devolve (mapas B x h x w >= 0, logits B)."""
    layer = cam_layer(model)
    store = {}
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            logits = model(x)
            a = store["a"]
            (g,) = torch.autograd.grad(logits.sum(), a)
    finally:
        h.remove()
    if is_vit(model):
        p = model.backbone.model.num_prefix_tokens
        gh, gw = model.backbone.model.patch_embed.grid_size
        a = a[:, p:].reshape(a.shape[0], gh, gw, -1).permute(0, 3, 1, 2)
        g = g[:, p:].reshape(g.shape[0], gh, gw, -1).permute(0, 3, 1, 2)
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(dim=1))
    return cam.detach(), logits.detach()


# ---------------------------------------------------------------- IG
def integrated_gradients(model, x: torch.Tensor, steps: int = 32, baseline: torch.Tensor | None = None,
                         chunk: int = 32):
    """Atribuições B x 1 x H x W e erro relativo de completude por imagem."""
    x0 = torch.zeros_like(x) if baseline is None else baseline
    alphas = (torch.arange(steps, dtype=x.dtype, device=x.device) + 0.5) / steps
    attrs, deltas = [], []
    for i in range(x.shape[0]):
        xi, x0i = x[i:i + 1], x0[i:i + 1]
        gsum = torch.zeros_like(xi)
        for s in range(0, steps, chunk):
            a = alphas[s:s + chunk].view(-1, 1, 1, 1)
            path = (x0i + a * (xi - x0i)).detach().requires_grad_(True)
            with torch.enable_grad():
                out = model(path)
                (g,) = torch.autograd.grad(out.sum(), path)
            gsum += g.sum(0, keepdim=True)
        attr = (xi - x0i) * gsum / steps
        with torch.no_grad():
            diff = (model(xi) - model(x0i)).item()
        attrs.append(attr.detach())
        deltas.append(abs(attr.sum().item() - diff) / (abs(diff) + 1e-8))
    return torch.cat(attrs), np.asarray(deltas)


def blurred_baseline(x: torch.Tensor, sigma: float = 16.0) -> torch.Tensor:
    """Linha de base alternativa do IG (X14): a própria radiografia borrada
    (gaussiana sigma = 16 px a 224 px), que remove a estrutura fina mas mantém a
    intensidade média local; evita que `x - x0` reproduza a imagem."""
    r = int(3 * sigma)
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def ig_eval_map(attr: torch.Tensor, sigma: float = 4.0) -> torch.Tensor:
    """Parte positiva suavizada (X4). attr: B x 1 x H x W -> B x H x W."""
    pos = attr.clamp(min=0)
    r = int(3 * sigma)
    t = torch.arange(-r, r + 1, dtype=pos.dtype, device=pos.device)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    pos = F.conv2d(F.pad(pos, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    pos = F.conv2d(F.pad(pos, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return pos[:, 0]


# ---------------------------------------------------------- attention rollout
def attention_rollout(model: FineTuneClassifier, x: torch.Tensor, residual: float = 0.5) -> torch.Tensor:
    if not is_vit(model):
        raise ValueError("attention rollout só para ViT")
    vit = model.backbone.model
    mats, hooks, fused = [], [], []
    for blk in vit.blocks:
        fused.append(blk.attn.fused_attn)
        blk.attn.fused_attn = False
        hooks.append(blk.attn.attn_drop.register_forward_hook(lambda m, i, o: mats.append(o.detach())))
    try:
        with torch.no_grad():
            model(x)
    finally:
        for hk in hooks:
            hk.remove()
        for blk, f in zip(vit.blocks, fused):
            blk.attn.fused_attn = f
    n = mats[0].shape[-1]
    eye = torch.eye(n, device=x.device, dtype=mats[0].dtype)
    roll = eye.expand(x.shape[0], n, n).clone()
    for a in mats:
        a = residual * a.mean(dim=1) + (1 - residual) * eye
        a = a / a.sum(dim=-1, keepdim=True)
        roll = a @ roll
    p = vit.num_prefix_tokens
    gh, gw = vit.patch_embed.grid_size
    return roll[:, 0, p:].reshape(x.shape[0], gh, gw)


def upsample(maps: torch.Tensor, size: int = IMG) -> torch.Tensor:
    if maps.shape[-1] == size and maps.shape[-2] == size:
        return maps
    return F.interpolate(maps[:, None].float(), size=(size, size), mode="bilinear", align_corners=False)[:, 0]


# ----------------------------------------------------- randomização em cascata
_RESETTABLE = (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.modules.batchnorm._NormBase)


def randomization_levels(model: FineTuneClassifier) -> list[int]:
    """Profundidades, do topo (cabeça) para a base."""
    depths = {layer_id(model.name, n)[0] for n, _ in model.named_parameters() if not n.startswith("adapter.")}
    return sorted(depths, reverse=True)


def randomize_depth(model: FineTuneClassifier, depth: int, seed: int = 0) -> int:
    """Reinicializa em lugar todos os parâmetros com profundidade == depth.
    Devolve o número de tensores reinicializados."""
    torch.manual_seed(seed + depth)
    n = 0
    for mname, mod in model.named_modules():
        if mname.startswith("adapter"):
            continue
        direct = list(mod.named_parameters(recurse=False))
        if not direct:
            continue
        full = [f"{mname}.{p}" if mname else p for p, _ in direct]
        hit = [layer_id(model.name, f)[0] == depth for f in full]
        if not any(hit):
            continue
        if all(hit) and isinstance(mod, _RESETTABLE):
            mod.reset_parameters()
            n += len(direct)
            continue
        with torch.no_grad():
            for (pname, p), h in zip(direct, hit):
                if h:
                    p.normal_(0.0, 0.02)
                    n += 1
    return n


def cascade(model: FineTuneClassifier, seed: int = 0):
    """Gera (nível, modelo) com randomização cumulativa do topo para a base."""
    m = copy.deepcopy(model).eval()
    for d in randomization_levels(model):
        randomize_depth(m, d, seed)
        yield d, m


# ----------------------------------------------------------------- métricas
def box_mask(boxes, size: int = IMG, orig: int = ORIG) -> np.ndarray:
    """boxes: iterável de (x, y, w, h) em pixels originais -> máscara bool size x size.
    Um pixel conta se o seu centro cai na caixa escalada."""
    s = size / orig
    c = (np.arange(size) + 0.5)
    m = np.zeros((size, size), dtype=bool)
    for x, y, w, h in boxes:
        if not np.isfinite([x, y, w, h]).all():
            continue
        cx = (c >= x * s) & (c < (x + w) * s)
        cy = (c >= y * s) & (c < (y + h) * s)
        m |= cy[:, None] & cx[None, :]
    return m


def localization_metrics(sal: np.ndarray, mask: np.ndarray) -> dict:
    sal = np.asarray(sal, dtype=np.float64)
    tot = sal.sum()
    area = float(mask.mean())
    if not np.isfinite(tot) or tot <= 0 or sal.max() <= 0:
        return {"hit": 0.0, "energy_in": np.nan, "iou50": 0.0, "area_frac": area}
    r, c = np.unravel_index(np.argmax(sal), sal.shape)
    reg = sal >= 0.5 * sal.max()
    inter = (reg & mask).sum()
    union = (reg | mask).sum()
    return {"hit": float(mask[r, c]), "energy_in": float((sal * mask).sum() / tot),
            "iou50": float(inter / union) if union else 0.0, "area_frac": area}


def border_energy(sal: np.ndarray, frac: float = 0.10) -> float:
    sal = np.asarray(sal, dtype=np.float64)
    tot = sal.sum()
    if tot <= 0:
        return np.nan
    h, w = sal.shape
    bh, bw = int(round(frac * h)), int(round(frac * w))
    inner = sal[bh:h - bh, bw:w - bw].sum()
    return float(1 - inner / tot)


def _norm01(a):
    a = np.asarray(a, dtype=np.float64)
    m = np.abs(a).max()
    return a / m if m > 0 else a


def map_similarity(a: np.ndarray, b: np.ndarray) -> dict:
    from scipy.stats import spearmanr
    from skimage.metrics import structural_similarity

    a, b = _norm01(a), _norm01(b)
    if a.std() == 0 or b.std() == 0:
        rho = np.nan
    else:
        rho = float(spearmanr(a.ravel(), b.ravel())[0])
    ssim = float(structural_similarity(a, b, data_range=1.0))
    return {"spearman": rho, "ssim": ssim}


# ------------------------------------------------------------ seleção (X11)
def select_cases(score: np.ndarray, y: np.ndarray, thr: float, k: int = 3) -> list[tuple[int, str]]:
    """Índices (posição no vetor) e categoria, fixados só pelos escores."""
    score, y = np.asarray(score), np.asarray(y).astype(int)
    pred = score >= thr
    out, used = [], set()

    def take(mask, order, cat):
        for i in order:
            if mask[i] and i not in used and sum(c == cat for _, c in out) < k:
                out.append((int(i), cat))
                used.add(int(i))

    desc, asc = np.argsort(-score, kind="stable"), np.argsort(score, kind="stable")
    take((y == 1) & pred, desc, "VP")
    take((y == 0) & pred, desc, "FP")
    take((y == 1) & ~pred, asc, "FN")
    take((y == 0) & ~pred, asc, "VN")
    take(np.ones_like(pred), np.argsort(np.abs(score - thr), kind="stable"), "limiar")
    return out


def cluster_bootstrap_mean(values, groups, n_boot: int = 2000, seed: int = 42):
    """Média e IC 95% reamostrando pacientes (grupos) com reposição."""
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    ok = np.isfinite(values)
    values, groups = values[ok], groups[ok]
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boots = sums[draws].sum(1) / cnts[draws].sum(1)
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ------------------------------------------------------------------ resumos
def summarize_localization(loc: pd.DataFrame):
    """Médias com IC 95% por paciente NIH e diferenças pareadas de acerto."""
    summ = []
    for (key, mt), g in loc.groupby(["model", "method"]):
        for metric in ("hit", "energy_in", "iou50"):
            mean, lo, hi = cluster_bootstrap_mean(g[metric], g["group"])
            summ.append({"model": key, "method": mt, "metric": metric, "mean": mean, "ci95_low": lo,
                         "ci95_high": hi, "n_images": int(g[metric].notna().sum())})
    a = loc.drop_duplicates("patientId")
    mean, lo, hi = cluster_bootstrap_mean(a["area_frac"], a["group"])
    summ.append({"model": "acaso_uniforme", "method": "area", "metric": "hit=energy_in", "mean": mean,
                 "ci95_low": lo, "ci95_high": hi, "n_images": len(a)})
    piv = loc.pivot_table(index=["patientId", "group"], columns=["model", "method"], values="hit").reset_index()
    cols = [c for c in piv.columns if c[0] not in ("patientId", "group")]
    pair = []
    for i, ca in enumerate(cols):
        for cb in cols[i + 1:]:
            if ca[1] != cb[1] and "prior" not in (ca[1], cb[1]):
                continue
            mean, lo, hi = cluster_bootstrap_mean(piv[ca] - piv[cb], piv["group"])
            pair.append({"a": "/".join(ca), "b": "/".join(cb), "metric": "hit", "diff": mean,
                         "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(summ), pd.DataFrame(pair)


def summarize_randomization(rnd: pd.DataFrame) -> pd.DataFrame:
    """Mapa randomizado constante (ex.: Grad-CAM todo zero após a ReLU): Spearman
    indefinido; conta como 0 em `spearman0` e a fração é relatada."""
    rnd = rnd.copy()
    rnd["degenerate"] = rnd["spearman"].isna()
    rnd["spearman0"] = rnd["spearman"].fillna(0.0)
    if "step" not in rnd:
        rnd["step"] = np.nan
    return rnd.groupby(["model", "method", "level"], dropna=False).agg(
        depth=("depth", "first"), step=("step", "first"), spearman=("spearman", "mean"),
        spearman_sd=("spearman", "std"), spearman0=("spearman0", "mean"),
        frac_degenerate=("degenerate", "mean"), ssim=("ssim", "mean"), ssim_sd=("ssim", "std"),
        n=("image", "nunique")).reset_index()


def localization_by_prediction(loc: pd.DataFrame) -> pd.DataFrame:
    """Acerto por estrato da predição do próprio modelo (VP x FN) e diferença
    pareada contra o mapa a priori nas MESMAS imagens (IC por paciente NIH)."""
    prior = loc[loc.model == "prior_treino"].set_index("patientId")["hit"]
    rows = []
    for (key, mt), g in loc[loc.model != "prior_treino"].groupby(["model", "method"]):
        for yp, name in ((1, "VP"), (0, "FN")):
            h = g[g.y_pred == yp]
            if h.empty:
                continue
            mean, lo, hi = cluster_bootstrap_mean(h["hit"], h["group"])
            d = h["hit"].to_numpy() - prior.loc[h.patientId].to_numpy()
            dm, dlo, dhi = cluster_bootstrap_mean(d, h["group"])
            rows.append({"model": key, "method": mt, "stratum": name, "n_images": len(h), "hit": mean,
                         "ci95_low": lo, "ci95_high": hi, "prior_hit_same_images": float(prior.loc[h.patientId].mean()),
                         "diff_vs_prior": dm, "diff_ci95_low": dlo, "diff_ci95_high": dhi})
    return pd.DataFrame(rows)
