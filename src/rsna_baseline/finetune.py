"""Ajuste fino (fine-tuning) de ResNet50-IN1k, DINOv2 ViT-B/14 e TorchXRayVision
DenseNet121 (CheXpert) para classificação Target 0/1 no RSNA 2018 (AP2).

Decisões, marcadas como suposições para o artigo (F1 a F12):
- F1 Mesma entrada do linear probe (dl_data.py): cache uint8 224x224, percentis
  1/99 para [0, 1], sem CLAHE. O cache inteiro vai para a GPU (1,3 GB) e o
  aumento de dados é feito na GPU por lote, para que os 4 vCPUs do Kaggle não
  sejam o gargalo.
- F2 Normalização do pré-treino dentro do modelo (`InputAdapter`):
  timm -> replica 1 canal em 3 e aplica média/desvio do pretrained_cfg;
  TorchXRayVision -> 1 canal, x * 2048 - 1024, a faixa [-1024, 1024] que o
  `xrv.datasets.normalize` produz a partir de 8 bits.
- F3 Modelo médico = `densenet121-res224-chex` (só CheXpert, Stanford). Os pesos
  -all, -nih, -rsna e o RAD-DINO incluem o NIH ChestX-ray14, de onde vêm as
  imagens do RSNA (vazamento). Os de MIMIC (-mimic_ch, -mimic_nb) e PadChest
  (-pc) não incluem o NIH, mas também são recusados: o modelo médico foi fixado
  no CheXpert antes de qualquer avaliação, para não escolhê-lo pelo teste.
- F4 Cabeça nova: Linear(d, 1) sobre GAP (CNNs) ou [CLS; média dos patches]
  (DINOv2), a mesma representação do linear probe.
- F5 Perda BCE com pos_weight = neg/pos do treino, igual ao probe.
- F6 AdamW, weight decay 0,05 (sem decay em bias, norm, tokens e posições).
- F7 Estratégias (ablação da Seção 4 do enunciado):
    constant    : ajuste fino completo, taxa constante;
    cosine      : o mesmo com warmup linear (1 época) + decaimento cosseno;
    cosine_llrd : o mesmo + decaimento de taxa por camada (LLRD, fator 0,75).
  A estratégia principal (todas as famílias) é cosine_llrd.
- F8 Stochastic depth 0,1 só no DINOv2 (prática padrão de ajuste fino de ViT).
- F9 Política principal de aumento (`main`), sem flip horizontal (o coração
  mudaria de lado): rotação ±10°, escala 0,9-1,1, translação ±6%, brilho ±0,1,
  contraste 0,9-1,1, gama 0,9-1,1. Serve à regularização, não ao rebalanceamento
  (o desbalanceamento é tratado na perda). `alt` = recorte redimensionado
  aleatório (escala 0,7-1,0), rotação ±15°, ruído gaussiano e desfoque. `none` =
  sem aumento. O aumento só é aplicado no treino.
- F10 Mesmo orçamento para todas as configurações: mesmas épocas, lote,
  política e agendador. A taxa base é escolhida na validação (AUC-PR, o critério
  do TP1) numa grade pequena por família, com a semente 42; as demais sementes
  reusam a taxa escolhida.
- F11 Seleção do checkpoint pela melhor AUC-PR de validação (avaliada a cada
  época); limiar de Youden na validação nesse checkpoint. O teste só é usado
  uma vez, no fim.
- F12 Precisão mista fp16 (T4 não tem bf16) com GradScaler.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from .linear_probe import youden_threshold

MODELS = {
    "resnet50_in1k": {"kind": "timm", "timm_name": "resnet50.tv_in1k", "kwargs": {}},
    "dinov2_vitb14": {"kind": "timm", "timm_name": "vit_base_patch14_dinov2.lvd142m",
                      "kwargs": {"img_size": 224, "drop_path_rate": 0.1}},
    "xrv_densenet121_chex": {"kind": "xrv", "weights": "densenet121-res224-chex"},
}

# Pesos do TorchXRayVision recusados. "all", "nih", "rsna", "pc-nih-rsna-siim" e "kaggle"
# viram o NIH ChestX-ray14 ou o próprio RSNA (vazamento). "mimic_*" e "padchest" NÃO viram
# o NIH; são recusados só porque o modelo médico foi fixado no CheXpert a priori.
XRV_LEAKY = ("all", "nih", "rsna", "pc-nih-rsna-siim", "kaggle")
XRV_FORBIDDEN = ("all", "nih", "rsna", "pc-nih-rsna-siim", "mimic_nb", "mimic_ch", "padchest", "kaggle")


# --------------------------------------------------------------------------- modelo
class InputAdapter(nn.Module):
    """Recebe B x 1 x H x W em [0, 1] e devolve o que o pré-treino espera."""

    def __init__(self, kind: str, mean=None, std=None):
        super().__init__()
        self.kind = kind
        if kind == "timm":
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        if self.kind == "xrv":
            return x * 2048.0 - 1024.0
        return (x.expand(-1, 3, -1, -1) - self.mean) / self.std


class XRVFeatures(nn.Module):
    """DenseNet121 do TorchXRayVision sem o classificador de 18 patologias."""

    def __init__(self, weights: str | None):
        super().__init__()
        import torchxrayvision as xrv

        if weights is not None:
            tag = weights.split("-")[-1]
            if tag in XRV_FORBIDDEN:
                motivo = ("viram NIH/RSNA: vazamento" if tag in XRV_LEAKY
                          else "não usados: o modelo médico foi fixado no CheXpert a priori")
                raise ValueError(f"pesos XRV '{weights}' recusados ({motivo})")
            net = xrv.models.DenseNet(weights=weights)
        else:
            net = xrv.models.DenseNet(weights=None)
        self.features = net.features
        self.num_features = net.classifier.in_features

    def forward(self, x):
        f = self.features(x)
        return F.adaptive_avg_pool2d(F.relu(f), 1).flatten(1)


class TimmFeatures(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.is_vit = hasattr(model, "num_prefix_tokens")
        self.num_features = model.num_features * (2 if self.is_vit else 1)

    def forward(self, x):
        if self.is_vit:
            t = self.model.forward_features(x)
            return torch.cat([t[:, 0], t[:, self.model.num_prefix_tokens:].mean(dim=1)], dim=1)
        return self.model(x)


class FineTuneClassifier(nn.Module):
    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        spec = MODELS[name]
        self.name = name
        if spec["kind"] == "timm":
            import timm

            m = timm.create_model(spec["timm_name"], pretrained=pretrained, num_classes=0, **spec["kwargs"])
            cfg = m.pretrained_cfg
            self.adapter = InputAdapter("timm", cfg["mean"], cfg["std"])
            self.backbone = TimmFeatures(m)
        else:
            self.adapter = InputAdapter("xrv")
            self.backbone = XRVFeatures(spec["weights"] if pretrained else None)
        self.head = nn.Linear(self.backbone.num_features, 1)

    def forward(self, x):
        return self.head(self.backbone(self.adapter(x))).squeeze(1)


# ----------------------------------------------------------- camadas para o LLRD
def layer_id(model_name: str, param_name: str) -> tuple[int, int]:
    """(profundidade do parâmetro, profundidade máxima). Cabeça = máxima.

    ResNet50: stem=0, layer1..4 = 1..4, cabeça = 5.
    ViT-B/14: patch_embed/cls/pos/reg = 0, blocks.i = i+1, norm final = 13, cabeça = 13.
    DenseNet121: conv0/norm0 = 0, denseblock k e transition k = k, norm5 = 4, cabeça = 5.
    """
    n = param_name
    if n.startswith("head."):
        return {"resnet50_in1k": 5, "dinov2_vitb14": 13, "xrv_densenet121_chex": 5}[model_name], \
               {"resnet50_in1k": 5, "dinov2_vitb14": 13, "xrv_densenet121_chex": 5}[model_name]
    n = n.split("backbone.", 1)[-1]
    if model_name == "resnet50_in1k":
        n = n.removeprefix("model.")
        for k in range(1, 5):
            if n.startswith(f"layer{k}."):
                return k, 5
        return 0, 5
    if model_name == "dinov2_vitb14":
        n = n.removeprefix("model.")
        if n.startswith("blocks."):
            return int(n.split(".")[1]) + 1, 13
        if n.startswith(("norm.", "fc_norm.", "head")):
            return 13, 13
        return 0, 13
    if model_name == "xrv_densenet121_chex":
        n = n.removeprefix("features.")
        for k in range(1, 5):
            if n.startswith((f"denseblock{k}.", f"transition{k}.")):
                return k, 5
        if n.startswith("norm5"):
            return 4, 5
        return 0, 5
    raise KeyError(model_name)


def _no_decay(name: str, p: torch.Tensor) -> bool:
    return p.ndim <= 1 or name.endswith((".cls_token", ".pos_embed", ".reg_token", ".mask_token")) \
        or "cls_token" in name or "pos_embed" in name or "reg_token" in name


def param_groups(model: FineTuneClassifier, lr: float, weight_decay: float, llrd: float | None):
    """Grupos do AdamW. llrd=None -> mesma taxa em tudo; senão lr * llrd**(max - depth)."""
    groups: dict[tuple[int, bool], dict] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad or name.startswith("adapter."):
            continue
        depth, top = layer_id(model.name, name)
        scale = 1.0 if llrd is None else llrd ** (top - depth)
        nd = _no_decay(name, p)
        key = (depth, nd)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr * scale, "lr_scale": scale, "depth": depth,
                           "weight_decay": 0.0 if nd else weight_decay}
        groups[key]["params"].append(p)
    return [groups[k] for k in sorted(groups)]


# ------------------------------------------------------------ aumento na GPU
def gpu_augment(x: torch.Tensor, policy: str, gen: torch.Generator) -> torch.Tensor:
    """x: B x 1 x H x W em [0, 1] (na GPU). Nunca espelha horizontalmente."""
    if policy == "none":
        return x
    B = x.shape[0]
    dev = x.device

    def U(lo, hi, n=B):
        return torch.rand(n, generator=gen, device="cpu").to(dev) * (hi - lo) + lo

    if policy == "main":
        ang = U(-10, 10) * math.pi / 180
        sc = U(0.9, 1.1)
        tx, ty = U(-0.06, 0.06) * 2, U(-0.06, 0.06) * 2  # coordenadas normalizadas [-1,1]
    elif policy == "alt":
        ang = U(-15, 15) * math.pi / 180
        sc = 1.0 / torch.sqrt(U(0.7, 1.0))  # recorte com 70-100% da área, redimensionado
        lim = 1 - 1 / sc
        tx, ty = (U(-1, 1) * lim), (U(-1, 1) * lim)
    else:
        raise ValueError(policy)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    if policy == "main":
        gamma = U(0.9, 1.1).view(B, 1, 1, 1)
        x = x.clamp(0, 1) ** gamma
        m = x.mean(dim=(2, 3), keepdim=True)
        x = (x - m) * U(0.9, 1.1).view(B, 1, 1, 1) + m + U(-0.1, 0.1).view(B, 1, 1, 1)
    else:
        sigma = U(0.0, 1.0).view(B, 1, 1, 1)
        k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=dev) / 16  # desfoque binomial 5x5
        blur = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), (k[:, None] * k[None, :])[None, None])
        x = torch.where(sigma > 0.5, blur, x)
        noise = torch.randn(x.shape, generator=gen, device="cpu").to(dev)
        x = x + noise * U(0.0, 0.03).view(B, 1, 1, 1)
    return x.clamp(0, 1)


# ----------------------------------------------------------------- treino
@dataclass
class FTConfig:
    epochs: int = 8
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 0.05
    strategy: str = "cosine_llrd"   # constant | cosine | cosine_llrd
    llrd: float = 0.75
    warmup_epochs: float = 1.0
    aug: str = "main"               # none | main | alt
    amp: bool = True
    eval_batch_size: int = 256
    max_steps_per_epoch: int | None = None  # só para teste de fumaça


def compact_state_dict(model: nn.Module) -> dict:
    """Pesos em fp16 para salvar, mas estatísticas de BatchNorm em fp32.

    A entrada do XRV vai de -1024 a 1024, e a running_var de `norm0` passa de
    65504 (máximo do fp16): em fp16 ela vira inf e o modelo salvo deixa de
    reproduzir as predições (bug dos pesos do PR #10, corrigido aqui).
    Qualquer tensor que não caiba no fp16 também fica em fp32.
    """
    out = {}
    for k, v in model.state_dict().items():
        if not v.is_floating_point():
            out[k] = v
        elif k.endswith(("running_mean", "running_var")):
            out[k] = v.float()
        else:
            h = v.half()
            out[k] = h if torch.isfinite(h).all() else v.float()
    return out


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _batch(images: torch.Tensor, idx: np.ndarray, device) -> torch.Tensor:
    b = images[torch.as_tensor(idx, device=images.device)]
    return (b.to(device, non_blocking=True).float() / 255.0).unsqueeze(1)


@torch.no_grad()
def predict(model, images: torch.Tensor, idx: np.ndarray, batch_size: int = 256, amp: bool = True) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(idx), batch_size):
        x = _batch(images, idx[i:i + batch_size], device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out.append(torch.sigmoid(model(x).float()).cpu())
    return torch.cat(out).numpy()


def lr_factor(step: int, total: int, warmup: int, strategy: str) -> float:
    if strategy == "constant":
        return 1.0
    if step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def train_finetune(name: str, images: torch.Tensor, idx_tr, y_tr, idx_va, y_va, seed: int,
                   cfg: FTConfig, pretrained: bool = True, device: str | None = None, log=print):
    """Treina uma configuração; devolve (modelo no melhor checkpoint, info)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _seed_everything(seed)
    model = FineTuneClassifier(name, pretrained=pretrained).to(device)
    llrd = cfg.llrd if cfg.strategy == "cosine_llrd" else None
    groups = param_groups(model, cfg.lr, cfg.weight_decay, llrd)
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    y_tr = np.asarray(y_tr, dtype=np.float32)
    pos = float(y_tr.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y_tr) - pos) / max(pos, 1.0)], device=device))
    y_tr_t = torch.as_tensor(y_tr, device=device)
    idx_tr = np.asarray(idx_tr)

    steps_per_epoch = math.ceil(len(idx_tr) / cfg.batch_size)  # sem drop_last: todos os dados
    if cfg.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, cfg.max_steps_per_epoch)
    total = steps_per_epoch * cfg.epochs
    warmup = int(round(cfg.warmup_epochs * steps_per_epoch))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    history, best = [], {"val_auc_pr": -np.inf, "val_auc_roc": float("nan"), "best_epoch": 0}
    best_state = None
    step = 0
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(idx_tr), generator=gen).numpy()
        run_loss, n_seen = 0.0, 0
        te = time.time()
        for b in range(steps_per_epoch):
            sel = perm[b * cfg.batch_size:(b + 1) * cfg.batch_size]
            x = gpu_augment(_batch(images, idx_tr[sel], device), cfg.aug, gen)
            yb = y_tr_t[torch.as_tensor(sel, device=device)]
            f = lr_factor(step, total, warmup, cfg.strategy)
            for g in opt.param_groups:
                g["lr"] = cfg.lr * g["lr_scale"] * f
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            run_loss += float(loss.detach()) * len(sel)
            n_seen += len(sel)
        train_sec = time.time() - te
        train_loss = run_loss / max(n_seen, 1)
        if not np.isfinite(train_loss):  # antes de avaliar: escores NaN quebrariam a AUC
            history.append({"epoch": epoch, "train_loss": train_loss, "val_auc_pr": float("nan"),
                            "val_auc_roc": float("nan"), "train_seconds": train_sec, "lr_top": cfg.lr * f})
            log(f"[{name} seed={seed} lr={cfg.lr:g}] perda não finita na época {epoch}; interrompendo")
            break
        s_va = predict(model, images, np.asarray(idx_va), cfg.eval_batch_size, cfg.amp)
        ap = float(average_precision_score(y_va, s_va))
        auc = float(roc_auc_score(y_va, s_va))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auc_pr": ap,
                        "val_auc_roc": auc, "train_seconds": train_sec, "lr_top": cfg.lr * f})
        log(f"[{name} seed={seed} lr={cfg.lr:g}] ep {epoch}/{cfg.epochs} loss {history[-1]['train_loss']:.4f} "
            f"val AUC-PR {ap:.4f} AUC {auc:.4f} ({train_sec:.0f}s)")
        if ap > best["val_auc_pr"]:
            best = {"val_auc_pr": ap, "val_auc_roc": auc, "best_epoch": epoch}
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
        s_va = predict(model, images, np.asarray(idx_va), cfg.eval_batch_size, cfg.amp)
        threshold = youden_threshold(y_va, s_va)
    else:  # divergiu antes da 1ª avaliação: val_auc_pr = -inf, a grade escolhe outra LR
        threshold = 0.5
    info = {
        **best,
        "threshold": threshold,
        "history": history,
        "total_seconds": time.time() - t0,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "config": asdict(cfg),
        "seed": seed,
    }
    return model, info
