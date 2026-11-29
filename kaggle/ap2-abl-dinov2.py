# Kaggle script (AP2): ablações de ajuste fino (Seção 4) e de aumento (Seção 5) no DINOv2 ViT-B/14.
# Requer: GPU T4, Internet ligada, competição rsna-pneumonia-detection-challenge anexada.
# Uma única sessão de GPU, sequencial, para deixar a 2ª sessão do Kaggle livre.
import base64, glob, io, json, os, subprocess, sys, tarfile, time

COMMIT = "__COMMIT__"
REPO = "https://github.com/erik-hp/ap1-rsna-pneumonia-baseline.git"
OUT = "/kaggle/working/results_abl_dinov2"
CACHE = "/kaggle/tmp_cache/rsna_224_uint8.npy"
FIG = f"{OUT}/ap2_augmentation_grid.png"

# (estratégia, aumento, grade de LR). A configuração principal (cosine_llrd, main) já foi
# rodada no kernel ap2-ft-dinov2 e não é repetida.
#  - estratégias sem LLRD: grade de 2 pontos (mesmo número de tentativas da principal),
#    deslocada para baixo porque sem LLRD a base recebe a taxa cheia;
#  - aumentos: só o fator aumento muda; LR fixa na escolhida para a principal (1e-4).
RUNS = [
    ("constant", "main", "3e-5,1e-4"),
    ("cosine", "main", "3e-5,1e-4"),
    ("cosine_llrd", "none", "1e-4"),
    ("cosine_llrd", "alt", "1e-4"),
]

def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

def export(tag):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in glob.glob(f"{OUT}/**/*", recursive=True):
            if os.path.isfile(p) and not p.endswith((".pt", ".npy")):
                tar.add(p, arcname=os.path.relpath(p, "/kaggle/working"))
    b = base64.b64encode(buf.getvalue()).decode()
    print(f"BEGIN_RESULTS_B64 {tag}")
    for i in range(0, len(b), 4000):
        print(b[i:i + 4000])
    print(f"END_RESULTS_B64 {tag}", flush=True)

t0 = time.time()
sh(f"git clone -q {REPO} /kaggle/tmp_repo && cd /kaggle/tmp_repo && git checkout -q {COMMIT}")
sh("pip install -q timm==1.0.31")
sh("pip install -q --no-deps torchxrayvision==1.5.7")
sh("pip install -q --no-deps -e /kaggle/tmp_repo")

import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
assert torch.cuda.is_available(), "sem GPU"
print("gpu", torch.cuda.get_device_name(0), flush=True)

labels = glob.glob("/kaggle/input/**/stage_2_train_labels.csv", recursive=True)
assert labels, "dataset da competição não anexado"
data_dir = os.path.dirname(labels[0])
os.makedirs(OUT, exist_ok=True)

timings = {}
for k, (strategy, aug, grid) in enumerate(RUNS):
    ts = time.time()
    sh(f"cd /kaggle/tmp_repo && python scripts/run_finetune.py --data-dir {data_dir} "
       f"--split splits/rsna_patient_split_seed42.csv --out {OUT} --cache {CACHE} "
       f"--models dinov2_vitb14 --strategy {strategy} --aug {aug} --lr-grid 'dinov2_vitb14={grid}' --n-jobs 4")
    timings[f"{strategy}_{aug}"] = time.time() - ts
    if k == 0:
        sh(f"cd /kaggle/tmp_repo && python scripts/make_augmentation_grid.py --cache {CACHE} "
           f"--split splits/rsna_patient_split_seed42.csv --out {FIG}")
    with open(f"{OUT}/run_info.json", "w") as f:
        json.dump({"commit": COMMIT, "total_seconds": time.time() - t0, "seconds_by_config": timings,
                   "python": sys.version, "torch": torch.__version__,
                   "gpu": torch.cuda.get_device_name(0)}, f, indent=2)
    export(f"{k + 1}/{len(RUNS)}")

print(open(f"{OUT}/summary.csv").read())
print("FIM", time.time() - t0, flush=True)
