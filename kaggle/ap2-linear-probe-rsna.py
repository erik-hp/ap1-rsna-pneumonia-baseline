# Kaggle script (AP2): linear probe ResNet50 e DINOv2 (grade de weight decay estendida)
# Requer: GPU T4, Internet ligada, competição rsna-pneumonia-detection-challenge anexada.
import base64, glob, io, json, os, subprocess, sys, tarfile, time

COMMIT = "b046551b8a930ea28a42c2ea999f2fe69dd48658"
REPO = "https://github.com/erik-hp/ap1-rsna-pneumonia-baseline.git"
OUT = "/kaggle/working/results_linear_probe"

def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

t0 = time.time()
sh(f"git clone -q {REPO} /kaggle/tmp_repo && cd /kaggle/tmp_repo && git checkout -q {COMMIT}")
sh("pip install -q timm==1.0.31")
sh("pip install -q --no-deps torchxrayvision==1.5.7")
sh("pip install -q --no-deps -e /kaggle/tmp_repo")

import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
assert torch.cuda.is_available(), "sem GPU"
print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)
torch.ones(2, device="cuda").sum().item()

labels = glob.glob("/kaggle/input/**/stage_2_train_labels.csv", recursive=True)
assert labels, "dataset da competição não anexado"
data_dir = os.path.dirname(labels[0])

sh(f"cd /kaggle/tmp_repo && python scripts/run_linear_probe.py --data-dir {data_dir} "
   f"--split splits/rsna_patient_split_seed42.csv --out {OUT} --cache /kaggle/tmp_cache/rsna_224_uint8.npy --num-workers 4 --batch-size 128")

with open(f"{OUT}/run_info.json", "w") as f:
    json.dump({"commit": COMMIT, "total_seconds": time.time() - t0, "python": sys.version,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}, f, indent=2)
print(open(f"{OUT}/summary.csv").read())

# exporta saídas pequenas pelo log (sem pesos nem features .npy)
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for p in glob.glob(f"{OUT}/**/*", recursive=True):
        if os.path.isfile(p) and not p.endswith((".pt", ".npy")):
            tar.add(p, arcname=os.path.relpath(p, "/kaggle/working"))
b = base64.b64encode(buf.getvalue()).decode()
print("BEGIN_RESULTS_B64")
for i in range(0, len(b), 4000):
    print(b[i:i + 4000])
print("END_RESULTS_B64", flush=True)
