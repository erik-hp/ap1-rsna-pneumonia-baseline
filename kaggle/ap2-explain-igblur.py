# Kaggle script (AP2): explicabilidade a partir dos pesos salvos (sem retreinar)
# Requer: GPU T4, Internet ligada, competição RSNA + outputs dos kernels
# ap2-ft-resnet50, ap2-ft-dinov2, ap2-ft-xrv-chex-lr2 e ap2-linear-probe-rsna anexados.
import base64, glob, io, json, os, subprocess, sys, tarfile, time

COMMIT = "c54e90ec3fd1eeaa56eea75e7fc13c900b61b8b6"
REPO = "https://github.com/erik-hp/ap1-rsna-pneumonia-baseline.git"
OUT = "/kaggle/working/results_explain_igblur"

def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

t0 = time.time()
sh(f"git clone -q {REPO} /kaggle/tmp_repo && cd /kaggle/tmp_repo && git checkout -q {COMMIT}")
sh("pip install -q timm==1.0.31")
sh("pip install -q --no-deps torchxrayvision==1.5.7")
sh("pip install -q --no-deps -e /kaggle/tmp_repo")
sh("ls -R /kaggle/input | grep -E 'weights_seed42|features_|stage_2_train_labels' | head -20")

import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
assert torch.cuda.is_available(), "sem GPU"
print("gpu", torch.cuda.get_device_name(0), flush=True)

labels = glob.glob("/kaggle/input/**/stage_2_train_labels.csv", recursive=True)
assert labels, "dataset da competição não anexado"
data_dir = os.path.dirname(labels[0])

sh(f"cd /kaggle/tmp_repo && python scripts/run_explain.py --data-dir {data_dir} "
   f"--split splits/rsna_patient_split_seed42.csv --weights-root /kaggle/input --probe-root /kaggle/input "
   f"--out {OUT} --cache /kaggle/tmp_cache/rsna_test_224_uint8.npy --n-jobs 4 --ig-only --ig-baseline blur")

with open(f"{OUT}/kernel_info.json", "w") as f:
    json.dump({"commit": COMMIT, "total_seconds": time.time() - t0, "python": sys.version,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}, f, indent=2)

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as tar:
    for p in glob.glob(f"{OUT}/**/*", recursive=True):
        if os.path.isfile(p):
            tar.add(p, arcname=os.path.relpath(p, "/kaggle/working"))
b = base64.b64encode(buf.getvalue()).decode()
print("RESULTS_B64_BYTES", len(b))
print("BEGIN_RESULTS_B64")
for i in range(0, len(b), 4000):
    print(b[i:i + 4000])
print("END_RESULTS_B64", flush=True)
