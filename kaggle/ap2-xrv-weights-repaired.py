# Kaggle script (AP2): repara a BN dos pesos do XRV (3 sementes) e confere a
# fidelidade contra predictions_test.csv. Os pesos reparados ficam em
# /kaggle/working/xrv_weights_repaired (output deste kernel).
# Roda em CPU (sem disputar as 2 GPUs). Requer: Internet ligada, competição RSNA + output de ap2-ft-xrv-chex-lr2.
import glob, os, subprocess

COMMIT = "7386b7464f1382f4bc83d6860348ca8050253cc8"
REPO = "https://github.com/erik-hp/ap1-rsna-pneumonia-baseline.git"
OUT = "/kaggle/working/xrv_weights_repaired"

def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh(f"git clone -q {REPO} /kaggle/tmp_repo && cd /kaggle/tmp_repo && git checkout -q {COMMIT}")
sh("pip install -q timm==1.0.31")
sh("pip install -q --no-deps torchxrayvision==1.5.7")
sh("pip install -q --no-deps -e /kaggle/tmp_repo")
data_dir = os.path.dirname(glob.glob("/kaggle/input/**/stage_2_train_labels.csv", recursive=True)[0])
sh(f"cd /kaggle/tmp_repo && python scripts/repair_xrv_weights.py --data-dir {data_dir} "
   f"--split splits/rsna_patient_split_seed42.csv --weights-root /kaggle/input --out {OUT}")
print(open(f"{OUT}/repair_report.json").read())
sh(f"ls -la {OUT}/*")
