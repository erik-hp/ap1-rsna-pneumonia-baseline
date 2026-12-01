# Kaggle script (AP2): uma fatia da inferência dos pesos publicados (val + teste),
# salva como score_cache/<sha256>.npz para o notebook de reprodução. Roda em CPU
# quando não há cota de GPU; 5 fatias em paralelo. Requer Internet, competição RSNA
# e os datasets erikholanda/ap2-rsna-pneumonia-weights e -weights-ablation.
import glob, os, subprocess

COMMIT = "__COMMIT__"
SHARD, N_SHARDS = __SHARD__, __NSHARDS__
REPO = "https://github.com/erik-hp/ap1-rsna-pneumonia-baseline.git"
DST = "/kaggle/tmp_repo"


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone -q {REPO} {DST} && cd {DST} && git checkout -q {COMMIT}")
sh("pip install -q timm==1.0.31")
sh("pip install -q --no-deps torchxrayvision==1.5.7")
sh(f"pip install -q --no-deps -e {DST}")
data_dir = os.path.dirname(glob.glob("/kaggle/input/**/stage_2_train_labels.csv", recursive=True)[0])
sh(f"cd {DST} && python scripts/infer_scores.py --data-dir {data_dir} --split splits/rsna_patient_split_seed42.csv "
   f"--weights-root /kaggle/input --shard {SHARD} --n-shards {N_SHARDS} --out /kaggle/working")
sh("ls -la /kaggle/working/score_cache")
