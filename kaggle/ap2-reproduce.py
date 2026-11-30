# Kaggle script (AP2): executa notebooks/ap2_reproducao_pesos.ipynb de ponta a ponta
# (nbconvert) com os pesos publicados e imprime o notebook executado e a conferência
# no log, em base64. Nada é treinado.
# Requer: GPU T4, Internet ligada, competição rsna-pneumonia-detection-challenge
# e datasets erikholanda/ap2-rsna-pneumonia-weights e erikholanda/ap2-rsna-pneumonia-weights-ablation.
import base64, io, os, subprocess, tarfile

COMMIT = "__COMMIT__"
REPO = "https://github.com/erik-hp/ap1-rsna-pneumonia-baseline.git"
DST = "/kaggle/tmp_repo"
OUT = "/kaggle/working/reproducao"


def sh(cmd, check=True):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


sh(f"git clone -q {REPO} {DST} && cd {DST} && git checkout -q {COMMIT}")
sh("pip install -q timm==1.0.31")
sh("pip install -q --no-deps torchxrayvision==1.5.7")
env = f"AP2_REPO_DIR={DST} AP2_OUT={OUT}"
r = sh(f"cd {DST}/notebooks && {env} jupyter nbconvert --to notebook --execute "
       f"--ExecutePreprocessor.timeout=-1 --output-dir /kaggle/working "
       f"--output ap2_reproducao_pesos_executado.ipynb ap2_reproducao_pesos.ipynb", check=False)
print("nbconvert retorno:", r.returncode, flush=True)
for f in ("validacao.csv", "tabela_principal.csv", "tabela_ablacao.csv"):
    p = os.path.join(OUT, f)
    if os.path.exists(p):
        print(f"==== {f}\n" + open(p).read(), flush=True)

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as tar:
    nbp = "/kaggle/working/ap2_reproducao_pesos_executado.ipynb"
    if os.path.exists(nbp):
        tar.add(nbp, arcname="ap2_reproducao_pesos_executado.ipynb")
    for root, _, files in os.walk(OUT):
        for f in files:
            if f.endswith(".csv") and not f.startswith(("bootstrap_regen", "pred_regen")):
                tar.add(os.path.join(root, f), arcname=os.path.relpath(os.path.join(root, f), "/kaggle/working"))
b64 = base64.b64encode(buf.getvalue()).decode()
print(f"BEGIN_RESULTS_B64 {len(b64)}", flush=True)
for i in range(0, len(b64), 76 * 1000):
    print(b64[i:i + 76 * 1000], flush=True)
print("END_RESULTS_B64", flush=True)
