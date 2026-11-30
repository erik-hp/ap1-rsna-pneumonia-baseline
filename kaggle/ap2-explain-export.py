# Exporta arquivos do kernel ap2-explain pelo log, em pedaços (o log da API só
# devolve ~5 MB finais). Só CPU. PIECES = [(arquivo, início, fim)] por versão.
import base64, glob, gzip, hashlib, os
PIECES = __PIECES__  # ex.: [("maps_positives.npz", 0, 10**9)]
root = glob.glob("/kaggle/input/**/results_explain", recursive=True)[0]
for p in sorted(glob.glob(f"{root}/**/*", recursive=True)):
    if os.path.isfile(p):
        print("SHA", os.path.relpath(p, root), os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest())
for name, a, b in PIECES:
    data = open(f"{root}/{name}", "rb").read()[a:b]
    z = gzip.compress(data, mtime=0)
    s = base64.b64encode(z).decode()
    print(f"BEGIN_PIECE {name} {a} {len(data)}")
    for i in range(0, len(s), 4000):
        print(s[i:i + 4000])
    print("END_PIECE", flush=True)
