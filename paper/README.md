# Artigo da AP2 (IEEEtran, modo conference)

- Fonte: `ap2_artigo.tex`; figura: `figures/fig_casos.png` (recorte de
  `results/ap2_explain/figures/fig_casos_artigo.png` sem a coluna do rollout).
- Compilar: `pdflatex ap2_artigo.tex` duas vezes (TeX Live com `texlive-publishers`
  e `texlive-lang-portuguese`). O PDF tem de ficar em 4 páginas.
- `\pend{...}` marca em vermelho os valores provisórios da ablação. Antes da
  entrega, troque cada `\pend{x}` por `x` e apague a última frase da legenda da
  Tabela III.
- Fonte de cada número: `results/ap2_baselines`, `ap2_linear_probe`,
  `ap2_finetune`, `ap2_ablation`, `ap2_stats`, `ap2_explain` e os docs
  `docs/ap2_*.md`.
