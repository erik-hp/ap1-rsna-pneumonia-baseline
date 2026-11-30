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

## Versão SBC (`ap2_artigo_sbc.tex`)

Pedido do Erik em 2026-11-30: template SBC, até 4 páginas. **Conflito:** a Seção 8
do enunciado exige IEEEtran (modo conference) e cobra 1,0 ponto por desrespeitar o
template; confirmar com o professor qual vale. As duas versões compilam em 4 páginas.

- `sbc-template.sty` (SBC 2001/2005, Hübner e Bordini) está versionado em `paper/`.
- Figura: `figures/fig_casos_3linhas.png` (só VP, FP e FN; VN e o caso do limiar
  ficam em `results/ap2_explain/figures/fig_casos_artigo.png`).
- Cortado em relação à versão IEEE (o material está nos `docs/ap2_*.md`): tabela de
  DeLong (números passaram ao texto), tabela estratificada (texto), parâmetros
  treináveis e tempo, detalhes de entrada/LLRD/aumento, rollout, OR da regressão
  de FN, 10 referências (ficaram 13, todas revisadas por pares).
