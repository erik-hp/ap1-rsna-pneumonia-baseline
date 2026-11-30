# AP2: explicabilidade (Seção 6 do enunciado)

Todos os mapas vêm dos pesos já treinados (semente 42), sem retreinar nada.
As decisões X1 a X14 estão no docstring de `src/rsna_baseline/explain.py` e
foram fixadas antes de olhar os mapas. Os casos das figuras foram
pré-registrados no commit 74e8a6e
(`results/ap2_explain/selected_cases_preregistered.csv`), antes de existir
qualquer mapa. A seleção usa só as predições do DINOv2 FT.

## Arquivos

| Arquivo | Função |
| --- | --- |
| `src/rsna_baseline/explain.py` | Grad-CAM, IG, attention rollout, randomização em cascata, métricas de localização, reparo de BN, resumos |
| `scripts/run_explain.py` | execução completa a partir dos pesos (Kaggle) |
| `scripts/ig_convergence.py` | diagnóstico de passos e linha de base do IG |
| `scripts/merge_explain.py` | junta as execuções e refaz os resumos |
| `scripts/plot_explanations.py` | figuras a partir dos `.npz`/`.csv`, sem GPU e sem imagens |
| `scripts/shortcut_view.py` | AUC por incidência AP/PA (atalho) |
| `results/ap2_explain/` | saídas, figuras em `figures/` |
| `kaggle/ap2-explain*.py`, `kaggle/ap2-ig-convergence.py` | kernels usados |

Para regenerar as figuras e tabelas sem GPU, rode
`python scripts/plot_explanations.py --res results/ap2_explain --out results/ap2_explain/figures`.

## Modelos e fidelidade

Foram explicados quatro modelos: a melhor CNN (ResNet50 FT), o modelo médico
(XRV DenseNet121-CheXpert FT), o melhor ViT (DINOv2 FT) e o modelo congelado
(DINOv2 com sonda linear). A sonda foi refeita a partir das features salvas e
teve a padronização dobrada na camada linear. Antes de explicar, os escores
recalculados a partir dos pesos foram comparados com `predictions_test.csv`
(`fidelity.csv`):

| Modelo | max abs dif. | Spearman | concordância da classe |
| --- | --- | --- | --- |
| ResNet50 FT | 0,016 | 0,99999 | 99,8% |
| XRV FT (BN reparada) | 0,006 | 0,999998 | 99,9% |
| DINOv2 FT | 0,003 | 0,9999995 | 99,9% |
| DINOv2 congelado | 0,014 | 0,99999 | 99,9% |

**Bug encontrado nos pesos do PR #10.** Os pesos do XRV foram salvos em fp16,
e a `running_var` de `norm0` passou de 65.504 (entrada em [-1024, 1024]). O
resultado é que 59 dos 64 canais viraram `inf`, e o modelo salvo dava Spearman
de 0,29 com as próprias predições publicadas. As métricas publicadas continuam
válidas, porque foram calculadas antes de salvar. Já os pesos do XRV, que o
enunciado pede para disponibilizar, não reproduziam os números. Este PR faz
duas coisas. (1) `run_finetune.py` passa a salvar as estatísticas de BN em fp32
(`compact_state_dict`). (2) Na explicabilidade, só os canais não finitos são
reestimados, com 2.048 imagens de treino sob o aumento `main` (X13), e a
fidelidade volta a 0,999998. As 3 sementes do XRV foram reparadas da mesma
forma e salvas com BN em fp32 (`scripts/repair_xrv_weights.py`, kernel
`ap2-xrv-weights-repaired`); ver `docs/ap2_pesos.md`.

## Métodos

| Método | Natureza | Configuração |
| --- | --- | --- |
| Grad-CAM | gradiente × ativação | último estágio conv (7×7) ou último bloco do ViT (16×16), ReLU |
| Integrated Gradients | atribuição por caminho | 32 passos, base preta (X4) **e** base = radiografia borrada σ=16 px (X14); mapa = parte positiva suavizada σ=4 px |
| Attention rollout | atenção (só ViT) | média das cabeças, 0,5 A + 0,5 I, linha do CLS |

**Convergência do IG** (`ig_convergence/`, 16 positivos, 32 a 512 passos). Com
32 passos, a soma das atribuições não fecha no ViT: o erro mediano de
completude é 1,4 com base preta e 0,11 com base borrada no DINOv2 FT. Ainda
assim, o mapa já está estável (Spearman ≥ 0,992 com o mapa de 512 passos), e
o acerto do pointing game e a energia não mudam. Os números de localização do
IG não são, portanto, artefato de poucos passos. No DINOv2 congelado com base
preta, o erro nunca converge (1,8 a 4,9 até 512 passos). Esse é um motivo a
mais para preferir a base borrada.

## Teste de sanidade por randomização (Adebayo et al., 2018)

O teste usa 64 positivos sorteados (semente 42). Os parâmetros são
reinicializados do topo para a base, por profundidade de LLRD. A tabela traz o
Spearman entre o mapa original e o mapa randomizado. Duas referências servem
de comparação: o mapa de **outra** imagem pelo mesmo modelo e a intensidade da
própria imagem.

| Método | só a cabeça randomizada | rede inteira randomizada | outra imagem | leitura |
| --- | --- | --- | --- | --- |
| Grad-CAM | −0,02 a 0,40 | −0,16 a 0,12 | 0,16 a 0,31 | **passa**: depende dos pesos |
| IG base preta | 0,79 a 0,94 | 0,51 a 0,72 | 0,48 a 0,58 | **reprova**: o mapa da rede aleatória ≈ intensidade da imagem (0,44 a 0,70) |
| IG base borrada | 0,68 a 0,91 | 0,26 a 0,69 | 0,22 a 0,54 | reprova no DINOv2 congelado (0,69) e no limite nos demais; XRV é o único abaixo da referência |
| Rollout | 1,00 | 0,10 a 0,30 | 0,56 a 0,66 | **reprova** para as camadas de cima: ignora a cabeça e muda pouco até sobrarem só os 2 primeiros blocos |

Figura: `figures/fig_randomizacao.png` (curvas; a linha pontilhada é a
referência "outra imagem") e `figures/fig_randomizacao_exemplo.png`.

## Localização nas caixas GT (todos os 1.324 positivos do teste)

Há duas referências. A primeira é o acaso: a fração de área da caixa, 0,115.
A segunda é um **mapa a priori**, a média das máscaras GT do treino. Ele
acerta 0,557 só por apontar para onde a pneumonia costuma estar. Um mapa só
mostra localização própria se superar o a priori, e não apenas o acaso.

| Modelo / método | pointing game | energia na caixa |
| --- | --- | --- |
| a priori (treino) | 0,557 [0,517–0,595] | 0,291 |
| ResNet50 FT, Grad-CAM | 0,443 [0,407–0,478] | 0,213 |
| XRV FT, Grad-CAM | 0,538 [0,500–0,573] | 0,286 |
| DINOv2 FT, Grad-CAM | 0,469 [0,428–0,509] | 0,290 |
| DINOv2 congelado, Grad-CAM | 0,492 [0,455–0,529] | 0,260 |
| ResNet50 FT, IG borrada | 0,641 [0,609–0,673] | 0,254 |
| XRV FT, IG borrada | 0,598 [0,566–0,632] | 0,351 |
| DINOv2 FT, IG borrada | 0,777 [0,750–0,803] | 0,382 |
| DINOv2 congelado, IG borrada | 0,017 [0,011–0,025] | 0,117 |
| DINOv2 FT / congelado, rollout | 0,001 / 0,002 | 0,105 / 0,085 |

As tabelas completas estão em `localization_summary.csv`, as diferenças
pareadas em `localization_paired.csv` e os estratos por predição em
`localization_by_prediction.csv`. As colunas da tabela acima são IC 95% por
paciente NIH.

**Separando acertos e erros do modelo** (`localization_by_prediction.csv`), o
quadro muda:

- Nos verdadeiros positivos, o Grad-CAM do XRV supera o a priori nas mesmas
  imagens (+0,074 [0,031; 0,121]). O do DINOv2 FT empata (−0,036 [−0,082;
  0,011]) e o do ResNet fica abaixo (−0,051 [−0,098; −0,003]).
- Nos falsos negativos, o Grad-CAM quase nunca cai na caixa (0,02 a 0,06) e
  vai para a borda da imagem. A média geral abaixo do a priori é puxada
  por esses casos.
- O IG do DINOv2 FT supera o a priori nos VP (+0,23 [0,19; 0,27]) e até nos FN.
  O do congelado, com a mesma arquitetura e a mesma entrada, acerta 0,02. A
  diferença vem do ajuste fino, e isso compensa em parte o resultado ruim do IG
  no teste de randomização: o mapa carrega estrutura genérica, mas o que
  localiza depende do modelo.

## Atalhos (DeGrave et al., 2021; Zech et al., 2018)

**Incidência AP x PA** (`auc_por_vista.csv`). Só a incidência já dá AUC de
0,716 [0,700–0,732], porque a prevalência é de 40% em AP e de 9% em PA. Dentro
de cada incidência, a AUC cai, mas segue bem acima de 0,5. No DINOv2 FT, por
exemplo, ela vai de 0,894 no geral para 0,833 [0,814–0,853] em AP e 0,894 em
PA, padrão que se repete em todos os modelos. Nesta tabela, a AUC é a do escore médio
das 3 sementes (por isso 0,894, e não a média das AUCs por semente, 0,892, usada
nos outros documentos). Parte do ganho global vem do
atalho, mas os modelos não se reduzem a ele.

**Borda da imagem** (`shortcut_border.csv`, faixa de 10% = 36% da área, em
todo o teste). Nos casos que o modelo chama de negativos (VN e FN), a energia
do Grad-CAM dos modelos com ajuste fino está na borda: 0,49 a 0,70 contra 0,36
da área. Nos VP, ela fica em 0,08 a 0,21. A leitura mais provável é esta: sem
evidência de opacidade, o pouco de evidência positiva que resta está em
marcadores de texto, eletrodos e bordas do campo. As figuras dos FN mostram
isso. O rollout põe 0,41 a 0,47 da massa na borda em todas as classes e aponta
para tokens de fundo. Esse comportamento é compatível com os tokens de norma
alta do DINOv2 (Darcet et al., ICLR 2024), mas aqui é hipótese, não teste.

## Figuras

- `figures/fig_casos_artigo.png`: 1 caso por categoria (VP, FP, FN, VN e
  perto do limiar), radiografia com caixa GT ao lado de Grad-CAM (4 modelos),
  IG e rollout. O contorno ciano é a região ≥ 0,5 do máximo, e o x marca o
  ponto do pointing game. Responde à crítica da AP1 (GT vs predição lado a
  lado).
- `figures/fig_casos_completo.png`: os 15 casos pré-registrados × 11 mapas.
- `figures/fig_pointing.png`, `figures/fig_randomizacao*.png`.

## Limitações que precisam ir para o artigo

1. O Grad-CAM é o único método que passa no teste de randomização. Os números
   de localização mais altos são do IG, que não passa de forma limpa. Isso
   precisa ser dito, e a conclusão principal deve se apoiar no Grad-CAM.
2. A localização é medida a 224 px. Caixas pequenas ocupam poucas células do
   Grad-CAM de 7×7, o que penaliza CNNs frente ao ViT (16×16).
3. Uma semente só (42) nos mapas. A variação entre sementes não foi medida.
4. O pointing game sem tolerância é estrito. O mapa a priori é a referência
   relevante, não o acaso.
5. O rollout explica só o token CLS, mas a cabeça usa [CLS; média dos patches].
