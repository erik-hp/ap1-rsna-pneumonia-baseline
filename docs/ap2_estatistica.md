# AP2: comparações estatísticas, subgrupos e análise de erro (Seção 7)

Tudo aqui sai das predições já salvas e dos pesos publicados (semente 42 nos
mapas). Nada foi retreinado. As decisões E1 a E6 estão no docstring de
`src/rsna_baseline/stats.py` e foram fixadas antes de rodar.

## Arquivos

| Arquivo | Função |
| --- | --- |
| `src/rsna_baseline/stats.py` | DeLong (comum e agrupado por paciente), Holm, subgrupos com bootstrap, taxas e sobreposição de erros, seleção dos casos típicos |
| `scripts/build_test_metadata.py` | metadados do teste: incidência, sexo, idade (DICOM), nº de caixas e área da união (rótulos) |
| `scripts/run_stats.py` | gera todas as tabelas de `results/ap2_stats/` (~10 min em CPU) |
| `scripts/select_error_cases.py` | pré-registro dos casos de erro típicos (commit 1f05982, **antes** de qualquer mapa) |
| `scripts/error_case_maps.py` | Grad-CAM desses casos a partir dos pesos (CPU, ~1 min) |
| `scripts/plot_stats.py` | `fig_subgrupos.png` e `fig_erros_tipicos.png` |
| `notebooks/ap2_reproducao_pesos.ipynb`, seção 7.5 | regenera DeLong, subgrupos (estimativa pontual) e a figura de erros a partir dos pesos e confere com o publicado |

## 1. DeLong pareado entre os modelos principais (`delong_pareado.csv`)

Escore por imagem = média das 3 sementes (E1). Por isso as AUCs aqui (DINOv2 FT
0,894) são as do escore médio, e não a média das AUCs por semente (0,892) das
outras tabelas. As 5.637 imagens vêm de 2.352 pacientes NIH, então o DeLong
comum, que assume imagens independentes, subestima o erro-padrão. A versão
principal é a de Obuchowski (1997), com os componentes somados por paciente. O
erro-padrão agrupado é 1,01 a 1,20 vez o comum (mediana 1,12). Holm sobre os 15
pares.

| Comparação (a − b) | ΔAUC | IC 95% | p Holm | p Holm, pior semente isolada |
| --- | --- | --- | --- | --- |
| DINOv2 FT − ResNet50 FT | +0,010 | [0,005; 0,015] | 1e-4 | 2e-4 |
| DINOv2 FT − XRV FT | +0,019 | [0,012; 0,025] | 2e-7 | 6e-7 |
| **ResNet50 FT − XRV FT** | +0,009 | [0,003; 0,014] | 0,004 | **0,14** |
| DINOv2 FT − DINOv2 congelado | +0,035 | [0,027; 0,043] | <1e-14 | <1e-11 |
| ResNet50 FT − ResNet50 congelado | +0,036 | [0,028; 0,045] | <1e-15 | <1e-10 |
| DINOv2 congelado − ResNet50 congelado | +0,011 | [0,004; 0,018] | 0,004 | 0,018 |
| XRV FT − DINOv2 congelado | +0,016 | [0,008; 0,025] | 4e-4 | 0,013 |
| qualquer DL − RF (TP1) | +0,037 a +0,083 | todos > 0 | <1e-11 | <1e-7 |

Leitura para o artigo:

- Todas as 15 diferenças sobrevivem a Holm com o escore médio, e o DeLong
  concorda com o bootstrap pareado que já existia (`ap2_finetune/paired_differences.csv`).
- **ResNet50 FT > XRV FT não é robusto.** Com o escore médio, p Holm = 0,004.
  Mas, repetindo o teste com cada semente isolada, a diferença cai a +0,005 na
  semente 42 e o p Holm sobe a 0,14. A frase segura é "ResNet50 FT ≥ XRV FT,
  com evidência fraca". Isso pesa na conclusão "pré-treino geral × médico", que
  já tinha as ressalvas de grade de LR na borda (`docs/ap2_finetune.md`).
- DINOv2 FT > ResNet50 FT se mantém em todas as sementes, mas o efeito é
  pequeno (+0,010 a +0,014). A seção 2 mostra de onde ele vem.

## 2. Subgrupos (`subgrupos.csv`, `subgrupos_diferencas.csv`, `subgrupos_contrastes.csv`)

IC 95% por bootstrap de pacientes NIH (E5). Nos estratos de caixa, a AUC é a dos
positivos do estrato contra todos os negativos (E4). Tercis de área da união das
caixas nos positivos do teste: T1 < 5,7% da imagem, T2 de 5,7% a 13,0%, T3 > 13,0%.
Figura: `results/ap2_stats/figures/fig_subgrupos.png`.

DINOv2 FT:

| Estrato | n pos / neg | AUC [IC 95%] | Sensibilidade | Especificidade |
| --- | --- | --- | --- | --- |
| Todos | 1.324 / 4.313 | 0,894 [0,881; 0,906] | 0,83 | 0,78 |
| AP | 1.046 / 1.548 | 0,833 [0,812; 0,853] | **0,88** | **0,54** |
| PA | 278 / 2.765 | 0,894 [0,872; 0,912] | **0,65** | **0,91** |
| Feminino / Masculino | 485 / 1.800; 839 / 2.513 | 0,901 / 0,889 | 0,83 / 0,84 | 0,80 / 0,76 |
| <30, 30–44, 45–59, ≥60 anos | 301 a 490 pos | 0,902 / 0,912 / 0,888 / 0,879 | 0,82 a 0,85 | 0,76 a 0,80 |
| 1 caixa / ≥2 caixas | 589 / 735 | 0,851 / 0,929 | 0,75 / 0,90 | — |
| Área T1 / T2 / T3 | 442 / 441 / 441 | 0,824 / 0,909 / 0,950 | 0,70 / 0,86 / 0,95 | — |

Achados:

1. **Incidência é o eixo que mais muda o comportamento.** A AUC dentro de AP é
   menor que dentro de PA em todos os modelos (Δ AP−PA de −0,04 a −0,06, todos
   com IC abaixo de zero). Mais importante: com um limiar único, a
   sensibilidade é 0,88 em AP e 0,65 em PA, e a especificidade é 0,54 em AP e
   0,91 em PA. O modelo age como se a incidência fosse uma probabilidade a
   priori: em AP quase tudo vira positivo, em PA quase nada. Isso é coerente
   com o atalho de incidência da Seção 6 (só a incidência dá AUC 0,716). No RF
   o efeito é extremo (sensibilidade 0,30 em PA). Um limiar por incidência
   corrigiria parte disso, mas não foi feito (seria escolher limiar com
   informação de grupo, a pré-registrar).
2. **Sexo e idade não mostram diferença.** Δ F−M de +0,007 a +0,014, todos os IC
   cruzam zero. As faixas etárias têm IC sobrepostos. Ausência de evidência,
   com ~300 positivos por faixa; não é prova de equidade.
3. **Tamanho da lesão domina os FN.** A sensibilidade do DINOv2 FT vai de 0,70
   (T1) a 0,95 (T3). Área e incidência andam juntas (mediana da área 10,4% em AP e 4,7% em PA;
   60% dos positivos PA estão em T1),
   então foi ajustada uma regressão logística de FN entre os positivos, com
   erro-padrão agrupado por paciente (`fn_logistica_dinov2_ft.csv`): área T1 vs
   T2 OR 2,16 [1,48; 3,17], T3 vs T2 OR 0,46 [0,27; 0,78], AP vs PA OR 0,35
   [0,24; 0,51]. Sexo, idade e nº de caixas não entram (IC cruzam 1). Os dois
   efeitos persistem quando ajustados um pelo outro: lesão pequena é perdida mais, e a mesma lesão é
   perdida mais em PA.
4. **A vantagem do DINOv2 FT sobre o ResNet50 FT está nas lesões pequenas.** Em
   T1, +0,032 [0,022; 0,043]; em 1 caixa, +0,028; em PA, +0,024. Em T3 a
   diferença some (−0,005 [−0,010; 0,000]) e em ≥2 caixas também (−0,004). A
   explicação plausível, não testada, é a resolução da representação: o ViT
   vê 16×16 patches e o ResNet 7×7 na última camada, com a mesma entrada de
   224 px. Para o artigo: "o ganho do ViT se concentra em opacidades pequenas".
5. Diferenças entre modelos dentro de estrato têm Holm sobre os 14 estratos de
   cada comparação (`p_holm_estratos`). Com 2.000 reamostragens, p < 0,001 é o
   piso.

## 3. Análise de erro (`taxas_de_erro.csv`, `sobreposicao_erros_ft.csv`)

Predição = voto das 3 sementes no limiar de Youden de cada uma.

- **Os FP são quase todos "No Lung Opacity / Not Normal".** A taxa de FP do
  DINOv2 FT é 37,3% nessa classe e 1,0% em "Normal" (RF: 41% e 5,4%). Ou seja,
  o modelo separa bem normal de anormal e confunde pneumonia com outras
  anormalidades (derrame, atelectasia, cardiomegalia, dispositivos). É o erro
  clinicamente esperado de um classificador binário treinado com essa
  definição de negativo, e deve ser dito assim no artigo.
- **FP em AP: 45,5%; em PA: 8,8%. FN em PA: 35,3%; em AP: 11,0%.** É o mesmo
  achado 1 visto do lado dos erros.
- **Os erros são em boa parte compartilhados.** Dos positivos, 11,3% são
  perdidos pelos 3 modelos de ajuste fino; dos negativos, 14,2% são FP nos 3.
  Esses casos são candidatos a ruído de rótulo ou ambiguidade real; não
  verificamos isso.

## 4. Figura de erros típicos (`figures/fig_erros_tipicos.png`)

Responde à crítica da AP1 (faltavam radiografias com GT ao lado da predição).
A figura da Seção 6 (`fig_casos_artigo.png`) mostra os casos **extremos**
(maior confiança). Esta mostra os **típicos**, com regra pré-registrada no
commit 1f05982 antes de qualquer mapa: entre os erros do DINOv2 FT (semente
42), o caso de escore mais próximo da mediana em cada tercil de área (FN) e em
cada classe × incidência (FP). São 7 casos. Colunas: radiografia com caixa GT e
Grad-CAM dos 3 modelos de ajuste fino (o único método que passou na
randomização), com o escore e o limiar de cada modelo.

Conferência (`maps_erros_conferencia.json`): escores recalculados em CPU a
partir dos pesos publicados diferem no máximo 0,003 do `predictions_test.csv`,
com a mesma classe nos 7 casos. Nos 3 FN, o mapa bate com o salvo pela Seção 6
na GPU (diferença relativa máxima 3e-4).

O que a figura mostra (leitura qualitativa, 7 casos):

- **FN**: o Grad-CAM do DINOv2 FT vai para a borda e para o diafragma, nunca
  para a caixa. O do ResNet50 FT é **nulo** em 2 dos 3 FN (nenhuma região com
  gradiente positivo). Nos positivos do teste, isso acontece em 15,4% dos FN do
  ResNet e em 0% dos de XRV e DINOv2 (`maps_positives.npz`). É o mesmo padrão
  quantificado em `shortcut_border.csv`: sem opacidade, o pouco de evidência
  vem de bordas e marcadores.
- Os FN típicos do DINOv2 não são erros de todos: o XRV FT acerta os FN de área
  T2 e T3 (p = 0,76 e 0,84 com limiar 0,54) e o mapa dele cai sobre a caixa
  em T2. A complementaridade sugere que um ensemble ajudaria; não foi testado.
- **FP**: nos FP "Not Normal", o XRV (e o ResNet no caso AP) aponta para
  regiões densas centrais e peri-hilares, compatíveis com outra anormalidade;
  o ResNet tem mapa nulo no FP "Not Normal / PA", que ele mesmo classifica
  como negativo. Nos FP "Normal", o escore fica perto do limiar (0,33 a 0,36
  para limiar 0,28) e os mapas do DINOv2 ficam na base e na borda, sem foco.

## Limitações

1. O DeLong agrupado assume que pacientes são independentes, o que vale com o
   split por paciente NIH. Ele trata as 3 sementes como um escore só; a
   variação entre sementes foi checada à parte (coluna `p_holm_max_sementes`).
2. Subgrupos foram escolhidos antes de olhar, mas são 14 estratos × 5 modelos.
   Só as diferenças entre modelos têm correção (Holm por comparação); os IC
   por estrato são marginais.
3. Os estratos de caixa comparam positivos de um tamanho com todos os
   negativos. Não existe "tamanho" para negativos, então a AUC por tamanho mede
   detectabilidade, não desempenho numa população.
4. Idade: 2 imagens com idade > 100 (erro de cabeçalho) ficaram fora das faixas.
5. A figura de erros tem 7 casos e é qualitativa. As afirmações quantitativas
   vêm das tabelas acima e de `results/ap2_explain/`.
