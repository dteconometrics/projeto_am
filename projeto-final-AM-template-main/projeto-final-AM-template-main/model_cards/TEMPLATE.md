# Model Card: <Nome do Modelo>

> Preencha este template com base no modelo principal atribuido ao seu grupo. Substitua os campos `<...>` pelos valores reais. Nao deixe campos em branco; use "N/A" quando nao aplicavel.

## 1. Detalhes do modelo

- **Nome:** <ex.: TabPFN-2.5>
- **Versao:** <ex.: 2.5.1>
- **Autores originais:** <ex.: Hollmann et al., 2025>
- **Repositorio oficial:** <URL>
- **Licenca do codigo:** <ex.: Apache 2.0>
- **Licenca dos pesos pre-treinados (se aplicavel):** <ex.: nao-comercial; uso academico permitido>
- **Familia arquitetural:** <ex.: foundation model transformer com in-context learning>
- **Hiperparametros principais:** <listar; indicar se foi feita busca via Optuna>

## 2. Uso pretendido

- **Caso de uso primario:** classificacao supervisionada em dados tabulares.
- **Casos de uso fora de escopo:** <ex.: dados nao-IID, series temporais, dados de imagem>
- **Usuarios pretendidos:** <ex.: pesquisadores e praticantes de ML em problemas tabulares>

## 3. Dados de treino e avaliacao

- **Origem dos dados (treino):** <ex.: pre-treinado pelos autores em 130M de datasets sinteticos>
- **Origem dos dados (avaliacao neste projeto):** 30 datasets do TabArena-v0.1.
- **Estrategia de split:** 70/30 estratificado por classe, seed=<n>.
- **Pre-processamento:** <descrever>

## 4. Metricas alcancadas

| Metrica | Media (30 datasets) | Desvio | Ranking medio |
|---|---|---|---|
| AUC OVO | <0.0000> | <0.0000> | <0.0> |
| Accuracy | <0.0000> | <0.0000> | <0.0> |
| G-Mean | <0.0000> | <0.0000> | <0.0> |
| Cross-Entropy | <0.0000> | <0.0000> | <0.0> |
| Tempo total (s) | <0.0> | <0.0> | <0.0> |

### Resultados por regime

- **Tamanho do dataset:** <pequeno: AUC=...; medio: AUC=...; grande: AUC=...>
- **Numero de classes:** <binario: AUC=...; multiclasse: AUC=...>
- **Proporcao categorica:** <baixa: AUC=...; alta: AUC=...>
- **Missing values:** <com NaN: AUC=...; sem NaN: AUC=...>

## 5. Comparacao estatistica

- **Friedman + post-hoc:** <descrever ranking e grupos estatisticamente equivalentes>
- **Bayesian signed-rank com ROPE=0.01 em AUC:** <descrever pares com p_equivalent acima de 0.95>

## 6. Limitacoes conhecidas

- <ex.: TabPFN-2.5 e limitado a 50K linhas e 2K colunas; em datasets maiores precisa de subamostragem ou destilacao>
- <ex.: requer GPU com pelo menos 8 GB de VRAM para datasets medios>
- <ex.: nao funciona bem em dados altamente desbalanceados sem rebalanceamento>

## 7. Consideracoes eticas

- **Riscos de uso indevido:** <ex.: vies herdado dos dados de pre-treinamento sintetico, decisoes opacas em dominios sensiveis>
- **Impacto ambiental:** <energia consumida durante tuning; latencia de inferencia>
- **Recomendacoes de auditoria:** <ex.: comparar predicoes com baseline interpretavel como EBM antes de deploy>

## 8. Reprodutibilidade

- **Ambiente:** Python <3.11>, dependencias fixadas em `pyproject.toml`.
- **Hardware utilizado:** <CPU/GPU, RAM, tempo total de execucao>
- **Comandos para reproduzir:**
  ```bash
  uv sync
  python -m src.pipeline.run_all --include-group-model --seed 42
  ```
- **Hash do commit:** <git rev-parse HEAD>

## 9. Referencias

- <citacao do paper original>
- Demsar, J. (2006). Statistical comparisons of classifiers over multiple datasets. JMLR.
- Benavoli, A., Corani, G., Demsar, J., Zaffalon, M. (2017). Time for a Change: a Tutorial for Comparing Multiple Classifiers Through Bayesian Analysis. JMLR.
