# Credit Risk Modeling & MLOps

Projeto de portfólio para previsão de inadimplência e apoio à decisão de crédito, usando a base **Default of Credit Card Clients** da UCI.

> **Escopo e responsabilidade:** projeto educacional. Não é um motor de concessão de crédito pronto para produção, não estima PD regulatória e não deve ser usado para decisões reais. A base é histórica (Taiwan, 2005), não representa clientes brasileiros nem financiamento automotivo.

## Objetivo de negócio

Estimar a probabilidade de inadimplência no próximo mês e demonstrar como transformar scores em decisões operacionais transparentes. O projeto compara um baseline interpretável (Regressão Logística) com modelos não lineares (Random Forest e HistGradientBoosting), seleciona threshold apenas na validação e reserva o teste para avaliação final.

## Base de dados

- Fonte: [UCI — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- DOI: https://doi.org/10.24432/C55S3H
- 30.000 observações, 23 atributos explicativos e target binário.
- Target original: `default payment next month` (1 = default, 0 = não default).
- Licença indicada pela UCI: CC BY 4.0. Preserve a atribuição e indique modificações.
- Download programático via `ucimlrepo`; nenhum dado é versionado no Git.

## Como executar

Python recomendado: 3.11.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

Abra `notebooks/01_credit_risk_end_to_end.ipynb` e execute as células em ordem. A primeira execução requer internet para obter a base UCI. Para tracking local:

```bash
mlflow ui --backend-store-uri ./mlruns
```

## Estrutura

```text
credit-risk-mlops/
├── data/                 # vazia; dados baixados localmente
├── docs/                 # decisões, model card, dicionário
├── models/               # artefatos locais (não versionados)
├── notebooks/            # EDA, modelagem e comunicação
├── reports/              # métricas e figuras geradas
├── src/                  # funções reutilizáveis
├── tests/                # testes básicos
├── .github/workflows/    # CI
├── requirements.txt
└── README.md
```

## Fluxo de ML

1. Aquisição e auditoria: schema, tipos, valores ausentes, duplicatas, faixas e categorias inválidas.
2. EDA: distribuição do target, perfil das variáveis, relações e hipóteses.
3. Split estratificado: 60% treino, 20% validação, 20% teste. O teste fica intocado até a avaliação final.
4. Pré-processamento dentro de `Pipeline`/`ColumnTransformer`: imputação e escala para numéricas; imputação e one-hot encoding para categóricas.
5. Comparação de modelos e métricas: ROC-AUC, PR-AUC, recall, precision, F1, matriz de confusão, Brier score e calibração.
6. Threshold: selecionado na validação usando uma função de custo ilustrativa, explicitamente parametrizada. Não é uma política de crédito real.
7. Explicabilidade: coeficientes do baseline; SHAP opcional para modelo de árvore.
8. Tracking: MLflow registra parâmetros, métricas e artefatos.
9. Monitoramento: exemplo de PSI para drift de features e monitoramento de performance quando labels chegam.
10. Governança: model card, limitações, fairness e revisão humana.

## Decisões metodológicas importantes

- O `ID` é excluído dos preditores.
- O pré-processamento é ajustado somente no treino para evitar leakage.
- O split é estratificado porque a base é transversal e não contém uma coluna temporal individual adequada para um backtest temporal. **Não alegamos validação out-of-time.**
- A base não tem missing values reportados na descrição da UCI, mas o pipeline verifica e trata ausências de forma defensiva.
- Duplicatas exatas e duplicidade de identificador são auditadas. Não removemos linhas automaticamente sem avaliar a regra de negócio.
- Códigos categóricos não documentados são agrupados em `Other/Unknown` com regra documentada.
- Atributos sensíveis/demográficos são mantidos apenas para análise exploratória controlada e avaliação de fairness; a versão de produção exigiria política legal, ética e de risco. O notebook permite comparar um cenário sem `SEX`, `AGE`, `MARRIAGE` e `EDUCATION`.
- A base não possui renda, emprego, valor de veículo, entrada, prazo do financiamento ou data de contratação; não inventar essas variáveis nem extrapolar resultados para financiamento automotivo.

## Critérios de aceite

- Execução limpa de ponta a ponta.
- Métricas calculadas em validação e teste, sem tuning no teste.
- Threshold justificado por custos assumidos e análise de sensibilidade.
- Artefatos reproduzíveis e dependências documentadas.
- Limitações, riscos e decisão de negócio documentados.

## Próximas evoluções

- Adicionar XGBoost/LightGBM como dependências opcionais e comparar com o baseline.
- Implementar validação temporal quando uma base com datas adequadas estiver disponível.
- Adicionar DVC para versionamento de dados/artefatos e Evidently para relatórios de drift.
- Criar API de inferência com FastAPI, testes de contrato e container Docker.
- Construir dashboard executivo com volume aprovado/revisado, taxa de default estimada e trade-off de custos.
