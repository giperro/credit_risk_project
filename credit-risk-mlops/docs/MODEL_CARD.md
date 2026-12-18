# Model Card — Credit Default Next Month

## Intended use
Educational portfolio project to demonstrate binary risk modeling, decision analysis, explainability and ML lifecycle practices.

## Out of scope
Real credit approval, production PD, regulatory capital, IFRS 9/ECL, Brazilian credit underwriting, automotive financing decisions or individual customer decisions.

## Data
UCI Default of Credit Card Clients, Taiwan, historical data from 2005. 30,000 records, 23 explanatory features. Target is default payment next month.

## Target
`default_next_month = 1` indicates observed default in the following month; `0` otherwise. This definition must not be conflated with a regulatory 90+ DPD definition or a 12-month PD.

## Training and evaluation
Stratified train/validation/test split. Preprocessing is fitted only on training data. Threshold is selected on validation only. Test set is held out for final reporting. Metrics include ROC-AUC, PR-AUC, precision, recall, F1 and Brier score.

## Decision policy
Threshold optimization uses configurable illustrative false-positive and false-negative costs. These are pedagogical assumptions, not calibrated financial losses. A production policy would require expected loss, exposure, recovery, approval capacity, pricing, legal constraints and risk appetite.

## Fairness and sensitive attributes
The dataset includes sex, age, marital status and education. Their use requires legal and governance review. The notebook includes a feature-exclusion sensitivity scenario and recommends group-level error analysis. Fairness metrics alone do not establish legal compliance.

## Known limitations
- Taiwan credit-card data from 2005; not representative of Brazil today.
- Cross-sectional rows do not support a true out-of-time validation.
- No income, employment, vehicle, down-payment, loan-term or collateral variables.
- No causal interpretation.
- Calibration and threshold performance may change under distribution shift.
- Predictions are not causal explanations and SHAP values are not causal effects.

## Risks
Data drift, concept drift, sample bias, proxy discrimination, label delay, leakage, calibration deterioration and misuse as an automated decision rule.

## Human oversight
Any real lending deployment requires independent validation, legal/compliance review, documented policy, monitoring, appeal/human review processes and approval by accountable risk owners.
