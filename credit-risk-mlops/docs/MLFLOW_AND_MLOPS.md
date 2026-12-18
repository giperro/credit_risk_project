# MLOps design

## Implemented in this repository
- Reproducible random seed and split.
- Scikit-learn Pipelines prevent preprocessing leakage.
- MLflow local experiment tracking (parameters, validation/test metrics and model artifact).
- Joblib model serialization.
- Unit tests and GitHub Actions CI.
- PSI utility for numeric feature drift.
- Model Card and Decision Log.

## Suggested production evolution
1. **Data/versioning:** DVC or lakehouse table snapshots; immutable training dataset and schema.
2. **Experiment tracking:** MLflow Tracking Server with access controls and artifact store.
3. **Registry:** stage transitions (candidate/staging/production/archived), approvals and lineage.
4. **CI/CD:** unit, integration, data-contract, model-quality and security tests before deployment.
5. **Serving:** batch scoring or FastAPI; input schema validation and idempotency.
6. **Monitoring:** input quality, missingness, PSI, prediction distribution, latency, failure rate, calibration and performance once labels mature.
7. **Alerting:** thresholds based on baseline and operational tolerance; PSI heuristics (e.g. 0.1/0.25) are not universal laws.
8. **Retraining:** triggered by evidence, not blindly scheduled; compare challenger against champion and require approval.
9. **Governance:** model inventory, access control, audit logs, model validation independent from development, fairness and explainability review.

## Monitoring distinction
- Data drift: change in X distribution.
- Prediction drift: change in score distribution.
- Concept drift: change in P(Y|X).
- Performance deterioration: change in measured metrics after labels become available.
