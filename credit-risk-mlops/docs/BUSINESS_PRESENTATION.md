# Business presentation outline

1. **Problem:** identify customers with elevated probability of default; support prioritization, not automatic rejection.
2. **Data:** UCI Taiwan credit-card sample, 2005; 30k observations; clear target horizon; limitations.
3. **Method:** EDA, data-quality controls, leakage-safe preprocessing, stratified split, Logistic Regression vs tree ensembles.
4. **Model choice:** compare ROC-AUC, PR-AUC, precision, recall, Brier and stability; explain why one metric alone is insufficient.
5. **Decision threshold:** show FP/FN trade-off under an explicitly assumed cost matrix; request business validation of costs.
6. **Explainability:** global drivers and individual case explanations; association is not causation.
7. **Risk controls:** fairness, representativeness, calibration, data drift, delayed labels, monitoring and human oversight.
8. **Recommendation:** advance to out-of-time validation and independent model review; do not deploy directly.
