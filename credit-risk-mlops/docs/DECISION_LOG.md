# Decision Log

## D001 — Dataset selection
**Decision:** UCI Default of Credit Card Clients.
**Reason:** small enough for local reproducibility; clear binary target; historical repayment, bill and payment features.
**Trade-off:** not Brazilian or automotive credit; no time axis per record for out-of-time validation.

## D002 — Split strategy
**Decision:** stratified 60/20/20 train/validation/test.
**Reason:** preserve target prevalence while providing a validation set for threshold/model decisions.
**Trade-off:** random split estimates generalization within this historical sample, not future-period performance.

## D003 — Baseline and challengers
**Decision:** Logistic Regression, Random Forest, HistGradientBoosting.
**Reason:** interpretable baseline plus tree ensembles with different inductive biases.
**Trade-off:** no claim that one algorithm is universally best; compare on identical splits and business costs.

## D004 — Threshold selection
**Decision:** optimize an explicitly illustrative FP/FN cost function on validation.
**Reason:** default threshold 0.5 is not automatically aligned to business outcomes.
**Trade-off:** assumed cost ratio is not a real loss model; conduct sensitivity analysis and obtain business approval in real use.

## D005 — Sensitive attributes
**Decision:** run a sensitivity scenario excluding demographic features; retain attributes for controlled fairness diagnostics only.
**Reason:** assess whether performance and errors materially change.
**Trade-off:** exclusion alone does not remove proxy effects or guarantee fairness.
