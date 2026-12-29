
## Regression experiment — 2026-10-11

### Objective
Explore whether participant-level EEG spectral features predict
self-reported task workload ratings.

### Data and target
- Dataset: STEW.
- Recording condition: task recordings (`hi`).
- Participants with valid task ratings: 45.
- Target: continuous self-reported task rating, range 4–9.
- Features: 42 spectral features (theta, alpha, beta bands across channels).
- Unit of analysis: participant; window features were averaged per participant.

### Evaluation
- Five-fold cross-validation with shuffle=True and random_state=42.
- Ridge regression with StandardScaler and alpha values 1, 100, 1000.
- Mean-prediction DummyRegressor used as a baseline.
- Metrics: MAE, RMSE, Spearman correlation.

### Preliminary results
- Baseline: MAE 1.246, RMSE 1.432.
- Original features, Ridge alpha=1000: MAE 1.423, RMSE 1.807,
  Spearman rho 0.006.
- Filtered features, Ridge alpha=1000: MAE 1.559, RMSE 2.472,
  Spearman rho -0.023.

### Interpretation and limitations
The tested Ridge models did not outperform the mean baseline in MAE.
The near-zero Spearman correlations provide no evidence of useful
rank-order prediction in this experiment. Results are exploratory:
only 45 participants were available, and hyperparameters were compared
on the same cross-validation setup. The best alpha must not be treated
as an independently validated optimum. No claim of statistical
significance or generalizable prediction is justified.

### Next steps
Inspect feature scales and participant-level feature distributions.
Then decide whether a carefully controlled, simpler analysis is warranted.
