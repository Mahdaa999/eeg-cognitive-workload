# EEG-Based Cognitive Workload Analysis

An independent research project investigating EEG-based cognitive workload recognition using spectral feature extraction and classical machine learning.

The project emphasizes participant-wise evaluation and the limitations introduced by inter-subject variability.

## Research Questions

- To what extent do EEG spectral features distinguish workload-related conditions?
- How does estimated performance change when participants are kept separate across training and test folds?
- What limitations appear when predicting workload levels across different individuals?

## Dataset

This project uses the publicly available STEW (Simultaneous Task EEG Workload) dataset.

- 48 participants
- 14 EEG channels
- Sampling rate: 128 Hz
- 45 participants with valid task workload ratings
- Task workload ratings range from 4 to 9

The primary workload classification experiment uses two participant-level groups:

- Moderate workload: ratings 4–6 (20 participants)
- High workload: ratings 7–9 (25 participants)

The raw dataset is not included in this repository.

To specify the dataset location, set the `STEW_DATA_DIR` environment variable to the directory containing the STEW Dataset folder's parent directory, or adjust the configuration in `config.py` as needed.

## Methods

The project includes:

- Spectral feature extraction using Welch's power spectral density (PSD).
- Theta, alpha, and beta band features from 14 EEG channels.
- Non-overlapping 4-second analysis windows.
- Alternative feature extraction and filtering experiments.
- Logistic Regression, RBF-SVM, and Random Forest classifiers.
- Five-fold `GroupKFold` evaluation with participant-wise separation.
- Participant-level aggregation of window predictions.
- Exploratory feature statistics using Mann–Whitney U tests.
- Participant-level permutation testing.
- Exploratory Ridge regression.

The feature-level statistical tests were conducted without multiple-comparison correction and should be interpreted as exploratory.

Some exploratory scripts retain local path assumptions and may require configuration adjustments before execution. The main classification pipeline uses the centralized configuration in `config.py`.

## Selected Preliminary Results

The currently documented participant-level classification results using the original spectral feature set are:

| Model | Accuracy | Balanced Accuracy | High-Class F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.622 | 0.575 | 0.746 |
| SVM (RBF) | 0.622 | 0.575 | 0.746 |
| Random Forest | 0.578 | 0.550 | 0.678 |

These results are based on 45 participants. The reported F1-score represents the F1-score for the high-workload class, not macro-F1 or weighted-F1.

The results should not be interpreted as evidence of robust generalization to unseen individuals. In particular, the models showed limited sensitivity to the moderate-workload class.

A separate recording-condition classification experiment reported a Random Forest balanced accuracy of approximately 0.773 ± 0.027. This is a different task and must not be conflated with participant-level moderate-versus-high workload classification.

### Participant-Level Permutation Test

A participant-level permutation test with 1,000 permutations was conducted using the Logistic Regression evaluation pipeline.

- Observed balanced accuracy: 0.575
- Mean shuffled balanced accuracy: 0.4566
- 95th percentile of shuffled scores: 0.555
- Permutations with scores equal to or above the observed score: 34
- Permutation p-value: 0.035

The observed performance was higher than expected under the tested permutation null distribution. However, the modest balanced accuracy, limited participant sample, and class-specific prediction limitations warrant cautious interpretation.

The Ridge regression experiments did not outperform the mean-prediction baseline. See [`research_log.md`](research_log.md) for the recorded regression experiment details.

## Repository Contents

```text
eeg-cognitive-workload/
├── README.md
├── requirements.txt
├── .gitignore
├── config.py
├── extract_features.py
├── workload_models.py
├── permutation_test.py
├── experiments/
│   ├── feature_extraction/
│   ├── classification/
│   ├── regression/
│   └── statistical_analysis/
├── diagnostics/
│   ├── raw_data/
│   ├── artifacts/
│   └── features/
├── results/
│   ├── features/
│   ├── classification/
│   ├── regression/
│   └── figures/
├── data/
│   └── raw/
│       └── README.md
└── - `research_log.md` — exploratory research notes.
```

- `config.py` — dataset and output directory configuration.
- `extract_features.py` — primary spectral feature extraction script.
- `workload_models.py` — main classification pipeline.
- `permutation_test.py` — participant-level permutation test.
- `experiments/feature_extraction/` — alternative feature extraction experiments.
- `experiments/classification/` — classification experiments.
- `experiments/regression/` — exploratory regression experiments.
- `experiments/statistical_analysis/` — feature comparison and statistical analysis.
- `diagnostics/raw_data/` — raw EEG data inspection and auditing.
- `diagnostics/artifacts/` — signal artifact and jump inspection.
- `diagnostics/features/` — feature diagnostics.
- `results/` — experiment outputs.
- `paper/research_log.md` — exploratory research notes.

## Environment

The pinned dependencies are listed in [`requirements.txt`](requirements.txt).

The original environment used Python 3.13.9.

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data and Reproducibility

Raw EEG recordings and large intermediate feature matrices are excluded from version control.

The repository contains scripts and selected results intended to document the analysis workflow. Some exploratory experiments may require additional path configuration before they can be reproduced.

## Scope and Limitations

This is an exploratory research project. The reported results are preliminary and should not be interpreted as clinical findings or evidence of reliable workload recognition across unseen participants.