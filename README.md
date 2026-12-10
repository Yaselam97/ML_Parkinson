<div align="center">

<img src="docs/assets/banner.svg" alt="ML Parkinson — voice-based Parkinson's detection" width="100%"/>

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/> <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/> <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas"/> <img src="https://img.shields.io/badge/Random%20Forest%20%C2%B7%20F1%200.949-0d9488?style=for-the-badge" alt="Random Forest · F1 0.949"/>

<a href="#results"><b>Results</b></a> · <a href="#dataset"><b>Dataset</b></a> · <a href="#method"><b>Method</b></a> · <a href="#run-it"><b>Run it</b></a> · <a href="#limitations"><b>Limitations</b></a>

</div>

Binary classification of Parkinson's disease from biomedical voice measurements. Four
scikit-learn models are compared in a reproducible pipeline with cross-validation.

<p align="center">
  <img src="docs/assets/terminal.svg" width="100%" alt="Pipeline output: tuning and test metrics for four models"/>
  <br/><sub>Real output of <code>python main.py</code> (shortened)</sub>
</p>

## Results

Held-out test set (20 %, stratified, `random_state=42`):

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.897 | 0.931 | 0.931 | 0.931 |
| KNN | 0.897 | **0.963** | 0.897 | 0.929 |
| SVM (RBF) | 0.897 | 0.931 | 0.931 | 0.931 |
| **Random Forest** | **0.923** | 0.933 | **0.966** | **0.949** |

**Random Forest** gives the best F1 and the highest recall, which matters most in screening:
a missed patient costs more than a false alarm.

<table>
<tr>
<td width="50%"><img src="figures/confusion_rf.png" alt="Random Forest confusion matrix"/></td>
<td width="50%"><img src="figures/feature_importance_rf.png" alt="Random Forest feature importance"/></td>
</tr>
<tr>
<td align="center"><sub>Random Forest — confusion matrix</sub></td>
<td align="center"><sub>Most informative voice features</sub></td>
</tr>
</table>

The most informative features are **PPE** (pitch period entropy) and **spread1**, both
non-linear measures of fundamental-frequency variation.

## Dataset

[UCI Parkinson's dataset](https://archive.ics.uci.edu/dataset/174/parkinsons) — 195 voice recordings,
22 acoustic features (jitter, shimmer, noise ratios, non-linear dynamics).
147 recordings are from people with Parkinson's and 48 from healthy controls, so the classes are imbalanced.

## Method

1. **Exploration** — class distribution and a 2-D PCA projection of the training set
2. **Stratified train/test split** (80/20) to keep the class ratio in both sets
3. **Scaling** with `StandardScaler`, fitted on the training set only (not needed for Random Forest)
4. **Model selection** with `GridSearchCV` and 5-fold `StratifiedKFold` for each model:

   | Model | Tuned hyper-parameters | Best |
   |---|---|---|
   | Logistic Regression | `C` | `C=10` |
   | KNN | `n_neighbors`, `weights`, `p` | `k=3`, uniform, Manhattan |
   | SVM (RBF) | `C`, `gamma` | `C=10`, `gamma=scale` |
   | Random Forest | `n_estimators`, `max_depth`, `min_samples_split` | 200 trees, no depth limit |

5. **Evaluation** on the untouched test set: accuracy, precision, recall, F1 and confusion matrices

A step-by-step explanation of every choice (in Italian) is in [`docs/methodology-it.md`](docs/methodology-it.md).

## Run it

```bash
git clone https://github.com/Yaselam97/ML_Parkinson.git
cd ML_Parkinson
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Figures are written to `figures/` and metrics to `reports/`.

## Project structure

```
├── main.py                 # full pipeline: EDA → split → tuning → evaluation → plots
├── data/parkinsons.data    # UCI dataset
├── figures/                # confusion matrices, feature importance, PCA, class distribution
├── reports/                # metrics_comparison.csv, feature_importance_rf.csv
└── docs/methodology-it.md  # detailed methodology (Italian)
```

## Limitations

- The dataset is small (195 recordings) and contains **several recordings per person**.
  The split is done by recording, not by person, so recordings of the same person can appear in
  both training and test sets. A subject-level split (e.g. `GroupKFold`) would give a stricter,
  probably lower, estimate of performance on new patients.
- This is an educational project, not a medical device.

## Author

**Yassine El Amrati** — [GitHub](https://github.com/Yaselam97) · [LinkedIn](https://www.linkedin.com/in/yassine-el-amrati/)
