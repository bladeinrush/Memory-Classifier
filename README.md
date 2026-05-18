# Memory Dump Malware Classifier

![ML](https://img.shields.io/badge/ML-Random%20Forest-green) ![Accuracy](https://img.shields.io/badge/Accuracy-99.79%25-brightgreen) ![AUC](https://img.shields.io/badge/ROC%20AUC-99.97%25-brightgreen)

A machine learning classifier that identifies malware type from **memory dump features** — distinguishing between Benign, Ransomware, Spyware, and Trojan samples with 99.79% accuracy

## Results

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Benign | 1.0000 | 1.0000 | 1.0000 | 27,195 |
| Ransomware | 0.9960 | 0.9959 | 0.9960 | 8,861 |
| Spyware | 0.9963 | 0.9967 | 0.9965 | 8,970 |
| Trojan | 0.9945 | 0.9942 | 0.9943 | 7,782 |
| **Overall** | **0.9979** | **0.9979** | **0.9979** | **52,808** |

| Metric | Score |
|---|---|
| Accuracy | 99.79% |
| Macro F1 | 99.67% |
| Macro ROC AUC | 99.97% |
| Macro Average Precision | 99.88% |
| OOB Score | 88.11% |


## How It Works

```
Memory Dump Features (CSV)
        │
        ▼
  Random Forest Classifier
  ├── 120 estimators
  ├── balanced_subsample (handles class imbalance)
  ├── OOB validation
  └── n_jobs=-1 (parallel)
        │
        ▼
  Classification: Benign / Ransomware / Spyware / Trojan
        │
        ▼
  Outputs: metrics, confusion matrix, ROC curves,
           PR curves, feature importance
```

---

## Project Structure

```
memory_classifier/
├── memory_classifier.py          # Main classifier script
├── CMP510_training_dataset2.csv  # Training data
├── CMP510_testing_dataset2.csv   # Test data
├── Citations2.txt                # References
└── results/
    ├── metrics.json              # Full metrics
    ├── classification_report.txt # Per-class report
    ├── confusion_matrix.png      # Confusion matrix plot
    ├── roc_curves.png            # ROC curves per class
    ├── pr_curves.png             # Precision-recall curves
    ├── feature_importance.png    # Top 15 features
    ├── top_features.csv          # Feature importance values
    ├── per_class_metrics.csv     # Per-class detailed metrics
    └── class_distribution.png   # Training set distribution
```

---

## Usage

```bash
# Install dependencies
pip install pandas scikit-learn matplotlib

# Run with default paths
python memory_classifier.py

# Run with custom paths
python memory_classifier.py \
  --train CMP510_training_dataset2.csv \
  --test CMP510_testing_dataset2.csv \
  --outdir results/
```

## Key Design Choices

- **`balanced_subsample`** — handles class imbalance without oversampling
- **OOB score** — built-in out-of-bag validation, no separate validation set needed
- **One-vs-rest ROC/PR curves** — per-class evaluation for multi-class problem
- **Feature importance** — top 15 most discriminative memory features identified
- **Full CLI** — argparse interface for flexible usage


## Outputs

All outputs are saved automatically to the output directory:

- `metrics.json` — accuracy, F1, ROC AUC, average precision
- `classification_report.txt` — full per-class report
- `confusion_matrix.png` — visual confusion matrix
- `roc_curves.png` — one-vs-rest ROC per class
- `pr_curves.png` — precision-recall curves
- `feature_importance.png` — top 15 features chart
- `top_features.csv` — feature importance values

---

## Disclaimer

This project was developed for academic purposes. Datasets used are for educational use only.
