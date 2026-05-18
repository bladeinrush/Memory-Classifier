#!/usr/bin/env python3
import argparse
import json
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    average_precision_score, roc_auc_score
)
from sklearn.preprocessing import label_binarize


def build_target(series: pd.Series) -> pd.Series:
    def mapper(value: str) -> str:
        value = str(value)
        if value == "Benign":
            return "Benign"
        return value.split("-")[0]
    return series.map(mapper)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CMP510 memory-dump classifier (Benign/Spyware/Ransomware/Trojan)"
    )
    parser.add_argument("--train", default="CMP510_training_dataset2.csv", help="Training CSV path")
    parser.add_argument("--test", default="CMP510_testing_dataset2.csv", help="Testing CSV path")
    parser.add_argument("--outdir", default="outputs_memory_classifier", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)

    train["target"] = build_target(train["Category"])
    test["target"] = build_target(test["Category"])

    X_train = train.drop(columns=["Category", "Class", "target"])
    X_test = test.drop(columns=["Category", "Class", "target"])
    y_train = train["target"]
    y_test = test["target"]

    model = RandomForestClassifier(
        n_estimators=120,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
        oob_score=True,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    classes = list(model.classes_)

    accuracy = accuracy_score(y_test, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    per_class = pd.DataFrame(
        precision_recall_fscore_support(y_test, y_pred, labels=classes, zero_division=0)[:4],
        index=["precision", "recall", "f1", "support"],
    ).T
    per_class.insert(0, "class", classes)

    y_test_bin = label_binarize(y_test, classes=classes)
    roc_auc = {}
    avg_precision = {}
    roc_points = {}
    pr_points = {}

    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
        precision_curve, recall_curve, _ = precision_recall_curve(y_test_bin[:, i], y_proba[:, i])
        roc_auc[cls] = float(auc(fpr, tpr))
        avg_precision[cls] = float(average_precision_score(y_test_bin[:, i], y_proba[:, i]))
        roc_points[cls] = (fpr, tpr)
        pr_points[cls] = (recall_curve, precision_curve)

    per_class["roc_auc"] = per_class["class"].map(roc_auc)
    per_class["avg_precision"] = per_class["class"].map(avg_precision)
    per_class.to_csv(os.path.join(args.outdir, "per_class_metrics.csv"), index=False)

    metrics = {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "oob_score": float(model.oob_score_),
        "macro_roc_auc_ovr": float(roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="macro")),
        "micro_roc_auc_ovr": float(roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="micro")),
        "macro_average_precision": float(average_precision_score(y_test_bin, y_proba, average="macro")),
        "micro_average_precision": float(average_precision_score(y_test_bin, y_proba, average="micro")),
    }

    with open(os.path.join(args.outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(args.outdir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_test, y_pred, digits=4))

    # Class distribution
    plt.figure(figsize=(7.5, 4.5))
    train["target"].value_counts().reindex(classes).plot(kind="bar")
    plt.title("Training set class distribution")
    plt.ylabel("Instances")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "class_distribution.png"), dpi=180)
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "confusion_matrix.png"), dpi=180)
    plt.close()

    # ROC
    plt.figure(figsize=(7, 5.5))
    for cls in classes:
        fpr, tpr = roc_points[cls]
        plt.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc[cls]:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(
        f"One-vs-rest ROC curves (macro AUC={metrics['macro_roc_auc_ovr']:.4f})"
    )
    plt.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "roc_curves.png"), dpi=180)
    plt.close()

    # Precision-recall
    plt.figure(figsize=(7, 5.5))
    for cls in classes:
        recall_curve, precision_curve = pr_points[cls]
        plt.plot(recall_curve, precision_curve, label=f"{cls} (AP={avg_precision[cls]:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(
        f"One-vs-rest Precision-Recall curves (macro AP={metrics['macro_average_precision']:.4f})"
    )
    plt.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "pr_curves.png"), dpi=180)
    plt.close()

    # Feature importance
    feature_importance = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    feature_importance.head(15).to_csv(
        os.path.join(args.outdir, "top_features.csv"), header=["importance"]
    )

    plt.figure(figsize=(8, 5.5))
    plt.barh(feature_importance.head(15)[::-1].index, feature_importance.head(15)[::-1].values)
    plt.title("Top 15 feature importances (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "feature_importance.png"), dpi=180)
    plt.close()

    print("=== Summary metrics ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")
    print(f"Saved outputs to: {args.outdir}")


if __name__ == "__main__":
    main()
