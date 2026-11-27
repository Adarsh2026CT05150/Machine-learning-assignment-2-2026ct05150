"""Train and compare five classifiers on one CSV dataset.

Run from the project folder:
    python model/train_models.py --data data.csv --target income --seed 7
"""
import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save plots without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
OUT_DIR = ROOT / "outputs"


def load_data(path, target, drop_cols):
    """Read the CSV, mark missing values, drop unwanted columns and duplicates."""
    df = pd.read_csv(path, na_values=["?", " ?", "NA", "N/A", ""],
                     skipinitialspace=True)
    if target not in df.columns:
        raise SystemExit(f"Target '{target}' not found. Columns: {list(df.columns)}")
    df = df.drop(columns=drop_cols)

    print(f"Raw shape: {df.shape}")
    missing = df.isna().sum()
    print("Missing values per column:")
    print(missing[missing > 0] if missing.any() else "none")

    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()
    no_target = int(df[target].isna().sum())
    df = df.dropna(subset=[target]).reset_index(drop=True)
    print(f"Duplicates removed: {duplicates}; rows without target removed: {no_target}")

    n_features = df.shape[1] - 1
    if n_features < 12 or len(df) < 1000:
        print(f"WARNING: {n_features} features, {len(df)} rows. "
              "Assignment needs at least 12 features and 1000 rows.")
    info = {"rows": len(df), "features": n_features, "duplicates": duplicates,
            "missing": int(missing.sum())}
    return df, info


def build_preprocessor(X):
    """Imputation, encoding and scaling. Fitted later on training data only."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 max_categories=30)),
    ])
    pre = ColumnTransformer([("num", numeric, num_cols),
                             ("cat", categorical, cat_cols)],
                            sparse_threshold=0)  # GaussianNB needs dense input
    return pre, num_cols, cat_cols


def get_models(seed):
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=5,
                                                random_state=seed),
        "kNN": KNeighborsClassifier(n_neighbors=15),
        "Naive Bayes": GaussianNB(),
        "Random Forest (Ensemble)": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=-1),
    }


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    binary = proba.shape[1] == 2
    # Binary: the minority class is encoded as 1. Multi-class: weighted average.
    avg = "binary" if binary else "weighted"
    auc = (roc_auc_score(y_test, proba[:, 1]) if binary else
           roc_auc_score(y_test, proba, multi_class="ovr", average="weighted"))
    scores = {
        "Accuracy": accuracy_score(y_test, pred),
        "AUC": auc,
        "Precision": precision_score(y_test, pred, average=avg, zero_division=0),
        "Recall": recall_score(y_test, pred, average=avg, zero_division=0),
        "F1": f1_score(y_test, pred, average=avg, zero_division=0),
        "MCC": matthews_corrcoef(y_test, pred),
    }
    return scores, pred


def md_table(df):
    header = "| " + " | ".join(["ML Model Name"] + list(df.columns)) + " |"
    divider = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([name] + [f"{v:.4f}" for v in row]) + " |"
            for name, row in zip(df.index, df.values)]
    return "\n".join([header, divider] + rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="path to the dataset CSV")
    parser.add_argument("--target", required=True, help="target column name")
    parser.add_argument("--drop", nargs="*", default=[], help="ID/leakage columns")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite-readme", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)

    df, info = load_data(args.data, args.target, args.drop)
    X = df.drop(columns=args.target)
    # Give scikit-learn plain objects with np.nan for non-numeric columns
    for col in X.select_dtypes(exclude="number").columns:
        values = X[col].astype(object)
        X[col] = values.where(values.isna(), values.astype(str))
        X[col] = X[col].where(X[col].notna(), np.nan)

    # Class imbalance examination
    dist = df[args.target].value_counts()
    print("\nClass distribution:\n", dist)
    print(f"Imbalance ratio (largest/smallest): {dist.max() / dist.min():.2f}")
    plt.figure(figsize=(7, 4))
    sns.barplot(x=dist.index.astype(str), y=dist.values)
    plt.title("Class distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # Encode target: classes ordered from most to least frequent
    mapping = {label: i for i, label in enumerate(dist.index)}
    y = df[args.target].map(mapping).to_numpy()
    print("Label mapping:", mapping)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=args.seed)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    test_df = X_test.copy()
    test_df[args.target] = df.loc[X_test.index, args.target]
    test_df.to_csv(ROOT / "test_data.csv", index=False)

    pre, num_cols, cat_cols = build_preprocessor(X_train)
    models = get_models(args.seed)
    results, predictions = {}, {}
    for name, clf in models.items():
        pipe = Pipeline([("preprocess", pre), ("model", clf)])
        pipe.fit(X_train, y_train)
        results[name], predictions[name] = evaluate(pipe, X_test, y_test)
        file_name = name.split(" (")[0].lower().replace(" ", "_") + ".joblib"
        joblib.dump({"pipeline": pipe, "labels": list(dist.index)},
                    MODEL_DIR / file_name, compress=3)
        print(f"Finished: {name}")

    results = pd.DataFrame(results).T
    print("\n", results.round(4).to_string())
    results.to_csv(OUT_DIR / "metrics.csv", index_label="Model")

    ax = results.plot(kind="bar", figsize=(12, 6), width=0.8)
    ax.set_title("Model comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(min(0, results.min().min()), 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=6)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "metrics_comparison.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (name, pred) in zip(axes.flat, predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, labels=range(len(dist)),
            display_labels=dist.index.astype(str), ax=ax, colorbar=False)
        ax.set_title(name)
    axes.flat[-1].axis("off")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close()



if __name__ == "__main__":
    main()
