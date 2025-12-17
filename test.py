# compare_scn_on_covtype.py
# Compare classic sklearn classifiers vs your SCN on Covertype (heavy dataset)

import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from SCN import SCN


# ---------- helpers ----------
def to_one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(y).reshape(-1).astype(int)
    T = np.zeros((y.shape[0], n_classes), dtype=float)
    T[np.arange(y.shape[0]), y] = 1.0
    return T


def scn_predict_labels(model, X):
    """
    Robustly get predicted class labels from SCN implementation:
    - predict(X) -> (N,) or (N, C)
    - forward(X) -> (N, C)
    - getLabel(X) -> (N,)
    """
    if hasattr(model, "predict"):
        out = model.predict(X)
    elif hasattr(model, "forward"):
        out = model.forward(X)
    elif hasattr(model, "getLabel"):
        out = model.getLabel(X)
    else:
        raise AttributeError("SCN has no predict/forward/getLabel method.")

    out = np.asarray(out)
    if out.ndim == 2 and out.shape[1] > 1:
        return np.argmax(out, axis=1).astype(int)
    return out.reshape(-1).astype(int)


def evaluate(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro")
    return acc, f1m


def fit_predict_sklearn(model, X_train, y_train, X_test):
    t0 = time.time()
    model.fit(X_train, y_train)
    t1 = time.time()
    y_pred = model.predict(X_test)
    t2 = time.time()
    return y_pred, (t1 - t0), (t2 - t1)


def fit_predict_scn(X_train, y_train, X_test, scn_params):
    n_classes = int(np.max(y_train)) + 1
    T_train = to_one_hot(y_train, n_classes=n_classes)

    scn = SCN(**scn_params)

    t0 = time.time()
    scn.classification(X_train, T_train)
    t1 = time.time()

    y_pred = scn_predict_labels(scn, X_test)
    t2 = time.time()

    return y_pred, scn, (t1 - t0), (t2 - t1)


# ---------- main ----------
def main():
    # ====== 1) Load Covertype ======
    # y in this dataset is 1..7 -> convert to 0..6
    print("Loading Covertype (Forest CoverType)...")
    X, y = fetch_covtype(return_X_y=True)
    y = y.astype(int) - 1

    # Optionally subsample to control runtime
    SUBSAMPLE = 50

    000  # try: 50_000 / 100_000 / 300_000 / None (full ~581k)
    if SUBSAMPLE is not None and SUBSAMPLE < X.shape[0]:
        rng = np.random.RandomState(42)
        idx = rng.choice(X.shape[0], size=SUBSAMPLE, replace=False)
        X = X[idx]
        y = y[idx]
        print(f"Subsampled: {X.shape[0]} samples")

    class_names = [f"Class {i}" for i in range(1, 8)]

    # ====== 2) Split ======
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # ====== 3) Scale ======
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # ====== 4) Models to compare ======
    models = [
        ("LogReg", LogisticRegression(max_iter=2000, n_jobs=None)),
        ("LinearSVC", LinearSVC(C=1.0)),
        ("SGD(log)", SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=2000, tol=1e-3, random_state=42)),
        ("RF", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
        ("HGB", HistGradientBoostingClassifier(random_state=42)),
    ]

    results = []
    confusions = {}

    # sklearn models
    for name, model in models:
        print(f"\nTraining {name}...")
        y_pred, t_fit, t_pred = fit_predict_sklearn(model, X_train, y_train, X_test)
        acc, f1m = evaluate(y_test, y_pred)
        results.append((name, acc, f1m, t_fit, t_pred))
        confusions[name] = confusion_matrix(y_test, y_pred)

    # ====== 5) SCN ======
    # Tune L_max for quality vs time; increase for better accuracy
    scn_params = dict(
        L_max=300,            # heavier -> try 200..1000
        T_max=100,
        tol=0.01,
        Lambdas=[0.5, 1, 5, 10, 30, 50, 100],
        r=[0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999],
        nB=1,
        verbose=1,            # НЕ 0 (иначе ваш SCN.py падает)
    )

    print("\nTraining SCN...")
    y_pred_scn, scn_model, t_fit, t_pred = fit_predict_scn(X_train, y_train, X_test, scn_params)
    acc, f1m = evaluate(y_test, y_pred_scn)
    results.append(("SCN", acc, f1m, t_fit, t_pred))
    confusions["SCN"] = confusion_matrix(y_test, y_pred_scn)

    # ====== 6) Print results ======
    results_sorted = sorted(results, key=lambda x: x[1], reverse=True)
    print("\n=== Covertype results (test set) ===")
    print("Model\t\tACC\t\tMacro-F1\tFit(s)\tPred(s)")
    for name, acc, f1m, t_fit, t_pred in results_sorted:
        print(f"{name:8s}\t{acc:.4f}\t\t{f1m:.4f}\t\t{t_fit:.2f}\t{t_pred:.2f}")

    # ====== 7) Plot bars (ACC & Macro-F1) ======
    names = [r[0] for r in results_sorted]
    accs = [r[1] for r in results_sorted]
    f1s = [r[2] for r in results_sorted]

    plt.figure()
    x = np.arange(len(names))
    width = 0.40
    plt.bar(x - width/2, accs, width, label="Accuracy")
    plt.bar(x + width/2, f1s, width, label="Macro-F1")
    plt.xticks(x, names, rotation=30, ha="right")
    plt.ylim(0, 1.05)
    plt.title("Covertype: classifier comparison (heavier task)")
    plt.legend()
    plt.tight_layout()

    # ====== 8) Confusion matrices: SCN + best model ======
    best_model = results_sorted[0][0]

    plt.figure()
    ConfusionMatrixDisplay(confusions["SCN"], display_labels=class_names).plot(values_format="d")
    plt.title("Confusion matrix: SCN (test)")
    plt.tight_layout()

    plt.figure()
    ConfusionMatrixDisplay(confusions[best_model], display_labels=class_names).plot(values_format="d")
    plt.title(f"Confusion matrix: {best_model} (test)")
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
