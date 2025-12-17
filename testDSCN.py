# plot_dscn_results_iris.py

import itertools
import numpy as np
import matplotlib.pyplot as plt
import scipy.io

from sklearn.metrics import accuracy_score, confusion_matrix

from DSCN import DSCN


# ---------- Confusion matrix plot ----------
def plot_confusion_matrix(cm, classes, normalize=False, title="Confusion matrix", cmap=plt.cm.Blues):
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
        print("Normalized confusion matrix")
    else:
        print("Confusion matrix, without normalization")
    print(cm)

    plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(
            j, i, format(cm[i, j], fmt),
            horizontalalignment="center",
            color="white" if cm[i, j] > thresh else "black",
        )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()


def onehot_to_id(T):
    return np.argmax(T, axis=1).astype(int)


# ---------- Better plots for RMSE/ACC ----------
def plot_dscn_training_curves(ErrorList, RateList, L_max_per_layer, title_prefix="DSCN"):
    rmse = np.asarray(ErrorList).reshape(-1)
    acc = np.asarray(RateList).reshape(-1)
    x = np.arange(1, len(rmse) + 1)

    boundaries = np.cumsum(L_max_per_layer)[:-1]  # e.g. [25, 50, 75]

    # RMSE
    plt.figure()
    ax = plt.gca()
    ax.plot(x, rmse, marker="o", linestyle="-")
    ax.set_title(f"{title_prefix} Training RMSE")
    ax.set_xlabel("Added hidden nodes (total)")
    ax.set_ylabel("RMSE")
    ax.grid(True, linestyle=":", linewidth=0.5)
    for b in boundaries:
        ax.axvline(b, linestyle="--", linewidth=1)
    plt.tight_layout()

    # ACC
    plt.figure()
    ax = plt.gca()
    ax.plot(x, acc, marker="x", linestyle="--")
    ax.set_title(f"{title_prefix} Training Accuracy")
    ax.set_xlabel("Added hidden nodes (total)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.01)
    ax.grid(True, linestyle=":", linewidth=0.5)
    for b in boundaries:
        ax.axvline(b, linestyle="--", linewidth=1)
    plt.tight_layout()


def main():
    # --- Load Iris from .mat ---
    mat = scipy.io.loadmat("Demo_Iris.mat")
    X = np.array(mat["X"])
    T = np.array(mat["T"])
    X2 = np.array(mat["X2"])
    T2 = np.array(mat["T2"])
    class_names = np.array(["setosa", "versicolor", "virginica"])

    # --- Train DSCN ---
    L_max_per_layer = [25, 25, 25, 25]
    model = DSCN(
        M=4,
        L_max=L_max_per_layer,
        T_max=100,
        tol=0.01,
        Lambdas=[0.5, 1, 5, 10, 30, 50, 100],
        r=[0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999],
        nB=1,
        verbose=10,
    )

    ErrorList, RateList = model.classification(X, T)

    # --- Plot training curves (separate, clearer) ---
    plot_dscn_training_curves(ErrorList, RateList, L_max_per_layer, title_prefix="DSCN")

    # --- Predictions and confusion matrices ---
    y_train_true = onehot_to_id(T)
    y_test_true = onehot_to_id(T2)

    O_train = model.getLabel(X)
    O_test = model.getLabel(X2)

    y_train_pred = onehot_to_id(O_train)
    y_test_pred = onehot_to_id(O_test)

    train_acc = accuracy_score(y_train_true, y_train_pred)
    test_acc = accuracy_score(y_test_true, y_test_pred)
    print(f"Train ACC: {train_acc:.4f}")
    print(f"Test  ACC: {test_acc:.4f}")

    cm_train = confusion_matrix(y_train_true, y_train_pred)
    cm_test = confusion_matrix(y_test_true, y_test_pred)

    plt.figure()
    plot_confusion_matrix(
        cm_train,
        classes=class_names,
        title=f"DSCN Confusion Matrix (Train)  ACC={train_acc:.3f}",
    )

    plt.figure()
    plot_confusion_matrix(
        cm_test,
        classes=class_names,
        title=f"DSCN Confusion Matrix (Test)   ACC={test_acc:.3f}",
    )

    # --- Extra: scatter plots (TRUE vs PRED) with two features ---
    f1, f2 = 0, 1  # choose features for visualization

    plt.figure()
    plt.scatter(X[:, f1], X[:, f2], c=y_train_true, s=25)
    plt.title("Train: TRUE labels (feature 0 vs 1)")
    plt.xlabel(f"feature {f1}")
    plt.ylabel(f"feature {f2}")
    plt.tight_layout()

    plt.figure()
    plt.scatter(X[:, f1], X[:, f2], c=y_train_pred, s=25)
    plt.title("Train: PRED labels by DSCN (feature 0 vs 1)")
    plt.xlabel(f"feature {f1}")
    plt.ylabel(f"feature {f2}")
    plt.tight_layout()

    plt.figure()
    plt.scatter(X2[:, f1], X2[:, f2], c=y_test_true, s=25)
    plt.title("Test: TRUE labels (feature 0 vs 1)")
    plt.xlabel(f"feature {f1}")
    plt.ylabel(f"feature {f2}")
    plt.tight_layout()

    plt.figure()
    plt.scatter(X2[:, f1], X2[:, f2], c=y_test_pred, s=25)
    plt.title("Test: PRED labels by DSCN (feature 0 vs 1)")
    plt.xlabel(f"feature {f1}")
    plt.ylabel(f"feature {f2}")
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
