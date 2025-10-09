import argparse
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    cross_val_predict,
    train_test_split,
    learning_curve,
    GridSearchCV,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline


def load_data(csv_path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(csv_path, header=None)
    # Column 60 is label with values 'R' and 'M'
    label_col = 60
    df[label_col] = df[label_col].map({"R": 0, "M": 1})
    X = df.drop(columns=label_col)
    y = df[label_col]
    return X, y


def plot_confusion_matrix(cm: np.ndarray, title: str, out_path: str) -> None:
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_learning_curve(estimator, X, y, out_path: str, cv_splits: int = 10) -> None:
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    train_sizes, train_scores, valid_scores = learning_curve(
        estimator,
        X,
        y,
        cv=cv,
        n_jobs=None,
        train_sizes=np.linspace(0.1, 1.0, 8),
        scoring="accuracy",
        shuffle=True,
        random_state=42,
    )
    train_mean = np.mean(train_scores, axis=1)
    valid_mean = np.mean(valid_scores, axis=1)

    plt.figure(figsize=(6, 4))
    plt.plot(train_sizes, train_mean, "-o", label="Training accuracy")
    plt.plot(train_sizes, valid_mean, "-o", label="Cross-val accuracy")
    plt.xlabel("Training examples")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Robust evaluation for SONAR classifier")
    parser.add_argument(
        "--data",
        type=str,
        default="Sonar_data.csv",
        help="Path to dataset CSV (default: Sonar_data.csv)",
    )
    parser.add_argument(
        "--external",
        type=str,
        default=None,
        help="Optional path to external/unknown CSV with same schema for evaluation",
    )
    parser.add_argument(
        "--model_out",
        type=str,
        default=os.path.join("models", "sonar_svc.joblib"),
        help="Where to save the trained model pipeline",
    )
    args = parser.parse_args()

    os.makedirs("reports", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Load and prepare data
    X, y = load_data(args.data)

    # Define pipeline: Standardize features -> SVC (RBF)
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
        ]
    )

    # Cross-validation evaluation
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    acc_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    f1_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

    # Confusion matrix from CV predictions
    y_pred_cv = cross_val_predict(pipeline, X, y, cv=cv)
    cm_cv = confusion_matrix(y, y_pred_cv)
    plot_confusion_matrix(cm_cv, "Confusion Matrix (10-fold CV)", os.path.join("reports", "confusion_matrix_cv.png"))

    print("Cross-validated accuracy (mean ± std): {:.3f} ± {:.3f}".format(acc_scores.mean(), acc_scores.std()))
    print("Cross-validated F1 (mean ± std): {:.3f} ± {:.3f}".format(f1_scores.mean(), f1_scores.std()))
    print("Classification report (CV predictions):")
    print(classification_report(y, y_pred_cv, target_names=["Rock(0)", "Mine(1)"]))

    # Learning curve to diagnose bias/variance
    plot_learning_curve(pipeline, X, y, os.path.join("reports", "learning_curve.png"), cv_splits=10)

    # Train/validation/test split for an unbiased holdout estimate
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=42
    )
    # Now: 60% train, 20% val, 20% test

    # Hyperparameter search on train using CV, validated on val; keep grid small to avoid overfit
    param_grid = {
        "clf__C": [0.1, 1.0, 10.0, 100.0],
        "clf__gamma": ["scale", 0.01, 0.1, 1.0],
    }
    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=None,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    # Evaluate on validation
    y_val_pred = best_model.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    val_f1 = f1_score(y_val, y_val_pred)
    cm_val = confusion_matrix(y_val, y_val_pred)
    plot_confusion_matrix(cm_val, "Confusion Matrix (Validation)", os.path.join("reports", "confusion_matrix_val.png"))

    print("Best params from GridSearchCV:", grid.best_params_)
    print("Validation accuracy: {:.3f}".format(val_acc))
    print("Validation F1: {:.3f}".format(val_f1))

    # Retrain on train+val with best params, evaluate on test
    final_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=42, C=grid.best_params_["clf__C"], gamma=grid.best_params_["clf__gamma"]))
        ]
    )
    final_model.fit(pd.concat([X_train, X_val], axis=0), pd.concat([y_train, y_val], axis=0))

    y_test_pred = final_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)
    cm_test = confusion_matrix(y_test, y_test_pred)
    plot_confusion_matrix(cm_test, "Confusion Matrix (Test Holdout)", os.path.join("reports", "confusion_matrix_test.png"))

    print("Test accuracy (holdout): {:.3f}".format(test_acc))
    print("Test F1 (holdout): {:.3f}".format(test_f1))
    print("Classification report (Test):")
    print(classification_report(y_test, y_test_pred, target_names=["Rock(0)", "Mine(1)"]))

    # Optional external evaluation
    if args.external is not None and os.path.exists(args.external):
        X_ext, y_ext = load_data(args.external)
        y_ext_pred = final_model.predict(X_ext)
        ext_acc = accuracy_score(y_ext, y_ext_pred)
        ext_f1 = f1_score(y_ext, y_ext_pred)
        cm_ext = confusion_matrix(y_ext, y_ext_pred)
        plot_confusion_matrix(cm_ext, "Confusion Matrix (External)", os.path.join("reports", "confusion_matrix_external.png"))
        print("External accuracy: {:.3f}".format(ext_acc))
        print("External F1: {:.3f}".format(ext_f1))

    # Persist final model
    joblib.dump({"model": final_model, "feature_count": X.shape[1]}, args.model_out)
    print(f"Saved model to {args.model_out}")


if __name__ == "__main__":
    main()


