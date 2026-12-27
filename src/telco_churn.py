"""Telco churn: rank customers by risk and choose whom to contact."""

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline

from common import DATA_DIR, SEED, make_preprocessor, save_barh


def load_churn() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_DIR / "Telco-Customer-Churn.csv")
    # Blank for the 11 customers in their first month, who have not been billed yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df.drop(columns=["customerID", "Churn"]), (df["Churn"] == "Yes").astype(int)


def make_models() -> dict:
    models = {
        "logistic regression": LogisticRegression(max_iter=2000),
        "random forest": RandomForestClassifier(
            300, min_samples_leaf=10, random_state=SEED, n_jobs=4
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=40,
            random_state=SEED, n_jobs=4, verbose=-1,
        ),
    }  # fmt: skip
    return {name: make_pipeline(make_preprocessor(), model) for name, model in models.items()}


def threshold_for_recall(y_true: pd.Series, scores, target_recall: float) -> float:
    """Highest score cut-off that still catches `target_recall` of the churners."""
    churner_scores = pd.Series(scores)[y_true.to_numpy() == 1].sort_values(ascending=False)
    needed = -(-len(churner_scores) * target_recall // 1)
    return float(churner_scores.iloc[int(needed) - 1])


def main() -> None:
    X, y = load_churn()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = make_models()
    rows = {}
    for name, model in models.items():
        cv = cross_validate(model, X_train, y_train, cv=folds, scoring=["roc_auc", "average_precision"])
        rows[name] = {
            "roc_auc": cv["test_roc_auc"].mean(),
            "std": cv["test_roc_auc"].std(),
            "pr_auc": cv["test_average_precision"].mean(),
        }
    results = pd.DataFrame(rows).T
    print(f"Churn rate {y.mean():.1%}\n{results.round(4).to_string()}")

    # Model and threshold come from training folds. The test set is used once, below.
    best = results["roc_auc"].idxmax()
    model = models[best]
    oof = cross_val_predict(model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    threshold = threshold_for_recall(y_train, oof, target_recall=0.8)
    scores = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    contacted = scores >= threshold
    print(f"\nTest set, {best}, threshold {threshold:.3f}")
    print(f"ROC AUC {roc_auc_score(y_test, scores):.3f}, PR AUC {average_precision_score(y_test, scores):.3f}")
    print(
        f"Contacting {contacted.mean():.1%} of customers reaches "
        f"{recall_score(y_test, contacted):.1%} of churners; "
        f"{precision_score(y_test, contacted):.1%} of those contacted would churn"
    )
    importance = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=SEED
    )
    drop = pd.Series(importance.importances_mean, index=X.columns).nlargest(8)
    print(drop.round(4).to_string())
    save_barh(drop, "What the churn model relies on", "Drop in test ROC AUC when shuffled", "churn_drivers.png")


if __name__ == "__main__":
    main()
