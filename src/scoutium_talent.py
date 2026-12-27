"""Scoutium: predict which football players scouts will label "highlighted"."""

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA_DIR, SEED

KEYS = ["task_response_id", "match_id", "evaluator_id", "player_id"]
GOALKEEPER = 1


def build_table(attributes: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """One row per player evaluation, one column per scored attribute."""
    df = attributes.merge(labels, on=KEYS)
    # Goalkeepers are scored on other skills; below_average has too few rows to learn.
    df = df[(df["position_id"] != GOALKEEPER) & (df["potential_label"] != "below_average")]
    table = df.pivot_table(
        index=["player_id", "evaluator_id", "position_id", "potential_label"],
        columns="attribute_id",
        values="attribute_value",
    )
    table.columns = [f"attr_{c}" for c in table.columns]
    return table.reset_index()


def main() -> None:
    attributes = pd.read_csv(DATA_DIR / "scoutium_attributes.csv", sep=";", encoding="utf-8-sig")
    labels = pd.read_csv(DATA_DIR / "scoutium_potential_labels.csv", sep=";", encoding="utf-8-sig")
    table = build_table(attributes, labels)
    y = (table["potential_label"] == "highlighted").astype(int)
    X = table.filter(like="attr_")
    print(f"{len(table)} evaluations of {table['player_id'].nunique()} players, {y.mean():.1%} highlighted")

    models = {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)),
        "random forest": RandomForestClassifier(300, min_samples_leaf=3, random_state=SEED, n_jobs=4),
        "lightgbm": LGBMClassifier(
            n_estimators=100, learning_rate=0.05, num_leaves=7, random_state=SEED, n_jobs=4, verbose=-1
        ),
    }
    # Several scouts rate the same player, so a player must stay within one fold.
    # Repeated because 5 folds of a table this small give noisy scores.
    rows = {}
    for name, model in models.items():
        scores = [
            cross_validate(
                model, X, y, groups=table["player_id"], scoring=["roc_auc", "average_precision"],
                cv=StratifiedGroupKFold(5, shuffle=True, random_state=seed),
            )
            for seed in range(3)
        ]  # fmt: skip
        auc = pd.concat([pd.Series(s["test_roc_auc"]) for s in scores])
        ap = pd.concat([pd.Series(s["test_average_precision"]) for s in scores])
        rows[name] = {"roc_auc": auc.mean(), "std": auc.std(), "pr_auc": ap.mean()}
    print(pd.DataFrame(rows).T.round(3).to_string())


if __name__ == "__main__":
    main()
