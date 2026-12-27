"""Predict 1987 baseball salaries from 1986 and career statistics."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.pipeline import make_pipeline

from common import DATA_DIR, SEED, make_preprocessor


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rates and per-season averages separate skill from length of career."""
    years = df["Years"].clip(lower=1)
    return df.assign(
        HitRate=df["Hits"] / df["AtBat"].clip(lower=1),
        CareerHitRate=df["CHits"] / df["CAtBat"].clip(lower=1),
        CareerHitsPerYear=df["CHits"] / years,
        CareerRunsPerYear=df["CRuns"] / years,
        CareerRBIPerYear=df["CRBI"] / years,
    )


def main() -> None:
    # 59 players have no published salary, so there is nothing to learn from them.
    df = pd.read_csv(DATA_DIR / "hitters.csv").dropna(subset=["Salary"])
    y = df.pop("Salary")
    X = add_features(df)
    regressors = {
        "ridge": Ridge(alpha=10),
        "random forest": RandomForestRegressor(300, min_samples_leaf=2, random_state=SEED, n_jobs=4),
        "lightgbm": LGBMRegressor(
            n_estimators=150, learning_rate=0.05, num_leaves=7, random_state=SEED, n_jobs=4, verbose=-1
        ),
    }
    models = {"median baseline": DummyRegressor(strategy="median")}
    for name, regressor in regressors.items():
        models[name] = TransformedTargetRegressor(
            make_pipeline(make_preprocessor(), regressor), func=np.log1p, inverse_func=np.expm1
        )
    folds = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    scoring = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    rows = {}
    for name, model in models.items():
        cv = cross_validate(model, X, y, cv=folds, scoring=scoring)
        rows[name] = {m: abs(cv[f"test_{m}"].mean()) for m in ("mae", "rmse")} | {"r2": cv["test_r2"].mean()}
    print(f"{len(df)} players, median salary {y.median():.0f} (thousand USD)")
    print(pd.DataFrame(rows).T.round(3).to_string())


if __name__ == "__main__":
    main()
