"""House price regression on the Ames data (Kaggle: House Prices)."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline

from common import DATA_DIR, OUTPUT_DIR, SEED, make_preprocessor


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.drop(columns=["Id"])
    # A numeric code for the building class, not a quantity.
    out["MSSubClass"] = out["MSSubClass"].astype(str)
    out["TotalArea"] = df["TotalBsmtSF"].fillna(0) + df["1stFlrSF"] + df["2ndFlrSF"]
    out["TotalBaths"] = (
        df["FullBath"]
        + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"].fillna(0)
        + 0.5 * df["BsmtHalfBath"].fillna(0)
    )
    out["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    out["YearsSinceRemodel"] = df["YrSold"] - df["YearRemodAdd"]
    out["QualityArea"] = df["OverallQual"] * out["TotalArea"]
    return out


def make_models() -> dict:
    def build(regressor):
        # Kaggle scores RMSE on log prices, so the models learn log prices.
        return TransformedTargetRegressor(
            make_pipeline(make_preprocessor(), regressor), func=np.log1p, inverse_func=np.expm1
        )

    ridge = Ridge(alpha=20)
    lgbm = LGBMRegressor(
        n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=10,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.4,
        random_state=SEED, n_jobs=4, verbose=-1,
    )  # fmt: skip
    return {
        "median baseline": DummyRegressor(strategy="median"),
        "ridge": build(ridge),
        "lightgbm": build(lgbm),
        "ridge + lightgbm": build(VotingRegressor([("ridge", ridge), ("lgbm", lgbm)])),
    }


def main() -> None:
    train = pd.read_csv(DATA_DIR / "house_prices_train.csv")
    test = pd.read_csv(DATA_DIR / "house_prices_test.csv")
    y = train.pop("SalePrice")
    X, X_test = add_features(train), add_features(test)
    folds = KFold(5, shuffle=True, random_state=SEED)
    scoring = {"rmsle": "neg_root_mean_squared_log_error", "mae": "neg_mean_absolute_error"}
    rows = {}
    for name, model in make_models().items():
        cv = cross_validate(model, X, y, cv=folds, scoring=scoring)
        rows[name] = {
            "rmsle": -cv["test_rmsle"].mean(),
            "rmsle_std": cv["test_rmsle"].std(),
            "mae": -cv["test_mae"].mean(),
        }
    print(pd.DataFrame(rows).T.round(4).to_string())

    model = make_models()["lightgbm"].fit(X, y)
    OUTPUT_DIR.mkdir(exist_ok=True)
    submission = pd.DataFrame({"Id": test["Id"], "SalePrice": model.predict(X_test)})
    submission.to_csv(OUTPUT_DIR / "house_prices_submission.csv", index=False)


if __name__ == "__main__":
    main()
