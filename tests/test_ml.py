import numpy as np
import pandas as pd

from baseball_salaries import add_features
from common import make_preprocessor
from customer_segmentation import build_features, scale
from scoutium_talent import KEYS, build_table
from telco_churn import threshold_for_recall


def test_preprocessor_handles_missing_and_unseen_values():
    train = pd.DataFrame({"n": [1.0, np.nan, 3.0] * 10, "c": ["a", "b", None] * 10})
    pre = make_preprocessor().fit(train)
    out = pre.transform(pd.DataFrame({"n": [np.nan], "c": ["never seen"]}))
    assert out.notna().all().all()
    assert out["n"].iloc[0] == 0  # the median equals the mean here


def test_threshold_reaches_the_target_recall():
    y = pd.Series([1, 1, 1, 1, 0, 0])
    scores = np.array([0.9, 0.7, 0.5, 0.1, 0.6, 0.2])
    threshold = threshold_for_recall(y, scores, 0.75)
    assert threshold == 0.5
    assert (scores[y == 1] >= threshold).mean() == 0.75


def test_scoutium_table_filters_goalkeepers_and_rare_label():
    rows = [(1, 2, "average"), (2, 1, "average"), (3, 2, "below_average"), (4, 3, "highlighted")]
    labels = pd.DataFrame([dict.fromkeys(KEYS, p) | {"potential_label": lab} for p, _, lab in rows])
    attributes = pd.DataFrame(
        [
            dict.fromkeys(KEYS, p) | {"position_id": pos, "attribute_id": a, "attribute_value": a * 10}
            for p, pos, _ in rows
            for a in (1, 2)
        ]
    )
    table = build_table(attributes, labels)
    assert table["player_id"].tolist() == [1, 4]
    assert table[["attr_1", "attr_2"]].iloc[0].tolist() == [10, 20]


def test_segmentation_features_are_finite():
    df = pd.DataFrame(
        {
            "order_num_total_ever_online": [1.0, 5],
            "order_num_total_ever_offline": [0.0, 2],
            "customer_value_total_ever_online": [10.0, 900],
            "customer_value_total_ever_offline": [0.0, 100],
            "first_order_date": pd.to_datetime(["2020-01-01", "2020-01-01"]),
            "last_order_date": pd.to_datetime(["2020-01-01", "2021-01-01"]),
        }
    )
    features = build_features(df)
    assert features["recency"].tolist() == [368, 2]
    assert np.isfinite(scale(features)).all()


def test_baseball_rates_survive_zero_at_bats():
    row = {c: [0] for c in ["Hits", "AtBat", "CHits", "CAtBat", "CRuns", "CRBI", "Years"]}
    assert np.isfinite(add_features(pd.DataFrame(row))).all().all()
