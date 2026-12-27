"""Paths, preprocessing and plotting shared by the projects."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
IMAGE_DIR = ROOT / "images"
OUTPUT_DIR = ROOT / "outputs"
SEED = 42


def make_preprocessor():
    """Impute, scale and one-hot encode. Fitted inside CV folds, so nothing leaks."""
    return make_column_transformer(
        (
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            make_column_selector(dtype_include="number"),
        ),
        (
            make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False),
            ),
            make_column_selector(dtype_exclude="number"),
        ),
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def save_barh(values: pd.Series, title: str, xlabel: str, filename: str) -> None:
    values = values.sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(values) + 1.2))
    ax.barh(values.index.astype(str), values, color="#2a78d6")
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    IMAGE_DIR.mkdir(exist_ok=True)
    fig.savefig(IMAGE_DIR / filename, dpi=150)
    plt.close(fig)
