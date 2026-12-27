# Machine Learning Projects

Five end-to-end projects on tabular data: regression, classification and clustering. Every score comes from cross-validation or a test set used once, and is shown next to a simple baseline or alternative.

| Project | Question | Result |
|---|---|---|
| [Telco churn](src/telco_churn.py) | Which customers are about to leave? | Contacting **40% of customers reaches 80% of churners** (test ROC AUC 0.848) |
| [House prices](src/house_prices.py) | What will a house sell for? | RMSLE **0.128**, against 0.400 for the median price |
| [Football talent](src/scoutium_talent.py) | Which players will scouts highlight? | ROC AUC **0.89** on players the model has not seen |
| [Baseball salaries](src/baseball_salaries.py) | What is a player paid? | Mean error **$167k**, against $334k for the median salary |
| [Customer segmentation](src/customer_segmentation.py) | Do customers form natural groups? | Five usable segments, but no sharp natural clusters |

## Telco churn

27% of the 7,043 customers left. The threshold is set on training folds to catch 80% of churners, then checked once on the test set: 79.9% were caught, and 52% of the customers contacted would really have left. That is about twice the hit rate of contacting people at random.

LightGBM, random forest and logistic regression score almost the same (0.849, 0.847 and 0.846 in cross-validation), so logistic regression would be a sensible choice if the model has to be explained.

![What the churn model relies on](images/churn_drivers.png)

## House prices

| Model | RMSLE (5-fold) | Mean absolute error |
|---|---:|---:|
| Median price | 0.400 | $55,656 |
| Ridge | 0.145 | $17,563 |
| **LightGBM** | **0.128** | **$14,828** |
| Ridge + LightGBM | 0.131 | $14,906 |

Models learn the log of the price, which matches the Kaggle metric. The script also writes a submission file.

## Football talent

282 evaluations of 248 players, 21% of them highlighted. Some players were rated by several scouts, so all of a player's rows stay in the same fold. Otherwise the model could recognise a player it had already seen. Random forest leads with 0.89 ROC AUC, but the dataset is small and scores vary by about 0.04 between folds.

## Baseball salaries

Random forest halves the error of the median baseline (R² 0.57, 263 players). Ridge does much worse (R² 0.05).

## Customer segmentation

K-Means on 19,945 FLO customers. Silhouette scores stay near 0.22 for two to five clusters, so the groups overlap. Five clusters were chosen because they were the most reproducible on a second fit (adjusted Rand index 0.98, against 0.59 for four).

| Segment | Share | Online orders | Offline orders | Days since last order |
|---|---:|---:|---:|---:|
| Heavy online buyers | 21% | 8.1 | 1.6 | 116 |
| Store-focused buyers | 22% | 2.1 | 3.8 | 133 |
| Recently active | 16% | 2.0 | 1.4 | 22 |
| Drifting away | 36% | 1.6 | 1.3 | 193 |
| Short history | 6% | 1.5 | 1.1 | 153 |

## Run it

```bash
pip install -r requirements.txt
python src/telco_churn.py
python src/baseball_salaries.py
PYTHONPATH=src pytest tests
```

The other scripts need data that is not included. Place the files in `data/`:

| Script | Files | Source |
|---|---|---|
| `house_prices.py` | `house_prices_train.csv`, `house_prices_test.csv` | `train.csv` and `test.csv` from [Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) |
| `customer_segmentation.py` | `flo_data_20k.csv` | [crm_analytics](https://github.com/ali-bahadir/crm_analytics/tree/main/data) |
| `scoutium_talent.py` | `scoutium_attributes.csv`, `scoutium_potential_labels.csv` | Miuul course material |

## Credits

The business cases come from the Machine Learning course by [Miuul](https://miuul.com). The MIT licence covers the code, not the data.
