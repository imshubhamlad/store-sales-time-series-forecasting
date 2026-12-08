# Store Sales – Time Series Forecasting

Forecasting 16 days of daily sales for 1,782 series (54 Favorita stores × 33 product families) in Ecuador, using the data from the Kaggle competition [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting). The metric is RMSLE.

## Results

5-fold walk-forward validation (five consecutive 16-day windows ending 2017-08-15), RMSLE (lower is better):

| Model | Mean RMSLE | Std |
|---|---|---|
| **Recursive LightGBM ensemble (small + large) + zero rule** | **0.3841** | 0.0098 |
| LightGBM small + zero rule | 0.3850 | 0.0095 |
| LightGBM large + zero rule | 0.3855 | 0.0105 |
| Baseline: weekday mean (last 4 weeks) | 0.4540 | 0.0499 |
| Baseline: last-7-day mean | 0.4761 | 0.0315 |

The selected model is **15.4% better** than the best baseline and wins on every fold.

![Validation fold 0: error by horizon and actual vs forecast total sales](images/validation_forecast_fold0.png)

*Most recent validation window (2017-07-31 to 2017-08-15). Left: the model's error stays well below the weekday baseline on every day of the 16-day horizon. Right: forecast vs actual total daily sales across all stores.*

## Approach

1. **Data preparation:** quality checks, then merges of store attributes, oil prices (forward/back-filled over weekends and holidays), transactions and holiday flags. Holidays are collapsed to one row per date and place, so national, regional (state) and local (city) flags can be merged without duplicating rows.
2. **EDA:** strong weekly seasonality (weekends highest), December peak, a mild payday effect, structural zeros from stores opening late, a ~10% uplift on national holidays and a large spike after the 2016 earthquake.
3. **Validation:** walk-forward folds with the same 16-day length as the test period. No random splits.
4. **Features (leakage-safe):** sales lags and rolling statistics computed only from days before the target day, store- and family-wide levels, promotions (known in advance), calendar and payday, holiday flags and distance to holidays, oil, and static store/family attributes. An automated check confirms that features for day *t* do not use data from day *t* or later.
5. **Model:** one-day-ahead LightGBM on `log1p(sales)`, forecasting the 16 days recursively by feeding each prediction back as history. Small (63 leaves) and large (255 leaves) models are averaged, and a zero rule predicts 0 for series with no sales in the previous 14 days.
6. **Final model:** retrained on all data from 2016-01-01 to 2017-08-15 to produce the submission.

## Repository structure

```
.
├── notebooks/
│   ├── 01_data_preparation.ipynb     # quality checks and merges (train_model / test_model)
│   ├── 02_eda.ipynb                  # data preparation + exploratory analysis and findings
│   └── 03_forecasting_lightgbm.ipynb # validation, baselines, features, recursive LightGBM, submission
├── images/      # charts used in this README
├── data/        # Kaggle CSVs (not tracked)
├── models/      # trained LightGBM models (generated, not tracked)
├── outputs/     # submission.csv and other outputs (generated, not tracked)
├── LICENSE
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the competition data into `data/` (requires a Kaggle account and an API token):

```bash
kaggle competitions download -c store-sales-time-series-forecasting -p data
unzip data/store-sales-time-series-forecasting.zip -d data
```

`data/` should contain `train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv` and `sample_submission.csv`.

## Usage

Run the notebooks in order from Jupyter or your IDE. They locate `data/` automatically, whether started from the project root or from `notebooks/`.

- `03_forecasting_lightgbm.ipynb` takes about 15 minutes on 8 CPU cores and writes `models/lgbm_small.txt`, `models/lgbm_large.txt` and `outputs/submission.csv`.
- For a quick smoke test (2 folds, 100 boosting rounds), set `QUICK=1` in the environment before starting Jupyter.

The test set has no sales values, so the score on it is only available by submitting `outputs/submission.csv` to Kaggle.

## Possible improvements

- Per-family or per-store models.
- Blending with a direct (non-recursive) multi-horizon model.
- A school-season feature for SCHOOL AND OFFICE SUPPLIES, the hardest family.
- Tuning the zero-rule window and the training start date.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
