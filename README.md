# RetailForecast — Retail Demand Forecasting & Supply Chain Optimization

A production-grade retail demand forecasting pipeline built on the **Rossmann Store Sales** dataset (1,017 stores × 2.5 years, ~1M daily transactions). Demonstrates end-to-end data science for retail/supply chain: **SQL-based feature engineering**, **LightGBM forecasting**, **hypothesis testing**, and **interpretable business drivers**.

## Architecture

```
retailforecast/
├── src/
│   ├── data_loader.py           ← Download + DuckDB SQL feature engineering
│   ├── feature_engineering.py   ← Calendar features, encoding, train/val split
│   ├── models.py                ← LightGBM training with early stopping
│   ├── evaluation.py            ← RMSPE, MAE, hypothesis testing, feature importance
│   └── forecast.py              ← Forecast generation, drivers, scenario analysis
├── scripts/
│   └── run_pipeline.py          ← End-to-end pipeline orchestration
├── tests/
│   └── test_pipeline.py         ← 16 pytest tests (synthetic data, no download needed)
├── data/
│   ├── raw/                     ← Downloaded Rossmann CSVs (gitignored)
│   └── output/                  ← Forecast CSVs + summary JSON (gitignored)
└── requirements.txt
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python scripts/run_pipeline.py

# Run tests (no dataset download required)
python -m pytest tests/ -v
```

## Pipeline Stages

| Stage | Description | Key Technique |
|-------|-------------|---------------|
| **1. Data Ingestion** | Download 1M+ retail transactions from Rossmann dataset | Automated download + extraction |
| **2. SQL Features** | DuckDB analytical SQL: CTEs, Window Functions, JOINs, RANK | 5 multi-step SQL transformations |
| **3. Time Features** | Calendar decomposition, categorical encoding | Lag/rolling features, label encoding |
| **4. Model Training** | LightGBM with early stopping | Gradient boosting for tabular data |
| **5. Evaluation** | RMSPE, RMSE, MAE, MAPE | Rossmann competition metric |
| **6. Hypothesis Testing** | Promo effect (t-test), competition proximity (Mann-Whitney U) | Statistical significance testing |
| **7. Drivers & Forecast** | Feature importance, scenario analysis, export | Interpretable business drivers |

## SQL Feature Engineering (DuckDB)

The core differentiator of this project is production-grade SQL feature engineering. All queries run in DuckDB, an in-process analytical SQL engine:

### Query 1: JOIN + CASE — Store Enrichment
```sql
SELECT t.*, s.StoreType, s.CompetitionDistance,
  CASE WHEN s.CompetitionDistance < 500 THEN 'very_close'
       WHEN s.CompetitionDistance < 2000 THEN 'close' ...
  END AS competition_proximity
FROM train_raw t LEFT JOIN store_info s ON t.Store = s.Store
```

### Query 2: Window Functions — Lag & Rolling Features
```sql
LAG(Sales, 7)  OVER (PARTITION BY Store ORDER BY Date) AS sales_lag_7d,
AVG(Sales) OVER (PARTITION BY Store ORDER BY Date
    ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS sales_roll_30d_avg,
STDDEV(Sales) OVER (...) AS sales_roll_30d_std
```

### Query 3: CTEs — Year-over-Year Growth
```sql
WITH monthly_agg AS (
    SELECT Store, EXTRACT(YEAR FROM Date) AS yr, EXTRACT(MONTH FROM Date) AS mo,
           AVG(Sales) AS avg_monthly_sales
    FROM enriched GROUP BY ...
),
with_prev AS (
    SELECT *, LAG(avg_monthly_sales) OVER (PARTITION BY Store, mo ORDER BY yr) AS prev
    FROM monthly_agg
)
SELECT *, (avg_monthly_sales - prev) / prev * 100 AS yoy_growth_pct FROM with_prev
```

### Query 4: RANK + NTILE — Store Performance Tiers
```sql
RANK()  OVER (ORDER BY AVG(Sales) DESC) AS sales_rank,
NTILE(4) OVER (ORDER BY AVG(Sales) DESC) AS sales_quartile
```

## Hypothesis Testing

| Test | Method | Question |
|------|--------|----------|
| **Promo Effect** | Welch's t-test | Do promotions significantly increase daily sales? |
| **Competition Proximity** | Mann-Whitney U | Does nearby competition affect store sales? |

## Model

**LightGBM** (Gradient Boosted Decision Trees) — the industry standard for tabular retail forecasting:
- 1000 boosting rounds with early stopping (patience=50)
- 127 leaves, learning rate 0.05
- Feature/bagging fraction 0.8 for regularization
- Evaluation metric: RMSE (with RMSPE as business metric)

## Interpretable Drivers

The pipeline outputs ranked feature importance mapped to business-readable labels:

| Technical Feature | Business Driver |
|-------------------|----------------|
| `sales_roll_30d_avg` | 30-Day Sales Trend |
| `store_avg_sales` | Store Baseline Performance |
| `Promo` | Promotional Activity |
| `DayOfWeek` | Day of Week Effect |
| `month` | Seasonal (Monthly) Pattern |

## Scenario Analysis

What-if analysis for business planning:
```
Promo x0.0 ........... avg sales = 5,200  (-8.2%)
Promo x0.5 ........... avg sales = 5,450  (-3.8%)
Promo x1.0 ........... avg sales = 5,662  (+0.0%)
Promo x1.5 ........... avg sales = 5,890  (+4.0%)
```

## Tests

16 pytest tests validate the full pipeline using synthetic retail data (no download required):

```bash
python -m pytest tests/ -v

# Expected output:
# tests/test_pipeline.py::TestSQLFeatures::test_output_schema PASSED
# tests/test_pipeline.py::TestSQLFeatures::test_filters_closed_stores PASSED
# tests/test_pipeline.py::TestMetrics::test_rmspe_perfect_prediction PASSED
# tests/test_pipeline.py::TestModel::test_train_and_predict PASSED
# ... (16 tests total)
```

## Tech Stack

| Category | Tools |
|----------|-------|
| **ML/Forecasting** | LightGBM, Scikit-Learn, statsmodels |
| **SQL** | DuckDB (CTEs, Window Functions, JOINs, RANK, NTILE) |
| **Data** | pandas, NumPy |
| **Statistics** | SciPy (t-test, Mann-Whitney U), hypothesis testing |
| **Visualization** | Matplotlib, Seaborn |
| **Testing** | pytest (16 tests) |

## Dataset

**Rossmann Store Sales** — 1,017 German drug stores, daily sales from Jan 2013 to Jul 2015.
- Source: [Fast.ai mirror](https://files.fast.ai/part2/lesson14/rossmann.tgz)
- ~1,017,209 daily transactions
- Features: store type, assortment, promotions, competition distance, holidays

---

*Built by Om Pratap Tilwar — [GitHub](https://github.com/omtilwar) | [LinkedIn](https://linkedin.com/in/omtilwar)*
