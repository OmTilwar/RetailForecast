"""
Data loading and SQL-based feature engineering for retail demand forecasting.

Uses DuckDB as an in-process analytical SQL engine to demonstrate:
- Complex JOINs across store and transaction tables
- Common Table Expressions (CTEs) for multi-step transformations
- Window Functions (LAG, AVG OVER, STDDEV OVER, RANK, NTILE)
- GROUP BY aggregations with CASE statements
- EXTRACT for temporal decomposition

Dataset: Rossmann Store Sales (1,017 stores x ~2.5 years daily sales, ~1M rows)
Source: https://github.com/RPI-DATA/tutorials-intro (Rossmann Store Sales mirror)
"""

import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import duckdb
import pandas as pd

# GitHub-hosted raw CSV mirrors (reliable, no auth required)
TRAIN_URL = (
    "https://raw.githubusercontent.com/RPI-DATA/tutorials-intro/"
    "master/rossmann-store-sales/rossmann-store-sales/train.csv"
)
STORE_URL = (
    "https://raw.githubusercontent.com/RPI-DATA/tutorials-intro/"
    "master/rossmann-store-sales/rossmann-store-sales/store.csv"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def download_dataset(data_dir: Optional[Path] = None, force: bool = False) -> Path:
    """
    Download Rossmann Store Sales dataset (train.csv + store.csv).

    Args:
        data_dir: Directory to store raw CSVs. Defaults to data/raw/.
        force: Re-download even if files exist.

    Returns:
        Path to the directory containing CSV files.
    """
    data_dir = data_dir or RAW_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / "train.csv"
    store_path = data_dir / "store.csv"

    if train_path.exists() and store_path.exists() and not force:
        print(f"[data_loader] Dataset already exists at {data_dir}")
        return data_dir

    for url, dest in [(TRAIN_URL, train_path), (STORE_URL, store_path)]:
        print(f"[data_loader] Downloading {dest.name} ...")
        urllib.request.urlretrieve(url, str(dest))

    print(f"[data_loader] Dataset ready at {data_dir}")
    return data_dir


def load_raw_data(data_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load raw train.csv and store.csv into pandas DataFrames.

    Returns:
        (train_df, store_df) tuple of DataFrames.
    """
    data_dir = data_dir or RAW_DIR

    train = pd.read_csv(
        data_dir / "train.csv",
        parse_dates=["Date"],
        low_memory=False,
        dtype={"StateHoliday": str},
    )
    store = pd.read_csv(data_dir / "store.csv")

    print(f"[data_loader] Loaded train: {train.shape[0]:,} rows x {train.shape[1]} cols")
    print(f"[data_loader] Loaded store: {store.shape[0]:,} rows x {store.shape[1]} cols")

    return train, store


def build_sql_features(
    train: pd.DataFrame, store: pd.DataFrame
) -> pd.DataFrame:
    """
    SQL-based feature engineering using DuckDB.

    Demonstrates production-grade analytical SQL:
    - JOINs: Enrich transactions with store metadata
    - CASE: Categorical binning (competition proximity, assortment labels)
    - Window Functions: LAG for lag features, AVG/STDDEV OVER for rolling stats
    - CTEs: Multi-step Year-over-Year growth computation
    - GROUP BY + aggregations: Store-level performance metrics
    - RANK / NTILE: Store performance ranking and quartile assignment

    Args:
        train: Raw transaction DataFrame (Date, Store, Sales, ...)
        store: Store metadata DataFrame (StoreType, Assortment, ...)

    Returns:
        Enriched DataFrame with SQL-engineered features.
    """
    con = duckdb.connect()
    con.register("train_raw", train)
    con.register("store_info", store)

    # ------------------------------------------------------------------
    # Step 1: JOIN + CASE — Enrich transactions with store metadata
    # ------------------------------------------------------------------
    con.execute("""
        CREATE TEMPORARY TABLE enriched AS
        SELECT
            t.Store,
            t.DayOfWeek,
            t.Date,
            t.Sales,
            t.Customers,
            t.Promo,
            t.StateHoliday,
            t.SchoolHoliday,
            s.StoreType,
            s.Assortment,
            s.CompetitionDistance,
            s.CompetitionOpenSinceMonth,
            s.CompetitionOpenSinceYear,
            s.Promo2,
            s.Promo2SinceWeek,
            s.Promo2SinceYear,
            CASE
                WHEN s.CompetitionDistance < 500  THEN 'very_close'
                WHEN s.CompetitionDistance < 2000 THEN 'close'
                WHEN s.CompetitionDistance < 10000 THEN 'moderate'
                ELSE 'far'
            END AS competition_proximity,
            CASE s.Assortment
                WHEN 'a' THEN 'basic'
                WHEN 'b' THEN 'extra'
                WHEN 'c' THEN 'extended'
                ELSE 'unknown'
            END AS assortment_label
        FROM train_raw t
        LEFT JOIN store_info s ON t.Store = s.Store
        WHERE t.Open = 1 AND t.Sales > 0
    """)

    # ------------------------------------------------------------------
    # Step 2: Window Functions — Lag features and rolling statistics
    # ------------------------------------------------------------------
    con.execute("""
        CREATE TEMPORARY TABLE with_windows AS
        SELECT
            *,
            -- LAG: historical sales for time-series forecasting
            LAG(Sales, 7)  OVER (PARTITION BY Store ORDER BY Date) AS sales_lag_7d,
            LAG(Sales, 14) OVER (PARTITION BY Store ORDER BY Date) AS sales_lag_14d,
            LAG(Sales, 28) OVER (PARTITION BY Store ORDER BY Date) AS sales_lag_28d,
            -- Rolling 7-day average
            AVG(Sales) OVER (
                PARTITION BY Store ORDER BY Date
                ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ) AS sales_roll_7d_avg,
            -- Rolling 30-day average
            AVG(Sales) OVER (
                PARTITION BY Store ORDER BY Date
                ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
            ) AS sales_roll_30d_avg,
            -- Rolling 30-day volatility
            STDDEV(Sales) OVER (
                PARTITION BY Store ORDER BY Date
                ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
            ) AS sales_roll_30d_std,
            -- Promo effectiveness rate (30-day window)
            AVG(CAST(Promo AS DOUBLE)) OVER (
                PARTITION BY Store ORDER BY Date
                ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
            ) AS promo_rate_30d
        FROM enriched
    """)

    # ------------------------------------------------------------------
    # Step 3: CTEs — Year-over-Year growth rates per store-month
    # ------------------------------------------------------------------
    con.execute("""
        CREATE TEMPORARY TABLE yoy_growth AS
        WITH monthly_agg AS (
            SELECT
                Store,
                EXTRACT(YEAR FROM Date)  AS yr,
                EXTRACT(MONTH FROM Date) AS mo,
                AVG(Sales) AS avg_monthly_sales
            FROM enriched
            GROUP BY Store, EXTRACT(YEAR FROM Date), EXTRACT(MONTH FROM Date)
        ),
        with_prev AS (
            SELECT
                Store, yr, mo, avg_monthly_sales,
                LAG(avg_monthly_sales) OVER (
                    PARTITION BY Store, mo ORDER BY yr
                ) AS prev_year_avg
            FROM monthly_agg
        )
        SELECT
            Store, yr, mo,
            CASE
                WHEN prev_year_avg IS NOT NULL AND prev_year_avg > 0
                THEN (avg_monthly_sales - prev_year_avg) / prev_year_avg * 100
                ELSE NULL
            END AS yoy_growth_pct
        FROM with_prev
    """)

    # ------------------------------------------------------------------
    # Step 4: Store-level performance ranking (RANK, NTILE)
    # ------------------------------------------------------------------
    con.execute("""
        CREATE TEMPORARY TABLE store_ranks AS
        SELECT
            Store,
            AVG(Sales)    AS store_avg_sales,
            STDDEV(Sales) AS store_sales_volatility,
            RANK()  OVER (ORDER BY AVG(Sales) DESC) AS sales_rank,
            NTILE(4) OVER (ORDER BY AVG(Sales) DESC) AS sales_quartile
        FROM enriched
        GROUP BY Store
    """)

    # ------------------------------------------------------------------
    # Step 5: Final JOIN — Combine all feature layers
    # ------------------------------------------------------------------
    result = con.execute("""
        SELECT
            w.*,
            y.yoy_growth_pct,
            r.store_avg_sales,
            r.store_sales_volatility,
            r.sales_rank,
            r.sales_quartile
        FROM with_windows w
        LEFT JOIN yoy_growth y
            ON  w.Store = y.Store
            AND EXTRACT(YEAR  FROM w.Date) = y.yr
            AND EXTRACT(MONTH FROM w.Date) = y.mo
        LEFT JOIN store_ranks r
            ON w.Store = r.Store
        ORDER BY w.Store, w.Date
    """).fetchdf()

    con.close()

    print(
        f"[data_loader] SQL features complete: "
        f"{result.shape[0]:,} rows x {result.shape[1]} cols"
    )
    return result
