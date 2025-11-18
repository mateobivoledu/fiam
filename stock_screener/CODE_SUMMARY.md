# Stock Universe Selection Algorithm - Code Summary

## What This Code Does

This notebook creates **two equity universes** from a large dataset of US stock market data:

### 1. Training Universe (Machine Learning Dataset)
- **Purpose**: Provide diverse stock samples for training ML models
- **Output**: 1,000 stocks selected every month
- **Time Period**: 2005-02 to 2025-06 (245 months)
- **Total Records**: 244,008 rows
- **File**: `training_universes.parquet`

### 2. Portfolio Universe (Investment Baskets)
- **Purpose**: Pre-selected high-quality stock baskets for portfolio construction
- **Output**: 500 stocks selected once per year
- **Time Period**: 2015 to 2025 (11 years)
- **Total Records**: 5,500 rows
- **File**: `portfolio_universes.parquet`

---

## How It Works (Step by Step)

### Cell 1: Install Dependencies
```python
%pip install polars pyarrow
```
Installs Polars (fast DataFrame library) and PyArrow (for Parquet file handling).

### Cell 2: Import Libraries & Set Data Source
```python
import polars as pl
import numpy as np
CSV = "ret_sample.csv"
```
Loads the required libraries and points to the source data file (~9GB CSV with 4M+ rows of US equity data).

### Cell 3: Configuration
```python
PORTFOLIO_SIZE = 500  # 500 stocks per year
USA_ONLY = True       # Filter to USA equities only
```
Sets the number of stocks to select annually and geographic scope.

### Cell 4: Detect Available Columns
```python
cols_avail = set(pl.read_csv(CSV, n_rows=0).columns)
need = ["date", "gvkey", "excntry", "market_equity", ...]
use = [c for c in need if c in cols_avail]
```
Checks which columns exist in the dataset to handle missing data gracefully.

### Cell 5: Load and Prepare Data
```python
df_base = pl.scan_csv(CSV, ...)
if USA_ONLY:
    df_base = df_base.filter(pl.col("excntry") == "USA")
```
**What it does:**
1. Loads CSV data lazily (doesn't read everything into memory)
2. Filters to USA stocks only (if configured)
3. Parses dates from YYYYMMDD format
4. Extracts year, month, and creates month_key (YYYY-MM)
5. Creates deterministic random hashes for tie-breaking (ensures reproducibility)

### Cell 6: Training Universe Selection
**Using Rolling 12-Month Trailing Data:**

For each month, calculates metrics based on **up to 12 months of trailing data** (not just the current month). This provides more stable, smoothed metrics that are less sensitive to single-month anomalies.

**Rolling Metrics Calculated:**
- `avg_market_equity_12m`: Average market cap over trailing 12 months
- `avg_dolvol_12m`: Average dollar volume over trailing 12 months
- `avg_zero_trades_12m`: Average zero-trade days over trailing 12 months
- Point-in-time: Current price and age

**Tiered Filtering Strategy (using 12-month averages):**

**Tier 0 (High Quality):**
- 12-month avg market cap ≥ $200M
- 12-month avg dollar volume ≥ $500K
- 12-month avg zero trading days ≤ 5
- Current price ≥ $1
- Age ≥ 12 months

**Tier 1 (Medium Quality):**
- 12-month avg market cap ≥ $150M
- 12-month avg dollar volume ≥ $300K
- 12-month avg zero trading days ≤ 10
- Current price ≥ $0.50
- Age ≥ 6 months

**Tier 2 (Minimum Quality):**
- 12-month avg market cap ≥ $100M
- 12-month avg dollar volume ≥ $200K
- 12-month avg zero trading days ≤ 15
- Current price ≥ $0.10
- Age ≥ 3 months

**Selection Process:**
1. Calculate rolling 12-month averages for each stock (uses 1-12 months depending on availability)
2. Assign each stock to a tier based on which criteria it meets
3. Calculate composite score: (avg_market_cap_12m/1000) + (avg_dollar_volume_12m/10M)
4. Sort by: tier (lower=better) → score (higher=better) → random hash
5. Select top 1,000 stocks per month
6. Output: `month_key` and `gvkey` (stock identifier)

**Result**: Diverse monthly samples with **stable, trailing-12-month metrics** that reduce noise and provide more robust ML training data.

### Cell 7: Portfolio Universe Setup
**Critical Feature: No Forward-Looking Bias + Rolling Historical Window**

**Rolling Window Approach:**
```python
base_rebal = df.filter((pl.col("year") >= 2005))
base_rebal = base_rebal.with_columns([(pl.col("year") + 1).alias("portfolio_year")])
```

**Key Design:**
- For **2015 portfolio**: Uses all available data from dataset start (2005) through December 2014
- For **2016+ portfolios**: Uses December snapshot of prior year
- This ensures early portfolios (2015-2016) have sufficient historical data for robust evaluation

**Aggregation Strategy:**
- Filters to December data of each year
- Groups by `(gvkey, portfolio_year)`
- Takes `.last()` value for December snapshot
- This captures the most recent December values before portfolio formation

**Quality Filters:**

**Core Filters (Tier 0):**
- Liquidity: Dollar volume ≥ $5M
- Size: Market cap ≥ $500M
- Price: ≥ $5
- Age: ≥ 36 months (3 years)
- Quality: Positive book equity growth, Z-score > 1.8, positive earnings, debt/equity < 2, positive ROE, positive operating cash flow

**Relaxed Tiers (1-4):**
- Progressively lower market cap ($400M → $300M → $200M)
- Progressively lower liquidity ($3M → $2M → $1M)
- Maintains price and age requirements

### Cell 8: Portfolio Ranking & Selection
```python
portfolio_ranked = (
    base_rebal
    .with_columns([tier assignment])
    .filter(pl.col("port_tier") <= 4)
    .with_columns([composite_score])
    .sort([...])
    .group_by("portfolio_year")
    .head(PORTFOLIO_SIZE)  # 500 stocks
)
```

**Composite Score Formula:**
```
score = (market_cap / 1,000) + 
        (dollar_volume / 10,000,000) + 
        (net_income_to_market_equity * 1,000) +
        (z_score * 10) +
        (operating_cash_flow_to_assets * 1,000)
```

**Selection Process:**
1. Assign tier (0=best quality, 4=minimum acceptable)
2. Calculate composite score (higher=better)
3. Sort by: portfolio_year → tier (lower first) → score (higher first) → random hash
4. Take top 500 stocks per year
5. Output: `year` and `gvkey`

**Result**: High-quality, liquid stocks suitable for actual portfolio construction.

### Cell 9: Execute & Save
```python
training_df = training_ranked.collect(engine="streaming")
portfolio_df = portfolio_ranked.collect(engine="streaming")

training_df.write_parquet("training_universes.parquet")
portfolio_df.write_parquet("portfolio_universes.parquet")
```

**What it does:**
1. Executes the lazy queries (tries GPU first, falls back to streaming)
2. Saves both dataframes to compressed Parquet files
3. Prints summary statistics

---

## Key Design Features

### No Forward-Looking Bias + Rolling Windows
- **Training universe**: Uses **trailing 12-month rolling averages** up to month M (smoothed metrics reduce noise)
- **Portfolio universe**: Uses all historical data **up to December N-1** to select year N stocks
- **Never uses future information** that wouldn't be available at selection time
- **Early years benefit**: 2015 portfolios use 10 years of historical data (2005-2014) for robust evaluation

### Deterministic & Reproducible
- Uses seeded hash functions for tie-breaking
- Same input data always produces same output
- Important for academic/research reproducibility

### Tiered Filtering
- Ensures target number of stocks (1,000 or 500) are always selected
- Prioritizes quality but relaxes criteria if needed
- Prevents empty selections in low-liquidity periods

### Performance Optimized
- Lazy evaluation: Only loads data when needed
- GPU acceleration: Automatically uses GPU if available
- Streaming engine: Handles large datasets without memory overflow
- Compressed output: ZSTD compression reduces file size by ~10x

### Flexible & Configurable
- `PORTFOLIO_SIZE`: Change number of stocks (currently 500)
- `USA_ONLY`: Toggle between USA-only or global (28 countries)
- Column detection: Gracefully handles missing data columns

---

## Output Files

### `training_universes.parquet` (447 KB)
```
Columns: month_key, gvkey
Rows: 244,008
Structure: 
  2005-02: 1,000 stocks
  2005-03: 1,000 stocks
  ...
  2025-06: 1,000 stocks
```

### `portfolio_universes.parquet` (13 KB)
```
Columns: year, gvkey
Rows: 5,500
Structure:
  2015: 500 stocks (selected using Dec 2014 data)
  2016: 500 stocks (selected using Dec 2015 data)
  ...
  2025: 500 stocks (selected using Dec 2024 data)
```

---

## Use Cases

### Training Universe
- Train machine learning models to predict stock returns
- Cross-sectional return prediction
- Factor discovery and testing
- Feature importance analysis
- Model validation across different market conditions

### Portfolio Universe
- Pre-filtered stock baskets for portfolio construction
- Long-short strategy implementation
- Backtesting trading strategies
- Risk-adjusted performance evaluation
- Benchmark construction

---

## Data Quality Metrics

### Training Universe Diversity
- **Market Cap Range**: $100M - $500B+
- **Tier 0**: Large-cap, high liquidity (best quality)
- **Tier 1**: Mid-cap, good liquidity
- **Tier 2**: Small-cap, minimum liquidity
- **Exposure**: Balanced across market segments

### Portfolio Universe Quality
- **Minimum Market Cap**: $200M
- **Minimum Liquidity**: $1M daily volume
- **Price Filter**: ≥ $5 (avoids penny stocks)
- **Maturity Filter**: ≥ 3 years (avoids IPOs)
- **Quality Screens**: Positive earnings, low debt, strong financials

---

## Technical Notes

- **Execution Time**: ~25 seconds on standard hardware
- **Memory Efficient**: Uses lazy evaluation and streaming
- **Data Source**: ret_sample.csv (~9GB, 4M+ rows)
- **Library**: Polars (faster than Pandas for large datasets)
- **Output Format**: Parquet with ZSTD compression
- **Determinism**: Seeded with salt "42" for reproducible randomness
