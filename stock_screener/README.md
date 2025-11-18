# Stock Universe Selection - Competition Compliant

## Quick Start
1. Open `stock_screen.ipynb`
2. Run all cells (takes ~25 seconds)
3. Generates two parquet files

## Output Files

### `training_universes.parquet`
- **244,008 rows** (245 months × 1,000 stocks)
- **Columns**: `month_key`, `gvkey`
- **Purpose**: Training data for ML models
- **Period**: 2005-02 to 2025-06
- **Selection**: Tiered filters for diverse market cap exposure

### `portfolio_universes.parquet`
- **5,500 rows** (11 years × 500 stocks)
- **Columns**: `year`, `gvkey`
- **Purpose**: Annual portfolio selection baskets
- **Period**: 2015 to 2025
- **Selection**: High-quality stocks meeting strict criteria

## Key Features

| Feature | Implementation |
|---------|----------------|
| Portfolio size | 500 stocks per year |
| Rebalancing | Annual (every December) |
| OOS Period | 2015-2025 (11 years) |
| No forward-looking bias | Year N uses December N-1 data |
| Training universe | 1,000 stocks per month |

## Configuration

Edit cell 3 to customize:

```python
PORTFOLIO_SIZE = 500  # Number of stocks per annual basket
USA_ONLY = True       # True = USA only, False = global (28 countries)
```

## Data Requirements

- **Source**: `ret_sample.csv` (~9GB, 4M+ rows)
- **Format**: CSV with date, gvkey, market characteristics
- **Geography**: Currently USA only (configurable to global)

## Selection Criteria

### Training Universe (1,000 stocks/month)
- **Tier 0**: $200M+ market cap, $500K+ dollar volume
- **Tier 1**: $150M+ market cap, $300K+ dollar volume  
- **Tier 2**: $100M+ market cap, $200K+ dollar volume
- Ensures diverse exposure across market caps

### Portfolio Universe (500 stocks/year)
- **Tier 0**: $500M+ market cap, $5M+ liquidity, Z-score > 1.8, positive earnings
- **Tier 1**: $500M+ market cap, $5M+ liquidity (no quality filters)
- **Tier 2-4**: Relaxed criteria to ensure 500 stocks
- Price ≥ $5, Age ≥ 3 years (all tiers)
- **Annual selection**: Uses December N-1 data to select year N basket

## Technical Features

- **No Forward-Looking Bias**: Year N basket uses only December N-1 data  
- **Deterministic**: Reproducible results with seeded random tie-breakers  
- **GPU Optimized**: Automatically uses GPU if available, falls back to streaming  
- **Fast**: ~25 seconds execution time  
- **Minimal**: 9 cells, no verbose output
- **Annual Baskets**: 500 stocks per year, selected once annually
