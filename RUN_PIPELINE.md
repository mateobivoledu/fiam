# Pipeline Execution Guide

## Setup Complete

All code has been reviewed and updated:
- Polars installed in venv
- Models directory created
- ret_sample.csv copied to root
- Notebooks updated to use correct column names (`date` instead of `datadate`)
- Sentiment data is optional (will be skipped if not present)
- ret_sample.csv treated as denoised data
- Sentiment analysis pipeline available in `sentiment/` folder for optional use

## Execution Steps

### Step 1: Train Neural Network (Manual - Run in Jupyter/VS Code)

Open and run `neural_net/neural_network_training.ipynb` in Jupyter or VS Code

**What it does:**
- Loads ret_sample.csv (treating as denoised)
- Trains frozen base model on 2005-2014 data
- Trains yearly adaptive heads for 2015-2025
- Saves models to `models/` directory:
  - `base_model.pt` (frozen base)
  - `head_2015.pt` through `head_2025.pt` (yearly heads)
  - `scaler.pkl` (feature scaler)

**Expected runtime:** 30-60 minutes depending on hardware

**Output files:**
- `models/base_model.pt`
- `models/head_YYYY.pt` (11 files for years 2015-2025)
- `models/scaler.pkl`

---

### Step 2: Construct Portfolios (Manual - Run in Jupyter/VS Code)

Open and run `portfolio_construction/portfolio_builder.ipynb` in Jupyter or VS Code

**What it does:**
- Loads trained models
- Generates monthly predictions for 2015-2025
- Constructs self-optimizing portfolios (50-125 positions per side)
- Calculates performance metrics
- Generates visualizations

**Expected runtime:** 5-15 minutes

**Output files:**
- `portfolio_construction/monthly_portfolio_positions.csv`
- `portfolio_construction/monthly_portfolio_returns.csv`
- `portfolio_construction/portfolio_summary.csv`
- `portfolio_construction/portfolio_performance.png`

---

## Optional: Generate Sentiment Scores Before Training

If you want to use sentiment analysis from SEC filings as an additional feature:

### Setup Sentiment Pipeline (One-Time)
1. Navigate to sentiment folder:
   ```bash
   cd sentiment
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure `sentiment/core/config.py`:
   - Set `GPU_TYPE` to match your hardware (H100, A100, A6000, V100, T4)
   - Set `ROOT_SEC_DATA_FOLDER_PATH` to your SEC data location
   - Set `HF_TOKEN` for Hugging Face model access

4. Test setup:
   ```bash
   python run_check_setup.py
   python run_test_speed.py
   ```

### Generate Sentiment Scores

**For Portfolio Universe (Recommended for initial testing):**
```bash
python run_process_portfolio_universe.py
```
- Processes 5,500 companies
- Expected time: ~1 hour on H100, ~2-3 hours on A100
- Output: `sentiment_scores_portfolio.parquet`

**For Training Universe (Full monthly data):**
```bash
python run_process_training_universe.py
```
- Processes 244,000 company-months
- Expected time: ~10-15 hours on H100, ~24-36 hours on A100
- Output: `sentiment_scores_training.parquet`

### Use Sentiment in Pipeline

1. Copy sentiment output to root as `sentiment.csv`
2. Neural network will automatically detect and use sentiment scores
3. Adds one additional feature to the model

**Documentation**: See `sentiment/docs/` for complete guides:
- `README.md`: Overview and quick start
- `SETUP.md`: Detailed installation
- `CONFIGURATION.md`: GPU optimization settings
- `USAGE.md`: Running the pipeline
- `TROUBLESHOOTING.md`: Common issues
- `QUICK_REFERENCE.md`: Command cheat sheet

---

## Expected Results

### Without Sentiment Data
The pipeline will print:
```
No sentiment data found - continuing without it
```

This is expected and normal! The system uses only the 147 firm characteristics from ret_sample.csv.

### Performance Metrics
After running both notebooks, you'll get:
- Total return (net of fees)
- Annualized Sharpe ratio
- Alpha vs S&P 500 (Newey-West HAC regression)
- Information ratio
- Turnover analysis
- Position count statistics

---

## Manual Execution in VS Code

1. **Activate venv in VS Code:**
   - Select Python interpreter: `.venv\Scripts\python.exe`
   - Open notebook file
   
2. **Run cells:**
   - Click "Run All" or execute cell by cell
   - Watch for output and errors
   
3. **Monitor progress:**
   - Training notebook shows progress per year
   - Portfolio notebook shows month-by-month predictions

---

## Troubleshooting

### If models don't load:
- Check that `models/` directory exists
- Verify all `.pt` files were created
- Check file paths in notebooks use `../models/`

### If data loading fails:
- Verify `ret_sample.csv` is in root directory
- Check `stock_screener/training_universes.parquet` exists
- Check `stock_screener/portfolio_universes.parquet` exists

### If sentiment error appears:
- This is normal! Code will continue without sentiment
- System uses only 147 firm characteristics
- To add sentiment: Follow "Optional: Generate Sentiment Scores" section above

### If feature count mismatch:
- Training and portfolio notebooks must exclude same columns
- Check `exclude_cols` lists match in both notebooks
- Current exclusions: `['gvkey', 'date', 'year', 'month', 'quarter', 'date_dt', 'ret_1_0', 'ret_3_1', 'id', 'iid', 'excntry', 'char_date', 'char_eom', 'ret_eom', 'stock_ret']`

---

## Competition Compliance

The pipeline automatically ensures:
- Position count: 100-250 total (50-125 per side)
- Dollar-neutral: Long + Short = 0
- Monthly rebalancing
- Transaction costs: 5 bps per trade
- OOS period: 2015-2025
- No look-ahead bias

---

## Success Criteria

You'll know it worked when you see:
1. **After training:** 11 `.pt` files + 1 `.pkl` file in `models/`
2. **After portfolio construction:** 
   - 4 output files in `portfolio_construction/`
   - Performance visualization saved
   - Summary table with Sharpe ratio and alpha

