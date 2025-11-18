# Ready to Run

## Quick Start (Without Sentiment)

### Add This File to Root Directory:
1. `ret_sample.csv` (your denoised version)

### Then Run in Order:
1. `stock_screener/stock_screen.ipynb` (generates universes)
2. `neural_net/neural_network_training.ipynb` (trains models → saves to `models/`)
3. `portfolio_construction/portfolio_builder.ipynb` (builds portfolios)

## Optional: Generate Sentiment Scores

If you want to enhance predictions with sentiment analysis from SEC filings:

### 1. Setup Sentiment Pipeline
```bash
cd sentiment
pip install -r requirements.txt
```

### 2. Configure
Edit `sentiment/core/config.py`:
- Set your GPU type (H100, A100, A6000, V100, or T4)
- Set path to SEC filing data
- Set Hugging Face token for model access

### 3. Generate Sentiment Scores
```bash
# Process portfolio universe (5,500 companies, ~1 hour on H100)
python run_process_portfolio_universe.py

# OR process training universe (244,000 rows, ~10-15 hours on H100)
python run_process_training_universe.py
```

### 4. Use Sentiment Data
- Place generated `sentiment_scores_portfolio.parquet` as `sentiment.csv` in root
- Run the main pipeline as above (will automatically include sentiment)

### Documentation
See `sentiment/docs/` for detailed guides:
- `README.md` - Overview
- `SETUP.md` - Installation
- `CONFIGURATION.md` - GPU settings
- `USAGE.md` - How to run
- `QUICK_REFERENCE.md` - Command reference

## That's It
Everything is configured correctly. The pipeline works with or without sentiment data.
