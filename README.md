# ASSET-MANAGEMENT-HACKATHON-2025

## Overview
Stock selection and portfolio construction for the 2025 Asset Management Hackathon.

## Project Structure

### Required Data Files (Root Directory)
- **`ret_sample.csv`**: Main dataset with stock returns and firm characteristics (9GB)
  - Columns: gvkey, datadate, ret_1_0 (target), ret_3_1, 147 firm characteristics
  - Coverage: Global equities, 28 countries, 2005-2025
- **`sentiment.csv`**: Optional quarterly sentiment scores
  - Columns: gvkey, date (YYYY-MM format), sentiment_score
  - Frequency: Quarterly scores (March, June, September, December)
  - Usage: Forward-filled within each quarter for all months

### Stock Screening (`stock_screener/`)
- **`stock_screen.ipynb`**: Universe construction notebook
  - **Training Universe**: 1,000 stocks per quarter (March, June, September, December)
    - Uses trailing 12-month rolling metrics for liquidity and size filters
    - Tiered selection based on market cap, volume, price, and age
    - Output: `training_universes.parquet` (~80 quarters × 1,000 stocks)
  - **Portfolio Universe**: 500 stocks per year (annual rebalancing)
    - Uses December N-1 data to construct portfolio for year N
    - Quality filters: profitability, leverage, Altman Z-score
    - Output: `portfolio_universes.parquet` (11 years × 500 stocks)
  - No forward-looking bias: All selections use strictly historical data

### Neural Network Training (`neural_net/neural_network_training.ipynb`)
- **Base Model**: Trained once on 2005-2014 data, then frozen
  - Architecture: input → 256 → 128 → 64 embedding
  - Captures long-term cross-sectional patterns
- **Adaptive Heads**: Retrained yearly (2015-2025)
  - Architecture: 64 → 32 → 1 return prediction
  - Adapts to changing market regimes
- **Training Data**: Filtered to 1,000 stocks per quarter from `training_universes.parquet`
- **Features**: Firm characteristics from `ret_sample.csv` (+ optional sentiment with quarterly forward-fill)
- **Target**: Next-month returns (`ret_1_0`)
- **Outputs**: Saved to `models/` directory at root level
  - `base_model.pt`: Frozen base model weights
  - `head_YYYY.pt`: Adaptive head weights for each year (2015-2025)
  - `scaler.pkl`: StandardScaler fitted on 2005-2014 training data

### Portfolio Construction (`portfolio_construction/portfolio_builder.ipynb`)
- **`portfolio_builder.ipynb`**: Monthly portfolio construction with smart rebalancing
  - Uses neural network predictions as signals
  - **Portfolio Universe**: Filtered to 500 pre-screened stocks per year from `portfolio_universes.parquet`
  - Strategy: 100 long + 100 short = 200 positions
  - Equal-weight within each leg (dollar-neutral)
  - **Smart Rebalancing**: Only rebalances if expected return delta > transaction costs
  - **Transaction Costs**: 5 bps per trade, explicitly modeled and deducted
  - Monthly rebalancing throughout 2015-2025
  - **Competition Evaluation Metrics** (matching `portfolio_analysis_hackathon.py`):
    * **Return**: Total return, annualized return, avg monthly return
    * **Risk**: Sharpe ratio, max drawdown, max 1-month loss, win rate
    * **CAPM**: Alpha (Newey-West HAC), t-statistic, p-value, beta, information ratio
    * **Turnover**: Long/short portfolio turnover, dollar turnover, transaction costs

### Sentiment Analysis (Optional - `sentiment/`)
- **Purpose**: Generate sentiment scores from SEC financial filings (10-K and 10-Q reports)
- **Model**: Fin-LLaMA 3.1 8B fine-tuned on financial news
- **Output**: Sentiment scores ranging from -1 (negative) to +1 (positive)
- **Usage**: Can be used as an additional feature in the neural network
- **Pipeline**:
  - Processes SEC filings from compressed archives
  - Uses GPU-accelerated language model for sentiment analysis
  - Supports multiple GPU types (H100, A100, A6000, V100, T4)
  - Automatic optimization based on available hardware
- **Documentation**: See `sentiment/docs/` for complete setup and usage guides
  - `README.md`: Overview and quick start
  - `SETUP.md`: Installation instructions
  - `CONFIGURATION.md`: GPU settings and optimization
  - `USAGE.md`: How to run the pipeline
  - `TROUBLESHOOTING.md`: Common issues and solutions
- **Key Features**:
  - Text preprocessing for 30-50% faster processing
  - Batch processing with automatic memory management
  - Resume capability for interrupted runs
  - Caching to avoid reprocessing same filings

## Workflow

### Standard Workflow (Without Sentiment)
1. **Prepare data**: Place `ret_sample.csv` in root directory
2. **Screen stocks**: Run `stock_screener/stock_screen.ipynb` → generates training/portfolio universes
3. **Train models**: Run `neural_net/neural_network_training.ipynb` → trains base model + yearly heads
4. **Construct portfolios**: Run `portfolio_construction/portfolio_builder.ipynb` → generates monthly positions and returns

### Extended Workflow (With Sentiment Analysis)
1. **Prepare data**: Place `ret_sample.csv` in root directory
2. **Setup sentiment pipeline**: Configure `sentiment/core/config.py` with your GPU type and data path
3. **Generate sentiment scores**: 
   ```bash
   cd sentiment
   python run_process_portfolio_universe.py  # For annual portfolio universe
   # OR
   python run_process_training_universe.py   # For monthly training universe
   ```
4. **Copy sentiment output**: Place generated `sentiment_scores_*.parquet` as `sentiment.csv` in root
5. **Screen stocks**: Run `stock_screener/stock_screen.ipynb`
6. **Train models**: Run `neural_net/neural_network_training.ipynb` (will include sentiment feature)
7. **Construct portfolios**: Run `portfolio_construction/portfolio_builder.ipynb`

**Note**: The pipeline works with or without sentiment data. Sentiment is optional but may improve prediction accuracy.

## Key Design Decisions
- **Quarterly training universes**: Reduces data volume while maintaining temporal diversity
- **Quarterly sentiment forward-fill**: Use most recent quarterly sentiment score for all months in that quarter
- **Filtered training**: Neural network trains only on 1,000 pre-screened stocks per quarter
- **Filtered portfolio selection**: Portfolio construction selects only from 500 pre-screened stocks per year
- **Frozen base + adaptive heads**: Balances stability with regime adaptation
- **100-250 position constraint**: Competition requirement for diversification
- **Monthly rebalancing with smart rebalancing**: Only trades when expected benefit > transaction cost
- **Centralized model storage**: All models saved to root-level `models/` directory for easy access