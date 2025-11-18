# Usage Guide

## Overview

This guide explains how to use the sentiment analysis pipeline to process SEC filings and generate sentiment scores.

## Basic Usage

### 1. Process Portfolio Universe

The most common use case is processing the portfolio universe (annual stock baskets):

```bash
python run_process_portfolio_universe.py
```

**What this does:**
- Loads portfolio universe from `portfolio_universes.parquet`
- For each company-year, finds the most recent SEC filing
- Calculates sentiment scores
- Saves results to `sentiment_scores_portfolio.parquet`

**Expected output:**
```
Loading model: us4/fin-llama3.1-8b
GPU Profile: H100 80GB - Maximum performance
Model loaded successfully!
Loading portfolio universe from portfolio_universes.parquet...
Loaded 5,500 rows
Processing 5,500 rows...
Progress: 100/5500 [==================] 2% ETA: 45min
```

### 2. Process Training Universe

For training machine learning models with monthly snapshots:

```bash
python run_process_training_universe.py
```

**What this does:**
- Loads training universe from `training_universes.parquet`
- For each company-month, finds recent filing within 2-year lookback
- Calculates sentiment scores
- Saves results to `sentiment_scores_training.parquet`

**Expected runtime**: 
- Portfolio universe (5,500 companies): ~1 hour on H100
- Training universe (244,000 rows): ~10-15 hours on H100

### 3. Process Individual Year

To process all filings from a specific year:

```bash
python run_main.py
```

Edit the script to specify which year:
```python
# In run_main.py or scripts/main.py
sec_df = load_sec_data(year=2015, sample_size=config.SAMPLE_SIZE)
```

## Testing and Validation

### Test Setup

Verify your configuration is correct:

```bash
python run_check_setup.py
```

**This checks:**
- Python dependencies installed
- GPU is detected
- Data files are accessible
- Configuration is valid

### Test Speed

Estimate processing time:

```bash
python run_test_speed.py
```

**Output shows:**
- Time per document
- Documents per minute
- Estimated total time
- GPU memory usage

### Test Sentiment Calculation

Verify model is producing reasonable sentiment scores:

```bash
python run_test_sentiment_calculation.py
```

**This tests:**
- Model responds correctly to positive text
- Model responds correctly to negative text  
- Model distinguishes between sentiments
- Token IDs are correct

### Test Preprocessing

See the impact of text preprocessing:

```bash
python run_test_preprocessing.py
```

**Shows:**
- Original vs processed text length
- Processing speed improvement
- Text reduction percentage

## Understanding Output

### Output Format

Results are saved as Parquet files with these columns:

**sentiment_scores_portfolio.parquet:**
- `year`: Portfolio year
- `gvkey`: Company identifier
- `sentiment_score`: Overall sentiment (-1 to +1)
- `prob_p`: Probability of positive sentiment (0-1)
- `prob_n`: Probability of negative sentiment (0-1)
- `prob_z`: Probability of neutral sentiment (0-1)
- `filing_date`: Date of the filing used
- `filing_type`: Type of filing (10K or 10Q)
- `num_chunks`: Number of text chunks processed
- `status`: Processing status (success, error, etc.)

**sentiment_scores_training.parquet:**
Same columns, but with `month_key` instead of `year`

### Interpreting Sentiment Scores

**sentiment_score = prob_p - prob_n**

- **+1.0**: Extremely positive (very unlikely in financial text)
- **+0.5 to +1.0**: Strong positive sentiment
- **+0.2 to +0.5**: Moderate positive sentiment
- **-0.2 to +0.2**: Neutral or mixed sentiment
- **-0.5 to -0.2**: Moderate negative sentiment
- **-1.0 to -0.5**: Strong negative sentiment
- **-1.0**: Extremely negative (very unlikely)

**Typical financial filing scores:**
- Most filings: -0.3 to +0.3 (mixed/neutral)
- Good quarter: +0.1 to +0.4
- Bad quarter: -0.4 to -0.1
- Crisis: -0.5 or lower
- Very positive outlook: +0.5 or higher

### Status Codes

- **success**: Sentiment calculated successfully
- **no_filing_found**: No 10K/10Q found in time window
- **empty_filing**: Filing found but text is empty
- **no_gvkey**: Company identifier is missing
- **error**: Processing error occurred

## Advanced Usage

### Using Custom Sample Size

Test with a small sample before processing everything:

```python
# In core/config.py
SAMPLE_SIZE = 100  # Process first 100 companies
```

Then run normally:
```bash
python run_process_portfolio_universe.py
```

### Resume from Interruption

If processing is interrupted, the pipeline can resume:

1. Check for temporary file: `temp_sentiment_scores_portfolio.csv`
2. The script will automatically detect and continue
3. Or manually: copy temp file to main output and restart

### Processing Multiple Years

To batch process multiple years:

```python
# Create a custom script
for year in range(2013, 2024):
    print(f"\nProcessing year {year}")
    sec_df = load_sec_data(year=year)
    # ... process
    results.to_parquet(f"sentiment_{year}.parquet")
```

### Parallel Processing

For very large datasets, you can split processing:

1. Split input file by company or year
2. Run multiple instances with different subsets
3. Combine results afterwards

```python
# Example: Process by letter ranges
companies_A_M = df[df['gvkey'] < 'M']
companies_N_Z = df[df['gvkey'] >= 'M']
```

## Data Management

### Viewing Results

Use the utility script to inspect output:

```bash
python run_view_parquet.py sentiment_scores_portfolio.parquet
```

**Shows:**
- Number of rows
- Column names and types
- First few rows
- Summary statistics

### Converting to CSV

If you need CSV format:

```python
import pandas as pd
df = pd.read_parquet("sentiment_scores_portfolio.parquet")
df.to_csv("sentiment_scores_portfolio.csv", index=False)
```

### Filtering Results

Extract only successful processing:

```python
import pandas as pd
df = pd.read_parquet("sentiment_scores_portfolio.parquet")
successful = df[df['status'] == 'success']
successful.to_parquet("sentiment_scores_clean.parquet")
```

### Finalizing Output

Create clean output with only required columns:

```bash
python run_finalize_output.py
```

This creates `final_sentiment_scores.parquet` with:
- Only essential columns
- Only successful rows
- Optimized file size

## Monitoring Progress

### Real-time Monitoring

While processing runs, monitor in another terminal:

```bash
# Watch GPU usage
watch -n 1 nvidia-smi

# Check output file size
watch -n 10 "ls -lh sentiment_scores_portfolio.parquet"

# Count processed rows
watch -n 10 "wc -l temp_sentiment_scores_portfolio.csv"
```

### Log Files

Processing creates log information:
- Console output shows progress bars
- Errors logged to `processing_errors_portfolio.csv`
- Check for warnings about OOM or skipped chunks

## Performance Optimization

### Maximize Speed

1. **Use fastest GPU**: H100 > A100 > A6000 > V100 > T4
2. **Enable preprocessing**: `USE_PREPROCESSING = True`
3. **Increase batch size**: If memory allows
4. **Increase chunk size**: Larger chunks = fewer per document
5. **Use full precision**: Faster than quantization on modern GPUs

### Minimize Memory Usage

1. **Enable 4-bit quantization**: `USE_4BIT = True`
2. **Reduce batch size**: Lower BATCH_SIZE value
3. **Reduce chunk size**: Lower MAX_CHUNK_TOKENS
4. **Close other applications**: Free up GPU memory

### Balance Speed and Memory

1. Start with auto-configured settings (based on GPU_TYPE)
2. Monitor GPU memory with `nvidia-smi`
3. If memory < 80% used: increase BATCH_SIZE
4. If OOM errors: decrease BATCH_SIZE or MAX_CHUNK_TOKENS

## Common Workflows

### Workflow 1: First-Time Processing

```bash
# 1. Setup and test
python run_check_setup.py
python run_test_speed.py

# 2. Test with small sample
# Edit config.py: SAMPLE_SIZE = 10
python run_process_portfolio_universe.py

# 3. Process full dataset
# Edit config.py: SAMPLE_SIZE = None
python run_process_portfolio_universe.py

# 4. Finalize output
python run_finalize_output.py
```

### Workflow 2: Iterative Testing

```bash
# Test different configurations
# Edit config.py, then:
python run_test_speed.py

# Compare results
python run_test_sentiment_calculation.py

# When satisfied, run full processing
python run_process_portfolio_universe.py
```

### Workflow 3: Production Processing

```bash
# Automated pipeline
python run_check_setup.py && \
python run_process_portfolio_universe.py && \
python run_finalize_output.py && \
echo "Processing complete!"
```

## Next Steps

After successful processing:
1. Review output in `sentiment_scores_portfolio.parquet`
2. Check `processing_errors_portfolio.csv` for any issues
3. Analyze sentiment distribution and statistics
4. Use sentiment scores in your models or analysis

## Getting Help

If you encounter issues:
1. Check TROUBLESHOOTING.md for common problems
2. Verify CONFIGURATION.md settings
3. Review error messages in console output
4. Check `processing_errors_portfolio.csv` for details

