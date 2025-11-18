# Quick Reference Guide

## Command Reference

### Setup and Testing

```bash
# Check if everything is set up correctly
python run_check_setup.py

# Test processing speed
python run_test_speed.py

# Test sentiment accuracy
python run_test_sentiment_calculation.py

# Test preprocessing impact
python run_test_preprocessing.py

# Test data loading
python run_test_training_universe.py
```

### Main Processing

```bash
# Process portfolio universe (5,500 companies)
python run_process_portfolio_universe.py

# Process training universe (244,000 rows)
python run_process_training_universe.py

# Process single year
python run_main.py
```

### Utilities

```bash
# View parquet file contents
python run_view_parquet.py sentiment_scores_portfolio.parquet

# Finalize output (clean and optimize)
python run_finalize_output.py

# Benchmark different quantization settings
python run_benchmark_quantization.py
```

## Configuration Quick Reference

### GPU Types
```python
# In core/config.py
GPU_TYPE = "H100"  # 3x faster than A100, 80GB VRAM
GPU_TYPE = "A100"  # High performance, 80GB VRAM
GPU_TYPE = "A6000" # Good performance, 48GB VRAM
GPU_TYPE = "V100"  # Moderate, needs 4-bit, 32GB VRAM
GPU_TYPE = "T4"    # Budget option, needs 4-bit, 16GB VRAM
```

### Common Adjustments
```python
# Test with small sample
SAMPLE_SIZE = 10  # Process 10 companies

# Process everything
SAMPLE_SIZE = None

# Speed up processing
USE_PREPROCESSING = True  # 30-50% faster

# Reduce memory usage
BATCH_SIZE = 8  # Lower value
MAX_CHUNK_TOKENS = 4000  # Smaller chunks
USE_4BIT = True  # Enable quantization

# Increase speed (if memory allows)
BATCH_SIZE = 20  # Higher value
MAX_CHUNK_TOKENS = 10000  # Larger chunks
```

## File Locations

### Input Files
```
data/
  2013.zip → text_us_2013.pkl
  2014.zip → text_us_2014.pkl
  2015.zip → text_us_2015.pkl
  ...

./portfolio_universes.parquet
./training_universes.parquet
```

### Output Files
```
./sentiment_scores_portfolio.parquet
./sentiment_scores_training.parquet
./final_sentiment_scores.parquet
./processing_errors_portfolio.csv
./processing_errors_training.csv
```

### Temporary Files
```
./temp_sentiment_scores_portfolio.csv
./temp_sentiment_scores_training.csv
```

## Output Columns

### Standard Columns
- `year` or `month_key`: Time identifier
- `gvkey`: Company identifier
- `sentiment_score`: -1 to +1 sentiment score
- `prob_p`: Positive probability (0-1)
- `prob_n`: Negative probability (0-1)
- `prob_z`: Neutral probability (0-1)
- `filing_date`: Date of filing used
- `filing_type`: "10K" or "10Q"
- `num_chunks`: Number of text chunks processed
- `status`: Processing status

### Status Codes
- `success`: Processed successfully
- `no_filing_found`: No 10K/10Q in time window
- `empty_filing`: Filing has no text
- `no_gvkey`: Company ID missing
- `error`: Processing error

## Typical Workflow

### First Time Setup
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure
# Edit core/config.py:
#   - Set ROOT_SEC_DATA_FOLDER_PATH
#   - Set GPU_TYPE
#   - Set HF_TOKEN

# 3. Verify setup
python run_check_setup.py

# 4. Test speed
python run_test_speed.py

# 5. Test with sample
# Edit core/config.py: SAMPLE_SIZE = 10
python run_process_portfolio_universe.py

# 6. Run full processing
# Edit core/config.py: SAMPLE_SIZE = None
python run_process_portfolio_universe.py
```

### Daily Usage
```bash
# Quick test
python run_test_speed.py

# Process data
python run_process_portfolio_universe.py

# View results
python run_view_parquet.py sentiment_scores_portfolio.parquet
```

## Monitoring

### Check GPU Usage
```bash
# Watch GPU continuously
watch -n 1 nvidia-smi

# Check current usage
nvidia-smi
```

### Check Progress
```bash
# Watch output file size
watch -n 10 "ls -lh sentiment_scores_portfolio.parquet"

# Count processed rows
watch -n 10 "wc -l temp_sentiment_scores_portfolio.csv"
```

### Check Errors
```bash
# View error log
cat processing_errors_portfolio.csv

# Count errors
wc -l processing_errors_portfolio.csv
```

## Performance Metrics

### Expected Processing Time

**Portfolio Universe (5,500 companies):**
- H100: ~1 hour
- A100: ~2-3 hours
- A6000: ~4-6 hours
- V100: ~8-12 hours
- T4: ~24-36 hours

**Training Universe (244,000 rows):**
- H100: ~10-15 hours
- A100: ~24-36 hours
- A6000: ~48-72 hours

### Expected Memory Usage

**GPU Memory:**
- H100/A100: 70-75GB peak
- A6000: 40-45GB peak
- V100: 25-28GB peak (with 4-bit)
- T4: 12-14GB peak (with 4-bit)

**System RAM:**
- Minimum: 16GB
- Recommended: 32GB
- Heavy use: 64GB

## Sentiment Score Interpretation

### Score Ranges
- `> +0.5`: Very positive (rare in financial filings)
- `+0.2 to +0.5`: Positive sentiment
- `-0.2 to +0.2`: Neutral or mixed
- `-0.5 to -0.2`: Negative sentiment
- `< -0.5`: Very negative (rare in financial filings)

### Typical Financial Filing Scores
- Strong quarter: +0.1 to +0.4
- Normal quarter: -0.1 to +0.1
- Weak quarter: -0.4 to -0.1
- Crisis period: < -0.5

## Common Issues - Quick Fixes

### Out of Memory
```python
# In core/config.py
BATCH_SIZE = 4  # Reduce
MAX_CHUNK_TOKENS = 4000  # Reduce
USE_4BIT = True  # Enable
```

### Too Slow
```python
# In core/config.py
BATCH_SIZE = 16  # Increase
USE_PREPROCESSING = True  # Enable
GPU_TYPE = "H100"  # Use fastest GPU
```

### Model Not Loading
```bash
# Set Hugging Face token
export HF_TOKEN="your_token_here"

# Or in core/config.py:
HF_TOKEN = "your_token_here"
```

### Data Not Found
```python
# In core/config.py
ROOT_SEC_DATA_FOLDER_PATH = "/correct/path/to/data"
```

## Testing Checklist

Before production run:
- [ ] Run `python run_check_setup.py` (passes)
- [ ] Run `python run_test_speed.py` (reasonable speed)
- [ ] Run `python run_test_sentiment_calculation.py` (accurate)
- [ ] Test with SAMPLE_SIZE = 10 (works correctly)
- [ ] Check output format (has expected columns)
- [ ] Verify GPU detected (CUDA available)
- [ ] Confirm data path correct (files found)
- [ ] Set SAMPLE_SIZE = None for full run

## Support Resources

### Documentation
- README.md - Overview and introduction
- SETUP.md - Installation and setup
- CONFIGURATION.md - All configuration options
- USAGE.md - How to use the pipeline
- ARCHITECTURE.md - Code structure and design
- TROUBLESHOOTING.md - Common problems and solutions
- QUICK_REFERENCE.md - This file

### Getting Help
1. Check TROUBLESHOOTING.md first
2. Review CONFIGURATION.md for settings
3. Run diagnostic tests
4. Check error logs
5. Review console output

## Tips and Best Practices

1. **Always test first**: Use SAMPLE_SIZE before full runs
2. **Monitor resources**: Watch GPU/CPU usage while running
3. **Save frequently**: Use smaller SAVE_EVERY for long runs
4. **Keep backups**: Don't delete temp files until verified
5. **Check results**: Review output after small samples
6. **Use auto-config**: Let GPU_TYPE set optimal settings
7. **Enable preprocessing**: 30-50% speed improvement
8. **Start conservative**: Begin with lower BATCH_SIZE
9. **Scale up gradually**: Increase settings as you verify stability
10. **Document changes**: Note what works for your setup

