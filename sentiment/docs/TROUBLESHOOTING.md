# Troubleshooting Guide

## Common Issues and Solutions

This guide covers common problems you might encounter and how to solve them.

## Installation Issues

### CUDA Not Available

**Symptom:**
```
CUDA available: False
```

**Causes and Solutions:**

1. **NVIDIA drivers not installed**
   ```bash
   # Check if drivers are installed
   nvidia-smi
   
   # If not found, install drivers
   # Ubuntu/Debian:
   sudo apt update
   sudo apt install nvidia-driver-525
   
   # Reboot after installation
   sudo reboot
   ```

2. **PyTorch installed without CUDA support**
   ```bash
   # Uninstall current PyTorch
   pip uninstall torch
   
   # Install with CUDA support
   pip install torch --index-url https://download.pytorch.org/whl/cu118
   
   # Verify
   python -c "import torch; print(torch.cuda.is_available())"
   ```

3. **CUDA version mismatch**
   ```bash
   # Check CUDA version
   nvcc --version  # or: nvidia-smi
   
   # Install matching PyTorch version
   # For CUDA 11.8:
   pip install torch --index-url https://download.pytorch.org/whl/cu118
   # For CUDA 12.1:
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   ```

### Missing Dependencies

**Symptom:**
```
ModuleNotFoundError: No module named 'transformers'
```

**Solution:**
```bash
# Install all requirements
pip install -r requirements.txt

# If specific package missing:
pip install transformers
pip install bitsandbytes
pip install accelerate
```

### HuggingFace Token Issues

**Symptom:**
```
401 Client Error: Unauthorized for url
```

**Solution:**
```bash
# Set token as environment variable
export HF_TOKEN="hf_your_token_here"

# Or add to config.py:
# HF_TOKEN = "hf_your_token_here"

# Verify token works:
python -c "from huggingface_hub import login; login(token='your_token')"
```

## Memory Issues

### Out of Memory (OOM) Errors

**Symptom:**
```
RuntimeError: CUDA out of memory
```

**Solutions (in order of preference):**

1. **Reduce batch size**
   ```python
   # In core/config.py
   BATCH_SIZE = 8  # Reduce from current value
   ```

2. **Reduce chunk size**
   ```python
   # In core/config.py
   MAX_CHUNK_TOKENS = 4000  # Reduce from current value
   ```

3. **Enable 4-bit quantization**
   ```python
   # In core/config.py
   USE_4BIT = True
   ```

4. **Close other GPU applications**
   ```bash
   # Check what's using GPU
   nvidia-smi
   
   # Kill other processes if needed
   kill -9 <PID>
   ```

5. **Reduce GPU memory allocation**
   ```python
   # In core/config.py
   GPU_MAX_MEMORY = "60GB"  # Reduce from current value
   ```

### CPU Memory Issues

**Symptom:**
```
MemoryError: Unable to allocate array
```

**Solutions:**

1. **Increase system swap**
   ```bash
   # Create 32GB swap file
   sudo fallocate -l 32G /swapfile
   sudo chmod 600 /swapfile
   sudo mkswap /swapfile
   sudo swapon /swapfile
   ```

2. **Process data in smaller chunks**
   ```python
   # In core/config.py
   SAMPLE_SIZE = 1000  # Process 1000 rows at a time
   ```

3. **Clear cache more frequently**
   ```python
   # In core/config.py
   SAVE_EVERY = 10  # Save and clear more often
   ```

## Data Issues

### Data Files Not Found

**Symptom:**
```
FileNotFoundError: [Errno 2] No such file or directory: './data/2015.zip'
```

**Solutions:**

1. **Verify data path**
   ```python
   # In core/config.py
   ROOT_SEC_DATA_FOLDER_PATH = "/correct/path/to/data"
   ```

2. **Check data structure**
   ```bash
   ls -la ./data/
   # Should show: 2013.zip, 2014.zip, 2015.zip, etc.
   ```

3. **Verify ZIP contents**
   ```bash
   unzip -l ./data/2015.zip
   # Should contain: text_us_2015.pkl
   ```

### Wrong Data Format

**Symptom:**
```
KeyError: 'rf' or 'mgmt'
```

**Solution:**

Your data must have these columns:
- `date`: Filing date (YYYYMMDD or datetime)
- `gvkey`: Company identifier
- `file_type`: Filing type (10K or 10Q)
- `rf`: Risk factors text
- `mgmt`: Management discussion text

**Check your data:**
```python
import pandas as pd
import zipfile

with zipfile.ZipFile('./data/2015.zip') as zf:
    with zf.open('text_us_2015.pkl') as f:
        df = pd.read_pickle(f)
        print(df.columns)
        print(df.head())
```

### Empty or Missing Text

**Symptom:**
```
Many rows with status='empty_filing'
```

**Causes:**
- Filings genuinely have no text
- Wrong columns being read
- Text encoding issues

**Solutions:**

1. **Check data quality**
   ```python
   import pandas as pd
   df = pd.read_parquet('sentiment_scores_portfolio.parquet')
   print(df['status'].value_counts())
   ```

2. **Verify text columns**
   ```python
   # Check if text exists
   sample_filing = df.iloc[0]
   print(f"RF length: {len(sample_filing['rf'])}")
   print(f"MGMT length: {len(sample_filing['mgmt'])}")
   ```

## Model Issues

### Model Download Fails

**Symptom:**
```
OSError: Can't load tokenizer for 'us4/fin-llama3.1-8b'
```

**Solutions:**

1. **Check internet connection**
   ```bash
   ping huggingface.co
   ```

2. **Verify HF token**
   ```bash
   # Test token
   python -c "from huggingface_hub import login; login(token='your_token')"
   ```

3. **Download manually**
   ```bash
   # Download using HF CLI
   huggingface-cli download us4/fin-llama3.1-8b
   ```

4. **Use different model**
   ```python
   # In core/config.py
   MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
   ```

### Model Giving Poor Results

**Symptom:**
All sentiment scores near zero or all neutral

**Diagnosis:**
```bash
python run_test_sentiment_calculation.py
```

**Solutions:**

1. **Switch to V2 analyzer** (better prompts)
   ```python
   # In scripts/process_portfolio_universe.py
   from core.sentiment_analyzer_v2 import SentimentAnalyzerV2 as SentimentAnalyzer
   ```

2. **Try different model**
   ```python
   # In core/config.py
   MODEL_NAME = "AI4Finance/fingpt-sentiment_llama2-7b_lora"
   ```

3. **Check token IDs**
   Look at output from test script - if token IDs are wrong, the model won't work properly

4. **Disable preprocessing** (test if preprocessing hurts)
   ```python
   # In core/config.py
   USE_PREPROCESSING = False
   ```

## Performance Issues

### Processing Too Slow

**Symptom:**
Taking much longer than expected

**Solutions:**

1. **Increase batch size** (if memory allows)
   ```python
   # In core/config.py
   BATCH_SIZE = 16  # or higher
   ```

2. **Enable preprocessing**
   ```python
   # In core/config.py
   USE_PREPROCESSING = True  # 30-50% speedup
   ```

3. **Use faster GPU profile**
   ```python
   # In core/config.py
   GPU_TYPE = "H100"  # or your actual GPU
   ```

4. **Increase chunk size**
   ```python
   # In core/config.py
   MAX_CHUNK_TOKENS = 8000  # Fewer chunks per document
   ```

5. **Check GPU utilization**
   ```bash
   nvidia-smi -l 1
   # GPU util should be 90-100%
   # If low, increase batch size
   ```

### GPU Underutilized

**Symptom:**
```bash
nvidia-smi shows GPU at 30-40% utilization
```

**Solutions:**

1. **Increase batch size**
   ```python
   BATCH_SIZE = 20  # or higher if memory allows
   ```

2. **Check CPU bottleneck**
   ```bash
   # Monitor CPU usage
   htop
   # If CPU at 100%, preprocessing may be bottleneck
   ```

3. **Disable preprocessing** (if CPU bound)
   ```python
   USE_PREPROCESSING = False
   ```

## Runtime Issues

### Process Crashes

**Symptom:**
Process stops unexpectedly

**Check:**
1. **Review error log**
   ```bash
   cat processing_errors_portfolio.csv
   ```

2. **Check system logs**
   ```bash
   dmesg | tail -50  # Check for OOM killer
   journalctl -xe    # Check system errors
   ```

3. **Monitor resources**
   ```bash
   # Watch while running
   watch -n 1 'free -h && nvidia-smi'
   ```

**Solutions:**

1. **If killed by OOM**: Reduce memory usage (see OOM section)
2. **If CUDA error**: Restart GPU
   ```bash
   sudo nvidia-smi --gpu-reset
   ```
3. **If disk full**: Clear space or change output location

### Process Hangs

**Symptom:**
Process stops responding but doesn't crash

**Solutions:**

1. **Check if still processing**
   ```bash
   # Look for file size changes
   watch -n 5 "ls -lh temp_sentiment_scores_portfolio.csv"
   ```

2. **Check GPU is responsive**
   ```bash
   nvidia-smi
   # If error, GPU may be hung
   ```

3. **Set timeout** (add to code if needed)
   ```python
   import signal
   signal.alarm(300)  # 5 minute timeout per document
   ```

4. **Kill and restart**
   ```bash
   kill -9 <PID>
   # Process will resume from checkpoint
   ```

## Output Issues

### Results Look Wrong

**Symptom:**
Sentiment scores don't match expectations

**Diagnosis:**
```python
import pandas as pd
df = pd.read_parquet('sentiment_scores_portfolio.parquet')

# Check distribution
print(df['sentiment_score'].describe())
print(df['status'].value_counts())

# Look at examples
print(df.head(20))
```

**Solutions:**

1. **Verify successful processing**
   ```python
   successful = df[df['status'] == 'success']
   print(f"Success rate: {len(successful)/len(df):.1%}")
   ```

2. **Check for reasonable range**
   ```python
   # Most financial text should be -0.5 to +0.5
   print(f"Min: {df['sentiment_score'].min()}")
   print(f"Max: {df['sentiment_score'].max()}")
   print(f"Mean: {df['sentiment_score'].mean()}")
   ```

3. **Test on known examples**
   ```bash
   python run_test_sentiment_calculation.py
   ```

### Missing Output Columns

**Symptom:**
Expected columns not in output

**Solution:**

Use finalize script to get clean output:
```bash
python run_finalize_output.py
```

Or manually select columns:
```python
import pandas as pd
df = pd.read_parquet('sentiment_scores_portfolio.parquet')
clean = df[['year', 'gvkey', 'sentiment_score', 'filing_date', 'status']]
clean.to_parquet('clean_output.parquet')
```

## Configuration Issues

### Wrong GPU Profile Applied

**Symptom:**
Using settings for different GPU than you have

**Solution:**
```python
# In core/config.py, verify:
GPU_TYPE = "A100"  # Must match your actual GPU

# Check what was applied:
python -c "from core import config; print(config.GPU_TYPE)"
```

### Settings Not Taking Effect

**Symptom:**
Changed config.py but behavior unchanged

**Solutions:**

1. **Restart Python process** (config is loaded at import)

2. **Check you're editing right file**
   ```bash
   # Find all config.py files
   find . -name "config.py"
   
   # Make sure editing the one in sentiment/core/
   ```

3. **Verify no environment variables overriding**
   ```bash
   env | grep -i cuda
   env | grep -i torch
   ```

## Testing and Validation

### Tests Fail

**Symptom:**
Test scripts report failures

**Solutions:**

1. **Test sentiment calculation fails**
   - Model may not be working correctly
   - Try different model
   - Check token IDs in output

2. **Test speed fails**
   - May be memory issue
   - Reduce batch size
   - Try with smaller sample

3. **Test preprocessing fails**
   - Preprocessing module issue
   - Can disable with USE_PREPROCESSING = False

## Getting More Help

If issues persist:

1. **Enable verbose logging**
   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```

2. **Collect diagnostic information**
   ```bash
   python run_check_setup.py > diagnostics.txt 2>&1
   nvidia-smi >> diagnostics.txt
   pip list >> diagnostics.txt
   ```

3. **Check documentation**
   - CONFIGURATION.md for settings details
   - ARCHITECTURE.md for design understanding
   - USAGE.md for correct usage patterns

4. **Test with minimal example**
   ```python
   # In core/config.py
   SAMPLE_SIZE = 5
   GPU_TYPE = "T4"  # Conservative settings
   USE_4BIT = True
   BATCH_SIZE = 2
   ```

## Prevention Best Practices

To avoid issues:

1. **Start small**: Always test with SAMPLE_SIZE first
2. **Monitor resources**: Watch GPU/CPU/memory while running
3. **Save frequently**: Use smaller SAVE_EVERY values
4. **Validate output**: Check results after small samples
5. **Keep checkpoints**: Don't delete temp files until complete
6. **Document changes**: Note what config changes you make
7. **Test after changes**: Run test scripts after config changes
8. **Use auto-config**: Let GPU_TYPE set optimal parameters
9. **Check logs**: Review error logs regularly
10. **Backup data**: Keep copies of important results

