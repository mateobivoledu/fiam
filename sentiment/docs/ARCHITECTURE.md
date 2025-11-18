# Architecture Documentation

## Overview

This document explains the design and structure of the sentiment analysis pipeline, including how different components work together and key design decisions.

## System Architecture

```
Input Data (SEC Filings)
         |
         v
Data Loader (data_loader.py)
         |
         v
Text Preprocessor (text_preprocessor.py)
         |
         v
Model Loader (model.py)
         |
         v
Sentiment Analyzer (sentiment_analyzer.py)
         |
         v
Processing Scripts (process_*.py)
         |
         v
Output (Parquet files with sentiment scores)
```

## Directory Structure

```
sentiment/
├── core/                      # Core functionality
│   ├── config.py             # Configuration settings
│   ├── model.py              # Model loading and initialization
│   ├── data_loader.py        # Data loading utilities
│   ├── sentiment_analyzer.py # Main sentiment analysis logic
│   ├── sentiment_analyzer_v2.py  # Improved prompt version
│   └── text_preprocessor.py  # Text cleaning and preprocessing
│
├── scripts/                   # Main processing scripts
│   ├── main.py               # Process single year
│   ├── process_portfolio_universe.py  # Process portfolio data
│   ├── process_training_universe.py   # Process training data
│   └── finalize_output.py    # Clean and finalize results
│
├── setup/                     # Setup utilities
│   ├── check_data_setup.py   # Verify data files
│   ├── download_from_gdrive.py  # Download data
│   └── lightning_quick_start.py  # Cloud setup helper
│
├── tests/                     # Test scripts
│   ├── test_speed.py         # Performance testing
│   ├── test_sentiment_calculation.py  # Accuracy testing
│   ├── test_preprocessing.py # Preprocessing verification
│   └── test_training_universe.py  # Data loading tests
│
├── utils/                     # Utility functions
│   └── view_parquet.py       # View parquet files
│
├── run_*.py                   # Convenience runners
└── requirements.txt           # Python dependencies
```

## Core Components

### 1. Configuration (core/config.py)

**Purpose**: Centralized configuration for all pipeline settings

**Key Responsibilities:**
- Define data paths and file locations
- Configure GPU-specific optimizations
- Set model parameters
- Define processing parameters
- Manage memory allocation

**Design Pattern**: Configuration file with GPU profiles

**Why this design:**
- Single source of truth for all settings
- Easy to adjust for different hardware
- Auto-optimization based on GPU type
- No code changes needed for different environments

### 2. Model Loader (core/model.py)

**Purpose**: Load and initialize the language model

**Key Functions:**
- `load_model_and_tokenizer()`: Main loading function
- `check_gpu()`: GPU detection and verification

**Key Responsibilities:**
- Download model from Hugging Face
- Apply quantization if needed
- Configure attention mechanism
- Set up token IDs for p/n/z classification
- Optimize model for inference

**Design Decisions:**

**Quantization Support:**
- 4-bit quantization for GPUs with limited VRAM
- Full precision (bfloat16) for modern GPUs
- Trade-off: memory vs speed vs accuracy

**Attention Implementation:**
- Flash Attention 2 for A100/H100 (faster, less memory)
- Standard SDPA for older GPUs
- Automatic selection based on GPU capability

**Device Mapping:**
- Automatic device placement
- CPU offloading for large models
- Configurable memory limits per device

### 3. Data Loader (core/data_loader.py)

**Purpose**: Load SEC filing data from compressed archives

**Key Functions:**
- `load_sec_data()`: Load a specific year
- `load_sec_data_multiple_years()`: Load multiple years efficiently

**Design Decisions:**

**Lazy Loading:**
- Data loaded from ZIP files on demand
- Reduces memory footprint
- Faster startup time

**Caching:**
- Filings cached by gvkey + date + type
- Reduces redundant processing
- Significant speedup for training universe

**Parallel Loading:**
- Multiple years loaded concurrently
- ThreadPoolExecutor for I/O parallelism
- Speeds up initial data loading

### 4. Text Preprocessor (core/text_preprocessor.py)

**Purpose**: Clean and optimize text before analysis

**Key Features:**
- Remove filler words (very, really, etc.)
- Remove boilerplate phrases
- Filter short/meaningless words
- Preserve important financial terms

**Design Decisions:**

**Why Preprocess:**
- 30-50% faster processing
- Focuses model on meaningful content
- Reduces token count

**What's Preserved:**
- Numbers and financial metrics
- Technical financial terms
- Sentiment-bearing words
- Company and product names

**What's Removed:**
- Common filler words
- Boilerplate legal text
- Repeated phrases
- Administrative content

**Configurable:**
- Can be disabled if needed
- Preserves original meaning
- Tested to not harm accuracy

### 5. Sentiment Analyzer (core/sentiment_analyzer.py)

**Purpose**: Core sentiment analysis engine

**Key Methods:**
- `process_document()`: Main entry point
- `chunk_text()`: Split long documents
- `get_sentiment_logprobs()`: Analyze single chunk
- `process_chunks_batch()`: Batch processing

**Design Decisions:**

**Chunking Strategy:**
```
Original Document (100K tokens)
         |
         v
Chunk 1: tokens 0-4800
Chunk 2: tokens 4780-9580 (20 token overlap)
Chunk 3: tokens 9560-14360
...
         |
         v
Process each chunk through model
         |
         v
Average probabilities across chunks
         |
         v
Final sentiment score
```

**Why Overlap:**
- Prevents losing context at boundaries
- 20 tokens = ~15 words typically enough
- Minimal redundancy, maximum context

**Batch Processing:**
- Multiple chunks processed simultaneously
- Configurable batch size
- Automatic fallback on OOM
- GPU memory management

**Prompt Design:**
```
Analyze the sentiment of the following financial filing excerpt.
Respond with ONLY ONE letter:
- 'p' for positive sentiment
- 'n' for negative sentiment
- 'z' for neutral sentiment

Filing text:
[chunk of text here]

Sentiment:
```

**Why this prompt:**
- Clear, unambiguous instruction
- Forces single-letter response
- Enables logit extraction
- Works with financial models

**Score Calculation:**
```python
# Extract probabilities for p, n, z tokens
probs = softmax([logit_p, logit_n, logit_z])

# Calculate sentiment score
sentiment_score = prob_p - prob_n

# Range: -1 (very negative) to +1 (very positive)
```

### 6. Processing Scripts

**Portfolio Universe (process_portfolio_universe.py)**

**Purpose**: Generate sentiment for annual portfolio baskets

**Workflow:**
1. Load portfolio universe (year, gvkey)
2. For each company-year:
   - Find most recent 10K/10Q filing
   - Calculate sentiment
   - Cache result
3. Save results with metadata

**Key Features:**
- No lookback limit (uses most recent filing)
- Efficient caching (same filing used multiple times)
- Parallel data loading
- Automatic resume capability

**Training Universe (process_training_universe.py)**

**Purpose**: Generate sentiment for ML training data

**Workflow:**
1. Load training universe (month_key, gvkey)
2. For each company-month:
   - Find most recent filing (up to current month)
   - Calculate sentiment
   - Cache result
3. Save results with filing metadata

**Key Differences from Portfolio:**
- Uses month_key instead of year
- Uses only filings up to that month (no future data)
- Much larger dataset (244K rows vs 5.5K)

## Key Design Patterns

### 1. Configuration-Driven Design

All behavior controlled through config.py:
- No hard-coded values in processing code
- Easy to adjust for different scenarios
- GPU-specific auto-optimization

### 2. Lazy Loading and Caching

**Lazy Loading:**
- Data loaded only when needed
- ZIP files opened on-demand
- Models loaded once and reused

**Caching Strategy:**
```python
cache_key = f"{gvkey}_{filing_date}_{filing_type}"
if cache_key in cache:
    return cache[cache_key]
else:
    result = process_filing()
    cache[cache_key] = result
    return result
```

**Benefits:**
- Same filing processed once
- 90-95% cache hit rate typical
- 10-20x speedup on training universe

### 3. Graceful Degradation

**OOM Handling:**
```python
try:
    results = process_batch(large_batch)
except OutOfMemoryError:
    # Fall back to processing one at a time
    results = [process_single(item) for item in large_batch]
```

**Missing Data Handling:**
- Returns status code instead of crashing
- Logs errors for review
- Continues processing remaining data

### 4. Checkpoint and Resume

**Checkpoint Strategy:**
- Save results every N rows
- Temporary file with all columns
- Can resume from interruption

**Resume Logic:**
```python
if temp_file_exists:
    processed_rows = load_temp_file()
    remaining_rows = all_rows - processed_rows
    process(remaining_rows)
else:
    process(all_rows)
```

## Memory Management

### GPU Memory Optimization

**Model Loading:**
- Quantization reduces memory by 75% (16GB → 4GB)
- Device mapping spreads across GPU/CPU
- Flash Attention reduces activation memory

**During Processing:**
- Batch size limits concurrent chunks
- Aggressive cache clearing after each batch
- Manual garbage collection

**Memory Budget (H100 example):**
```
Total: 80 GB
Model: 16 GB (bfloat16)
Overhead: 2 GB (system)
Available: 62 GB

Per chunk activations: ~2.5 GB
Batch of 20: 50 GB
Safety margin: 12 GB
```

### CPU Memory Management

**Data Loading:**
- Streaming from ZIP files
- Not loading entire year into memory
- Processing row by row

**Results Storage:**
- Temporary storage in list
- Periodic save to disk
- Clear old results after save

## Performance Optimizations

### 1. Text Preprocessing
- **Impact**: 30-50% speedup
- **Cost**: Minimal accuracy loss
- **Method**: Remove filler words and boilerplate

### 2. Batch Processing
- **Impact**: 3-5x speedup vs single-chunk
- **Cost**: More GPU memory required
- **Method**: Process multiple chunks in parallel

### 3. Flash Attention 2
- **Impact**: 2-3x faster attention
- **Cost**: Requires specific GPUs (A100/H100)
- **Method**: More efficient attention implementation

### 4. Caching
- **Impact**: 10-20x speedup on training universe
- **Cost**: Some memory overhead
- **Method**: Store and reuse processed filings

### 5. Parallel Data Loading
- **Impact**: 2-3x faster initial load
- **Cost**: More CPU/disk usage
- **Method**: ThreadPoolExecutor for I/O

## Error Handling

### Three-Level Error Strategy

**Level 1: Validation Errors (Fail Fast)**
- Invalid configuration
- Missing data files
- GPU not available
- Action: Exit with clear error message

**Level 2: Processing Errors (Log and Continue)**
- Missing filing for a company
- Empty filing text
- Model inference timeout
- Action: Log error, mark status, continue

**Level 3: Critical Errors (Graceful Shutdown)**
- Out of disk space
- GPU driver crash
- Unrecoverable CUDA error
- Action: Save progress, exit cleanly

### Error Logging

All errors logged to `processing_errors_[type].csv`:
```
gvkey, year/month_key, error_type, error_message, timestamp
```

Allows post-processing review and re-processing of failures.

## Testing Strategy

### Unit Tests
- Individual component testing
- Mock data for fast execution
- Verify core logic correctness

### Integration Tests
- End-to-end processing on small sample
- Verify data flow through pipeline
- Check output format and content

### Performance Tests
- Benchmark on sample data
- Estimate full processing time
- Identify bottlenecks

### Validation Tests
- Verify sentiment scores are reasonable
- Check model is responding correctly
- Test on known positive/negative examples

## Scalability Considerations

### Current Scale
- Portfolio: 5,500 companies
- Training: 244,000 company-months
- Processing: 1-15 hours depending on GPU

### Scaling Strategies

**Horizontal Scaling:**
- Split data by company ranges
- Run multiple instances in parallel
- Combine results afterwards

**Vertical Scaling:**
- Use faster GPUs (H100 vs A100)
- Increase batch size
- Enable all optimizations

**Data Scaling:**
- Current design handles millions of rows
- Bottleneck is GPU processing, not data I/O
- Can process arbitrary time ranges

## Future Enhancements

### Potential Improvements

1. **Multi-GPU Support**: Distribute batches across GPUs
2. **Dynamic Batching**: Adjust batch size based on chunk length
3. **Model Caching**: Keep multiple models in memory
4. **Async Processing**: Overlap I/O and computation
5. **Compression**: Reduce output file sizes
6. **Streaming Output**: Write results as processed

### Maintenance Considerations

- Keep dependencies updated
- Monitor for new model versions
- Test on new GPU architectures
- Benchmark against new optimization techniques

## Summary

The sentiment analysis pipeline is designed for:
- **Reliability**: Graceful error handling, checkpoint/resume
- **Performance**: Multiple optimization layers, GPU-specific tuning
- **Maintainability**: Clear structure, configuration-driven
- **Scalability**: Handles large datasets efficiently
- **Usability**: Simple to run, easy to configure

The architecture balances complexity with usability, providing powerful features while remaining accessible to users.

