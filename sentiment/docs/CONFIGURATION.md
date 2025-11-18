# Configuration Guide

## Overview

The sentiment analysis pipeline is configured through `core/config.py`. This file contains all settings for data paths, model selection, GPU optimization, and processing parameters.

## Core Settings

### Data Configuration

**ROOT_SEC_DATA_FOLDER_PATH**
- **Type**: String (file path)
- **Default**: `"./data"`
- **Description**: Path to the folder containing SEC data ZIP files
- **Example**: 
  ```python
  ROOT_SEC_DATA_FOLDER_PATH = "/path/to/sec/data"
  ```

**HF_TOKEN**
- **Type**: String (authentication token)
- **Default**: `None` (reads from environment variable)
- **Description**: Hugging Face authentication token for model downloads
- **Options**:
  - Set via environment variable: `export HF_TOKEN="your_token"`
  - Set directly in config: `HF_TOKEN = "your_token_here"`
- **Required**: Yes, for downloading Fin-LLaMA model

## GPU Configuration

### GPU_TYPE
- **Type**: String
- **Default**: `"H100"`
- **Options**: `"H100"`, `"A100"`, `"A6000"`, `"V100"`, `"T4"`
- **Description**: Automatically configures optimal settings for your GPU
- **Important**: Set this to match your actual GPU for best performance

### GPU Profiles

Each GPU type has optimized settings:

**H100 Profile** (3x faster than A100):
- Full precision (bfloat16)
- 10,000 token chunks
- Batch size of 20
- FlashAttention 2 enabled
- 70GB max GPU memory

**A100 Profile** (high performance):
- Full precision (bfloat16)
- 8,000 token chunks
- Batch size of 16
- FlashAttention 2 enabled
- 70GB max GPU memory

**A6000 Profile** (good performance):
- Full precision (bfloat16)
- 6,000 token chunks
- Batch size of 10
- FlashAttention enabled
- 42GB max GPU memory

**V100 Profile** (moderate performance):
- 4-bit quantization (required for 32GB VRAM)
- 4,000 token chunks
- Batch size of 6
- Standard attention
- 28GB max GPU memory

**T4 Profile** (budget option):
- 4-bit quantization (required for 16GB VRAM)
- 2,000 token chunks
- Batch size of 2
- Standard attention
- 14GB max GPU memory

## Model Configuration

### MODEL_NAME
- **Type**: String (Hugging Face model identifier)
- **Default**: `"us4/fin-llama3.1-8b"`
- **Description**: The language model used for sentiment analysis

**Recommended Options:**

1. **Fin-LLaMA 3.1 8B** (RECOMMENDED)
   - Model: `"us4/fin-llama3.1-8b"`
   - Best for: Financial sentiment analysis
   - Size: ~16GB (bfloat16)
   - Accuracy: High (fine-tuned on financial news)

2. **FinGPT Variants**
   - Model: `"AI4Finance/fingpt-sentiment_llama2-7b_lora"`
   - Good for: General financial sentiment
   - Size: ~14GB
   - Note: Requires LoRA adapters

3. **General LLMs** (fallback options)
   - `"mistralai/Mistral-7B-Instruct-v0.3"`
   - `"meta-llama/Llama-2-7b-chat-hf"`
   - Less accurate for financial text

## Processing Configuration

### USE_4BIT
- **Type**: Boolean
- **Auto-set by GPU_TYPE**: Don't change manually
- **Description**: Enables 4-bit quantization to reduce memory usage
- **Trade-offs**: 
  - Smaller memory footprint (4GB vs 16GB)
  - Faster on older GPUs
  - May reduce accuracy slightly

### MAX_CHUNK_TOKENS
- **Type**: Integer
- **Auto-set by GPU_TYPE**: Typically 4000-10000
- **Description**: Maximum tokens per text chunk
- **Impact**:
  - Larger = fewer chunks per document = faster
  - Smaller = more chunks = better for limited GPU memory

### BATCH_SIZE
- **Type**: Integer
- **Auto-set by GPU_TYPE**: Typically 2-20
- **Description**: Number of chunks processed simultaneously
- **Impact**:
  - Larger = faster processing
  - Too large = out of memory errors
  - Optimal value depends on GPU VRAM

### CHUNK_OVERLAP
- **Type**: Integer
- **Default**: `20`
- **Description**: Token overlap between consecutive chunks
- **Purpose**: Prevents losing context at chunk boundaries
- **Typical range**: 10-50 tokens

### USE_PREPROCESSING
- **Type**: Boolean
- **Default**: `True`
- **Description**: Enable text preprocessing (removes filler words)
- **Benefits**:
  - 30-50% faster processing
  - Reduces token count
  - Focuses on meaningful content
- **When to disable**: If you need exact original text

### USE_FLASH_ATTENTION
- **Type**: Boolean
- **Auto-set by GPU_TYPE**: True for newer GPUs
- **Description**: Enables Flash Attention 2 optimization
- **Requirements**: GPU must support Flash Attention (A100, H100)
- **Benefits**: Significantly faster and more memory efficient

### TORCH_COMPILE
- **Type**: Boolean
- **Default**: `False`
- **Description**: Enables PyTorch 2.0 graph compilation
- **Benefits**: 10-20% speedup after initial compilation
- **Drawbacks**: Slow first run, may cause issues on some systems

## Output Configuration

### SAMPLE_SIZE
- **Type**: Integer or None
- **Default**: `None`
- **Description**: Number of rows to process (None = all)
- **Usage**:
  - Set to 10-100 for testing
  - Set to None for production runs
- **Example**: `SAMPLE_SIZE = 100  # Test with first 100 companies`

### SAVE_EVERY
- **Type**: Integer
- **Auto-set by GPU_TYPE**: Typically 25-100
- **Description**: Save intermediate results every N rows
- **Purpose**: Allows resuming from interruptions
- **Trade-off**: More frequent = more I/O overhead

### OUTPUT_FILE
- **Type**: String
- **Default**: `"sentiment_scores.csv"`
- **Description**: Filename for final results

### TEMP_OUTPUT_FILE
- **Type**: String
- **Default**: `"temp_sentiment_scores.csv"`
- **Description**: Filename for intermediate checkpoints

### ERRORS_FILE
- **Type**: String
- **Default**: `"processing_errors.csv"`
- **Description**: Log file for processing errors

## Memory Configuration

### GPU_MAX_MEMORY
- **Type**: String
- **Auto-set by GPU_TYPE**: e.g., "70GB"
- **Description**: Maximum GPU memory to use
- **Note**: Leave some headroom for system processes

### CPU_MAX_MEMORY
- **Type**: String
- **Default**: `"32GB"`
- **Description**: Maximum CPU memory for offloading
- **Purpose**: Allows using system RAM when GPU is full

### OFFLOAD_FOLDER
- **Type**: String
- **Default**: `"./offload"`
- **Description**: Temporary folder for offloaded weights
- **Note**: Requires fast SSD for good performance

## Advanced Settings

### Environment Variables

The pipeline sets this automatically:
```python
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
```

This enables better GPU memory management.

## Configuration Examples

### Example 1: Production Setup (H100)
```python
GPU_TYPE = "H100"
SAMPLE_SIZE = None  # Process all data
USE_PREPROCESSING = True  # Fast processing
SAVE_EVERY = 100  # Less frequent saves
```

### Example 2: Testing Setup (T4)
```python
GPU_TYPE = "T4"
SAMPLE_SIZE = 50  # Test with 50 companies
USE_PREPROCESSING = True
SAVE_EVERY = 10  # Frequent saves for safety
```

### Example 3: Memory-Constrained Setup
```python
GPU_TYPE = "V100"
USE_4BIT = True  # Force quantization
MAX_CHUNK_TOKENS = 3000  # Smaller chunks
BATCH_SIZE = 4  # Smaller batches
```

## Validation

After changing configuration:
1. Run `python run_check_setup.py` to verify settings
2. Run `python run_test_speed.py` to check performance
3. Monitor GPU memory during initial run

## Best Practices

1. **Start Conservative**: Begin with smaller batch sizes and chunk sizes
2. **Monitor Memory**: Use `nvidia-smi` to watch GPU memory usage
3. **Test First**: Always test with SAMPLE_SIZE before full runs
4. **Save Often**: Use frequent SAVE_EVERY for long runs
5. **Match GPU**: Always set GPU_TYPE to match your hardware
6. **Enable Preprocessing**: Keep USE_PREPROCESSING = True for speed
7. **Use Auto-Config**: Let GPU profiles set optimal parameters

## Troubleshooting

**Out of Memory:**
- Reduce BATCH_SIZE
- Reduce MAX_CHUNK_TOKENS
- Enable USE_4BIT

**Too Slow:**
- Increase BATCH_SIZE (if memory allows)
- Increase MAX_CHUNK_TOKENS
- Enable USE_PREPROCESSING
- Upgrade to faster GPU

**Model Won't Load:**
- Check HF_TOKEN is valid
- Verify sufficient disk space
- Ensure MODEL_NAME is correct

See TROUBLESHOOTING.md for more detailed solutions.

