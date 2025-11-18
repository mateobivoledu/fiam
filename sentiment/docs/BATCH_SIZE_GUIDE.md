# Batch Size Optimization Guide

## What Limits Batch Size?

Batch size is primarily limited by **GPU Memory (VRAM)**. Here's what consumes memory during inference:

## Memory Components

### 1. Model Weights (Fixed)
This is constant regardless of batch size.

**For us4/fin-llama3.1-8b (8 billion parameters):**
- **bfloat16**: 8B params × 2 bytes = **~16 GB**
- **8-bit**: 8B params × 1 byte = **~8 GB**
- **4-bit**: 8B params × 0.5 bytes = **~4 GB**

### 2. Activations (Scales with Batch Size)
Memory needed to store intermediate computations during forward pass.

**Formula:**
```
Activation Memory ≈ batch_size × sequence_length × hidden_dim × num_layers × dtype_size
```

**For LLaMA 3.1 8B:**
- Hidden dimension: 4096
- Number of layers: 32
- KV cache per token: ~2 KB

**Example with MAX_CHUNK_TOKENS = 8000:**
```
Per-sequence activations ≈ 8000 tokens × 4096 × 32 layers × 2 bytes ≈ 2 GB
```

**Batch scaling:**
- Batch 1: ~2 GB activations
- Batch 8: ~16 GB activations
- Batch 16: ~32 GB activations
- Batch 32: ~64 GB activations

### 3. Attention Mechanism
Memory for attention matrices scales quadratically with sequence length.

**Formula:**
```
Attention Memory = batch_size × num_heads × seq_length² × dtype_size
```

**For 8000 tokens:**
```
Attention per sequence ≈ 32 heads × 8000² × 2 bytes ≈ 4 GB
```

With FlashAttention (enabled in your config), this is reduced significantly (~75% less).

### 4. Temporary Buffers
Additional memory for gradients (not used in inference with `torch.no_grad()`), padding, etc.

Typically ~10-20% overhead.

## Total Memory Calculation

### For Your Setup (A100 80GB, bfloat16)

**Base Memory (always used):**
```
Model weights: 16 GB
System overhead: 2 GB

Base: 18 GB
```

**Per Batch Item (with 8000 tokens):**
```
Activations: ~2 GB
Attention: ~1 GB (with FlashAttention)
Padding overhead: ~0.5 GB

Per item: ~3.5 GB
```

**Total by Batch Size:**
```
Batch 1:  18 + (1 × 3.5)  = 21.5 GB (OK)
Batch 4:  18 + (4 × 3.5)  = 32 GB   (OK)
Batch 8:  18 + (8 × 3.5)  = 46 GB   (OK, current)
Batch 16: 18 + (16 × 3.5) = 74 GB   (OK, fits!)
Batch 20: 18 + (20 × 3.5) = 88 GB   (too close)
Batch 24: 18 + (24 × 3.5) = 102 GB  (OOM)
```

## Optimal Batch Size for A100 80GB

### Conservative (Recommended)
```python
BATCH_SIZE = 16  # ~74GB peak usage
```
- **Memory**: ~74/80 GB (93% utilization)
- **Safety margin**: 6 GB for OS/other processes
- **Speed**: ~2x faster than batch 8
- **Risk**: Very low

### Aggressive (Maximum)
```python
BATCH_SIZE = 18  # ~81GB peak usage
```
- **Memory**: ~81/80 GB (may spill or OOM occasionally)
- **Speed**: ~2.25x faster than batch 8
- **Risk**: Medium - may need to reduce if OOM occurs

### Safe (Current Default)
```python
BATCH_SIZE = 8  # ~46GB peak usage
```
- **Memory**: ~46/80 GB (58% utilization)
- **Safety margin**: 34 GB unused
- **Speed**: Baseline
- **Risk**: None

## Factors That Affect Maximum Batch Size

### 1. Sequence Length (MAX_CHUNK_TOKENS)
**Longer sequences = less batch size possible**

| MAX_CHUNK_TOKENS | Max Batch (A100 80GB) |
|------------------|----------------------|
| 4000 | ~32 |
| 6000 | ~24 |
| 8000 | ~16 (current) |
| 10000 | ~12 |
| 12000 | ~10 |

### 2. Model Precision (USE_4BIT)
**Lower precision = more room for batches**

| Precision | Model Size | Max Batch (8k tokens) |
|-----------|------------|----------------------|
| bfloat16 (current) | 16 GB | ~16 |
| 8-bit | 8 GB | ~24 |
| 4-bit | 4 GB | ~32 |

**But remember**: Lower precision may be slower on A100!

### 3. Attention Implementation
**FlashAttention saves significant memory**

| Implementation | Attention Memory | Max Batch |
|----------------|------------------|-----------|
| Standard | ~4 GB per sequence | ~10 |
| FlashAttention (current) | ~1 GB per sequence | ~16 |

### 4. Padding Strategy
Your pipeline uses **left padding** which is less memory-efficient than dynamic batching, but necessary for causal LMs.

With variable-length sequences, actual memory usage varies:
- Short text batch: Uses less memory
- Long text batch: Uses more memory

## Dynamic Batch Sizing

Your code already has OOM fallback (line 260 in sentiment_analyzer.py):
```python
except RuntimeError as e:
    if "out of memory" in str(e).lower():
        # Fallback to single-chunk processing
```

This means you can set batch size aggressively, and it will automatically fall back if needed!

## Practical Recommendations

### For Maximum Speed (Recommended for You)
```python
# core/config.py
BATCH_SIZE = 16
MAX_CHUNK_TOKENS = 8000
USE_4BIT = False
USE_FLASH_ATTENTION = True
```

### If You Hit OOM
**Option 1: Reduce batch size**
```python
BATCH_SIZE = 12
```

**Option 2: Reduce sequence length**
```python
MAX_CHUNK_TOKENS = 6000
BATCH_SIZE = 16  # Can now fit more batches
```

**Option 3: Enable quantization**
```python
USE_4BIT = True
BATCH_SIZE = 24  # Can fit more due to smaller model
```

### If You Want Maximum Throughput
**Strategy: Push until OOM, then reduce**

1. Set `BATCH_SIZE = 20`
2. Run test: `python run_process_portfolio_universe.py`
3. If OOM occurs, reduce by 2 and retry
4. Find sweet spot (usually 16-18 for your setup)

## Monitoring Memory Usage

### During Processing
Your pipeline shows GPU memory in model loading:
```
GPU Memory: 80.00 GB
```

### To Monitor in Real-Time
```python
import torch

# Check current usage
print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

### Add to Your Script
You could add this to `process_portfolio_universe.py` to monitor:
```python
if len(results) % 10 == 0:
    mem_used = torch.cuda.memory_allocated() / 1e9
    print(f"GPU Memory: {mem_used:.2f} GB")
```

## Quick Reference

**Your A100 80GB with 8k tokens:**
```
BATCH_SIZE = 8   → Safe (46 GB)
BATCH_SIZE = 12  → Good (60 GB)
BATCH_SIZE = 16  → Optimal (74 GB) [RECOMMENDED]
BATCH_SIZE = 20  → Risky (88 GB)
BATCH_SIZE = 24  → OOM (102 GB)
```

**Formula to calculate max batch:**
```
Max Batch ≈ (GPU_Memory - Model_Size - 10GB_buffer) / (3.5 GB per sequence)
Max Batch ≈ (80 - 16 - 10) / 3.5 ≈ 15-16
```

## Summary

**Batch size is limited by:**
1. **GPU VRAM** (main constraint) - You have 80GB
2. **Sequence length** - You use 8000 tokens
3. **Model size** - Fin-LLaMA 3.1 is 16GB in bfloat16
4. **Attention memory** - Reduced with FlashAttention

**For your A100 80GB:**
- Current (batch 8): **Underutilizing** (only 58% of VRAM)
- Recommended (batch 16): **Optimal** (93% of VRAM, ~2x faster)
- Maximum (batch 18-20): **Risky** (may OOM occasionally)

**Next step:** Increase to `BATCH_SIZE = 16` for free 2x speedup!


