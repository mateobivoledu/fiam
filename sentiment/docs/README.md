# SEC Filing Sentiment Analysis Pipeline

## Overview

This pipeline analyzes sentiment in SEC financial filings (10-K and 10-Q reports) using fine-tuned language models. It processes financial text and generates sentiment scores that indicate whether the content is positive, negative, or neutral.

## What This Does

The sentiment analysis pipeline:
- Reads SEC filing data from compressed archives
- Processes financial text using a large language model (Fin-LLaMA 3.1 8B)
- Generates sentiment scores ranging from -1 (very negative) to +1 (very positive)
- Handles large documents by splitting them into manageable chunks
- Supports both training universe and portfolio universe processing

## Key Features

- **GPU-Optimized**: Automatic configuration for different GPU types (H100, A100, T4, etc.)
- **Memory Efficient**: 4-bit quantization support for smaller GPUs
- **Fast Processing**: Text preprocessing removes filler words (30-50% speedup)
- **Batch Processing**: Processes multiple text chunks simultaneously
- **Resume Capability**: Can continue from interrupted runs
- **Flexible**: Works with different financial datasets and time periods

## Quick Start

1. **Setup**: Install dependencies and configure your environment
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure**: Edit `core/config.py` to set your GPU type and data path

3. **Run**: Process your financial data
   ```bash
   python run_process_portfolio_universe.py
   ```

## Output

The pipeline generates sentiment scores with:
- **sentiment_score**: Overall sentiment (positive probability - negative probability)
- **prob_p**: Probability of positive sentiment (0-1)
- **prob_n**: Probability of negative sentiment (0-1)
- **prob_z**: Probability of neutral sentiment (0-1)

## Documentation Structure

- **SETUP.md**: Detailed installation and setup instructions
- **CONFIGURATION.md**: Explanation of all configuration options
- **USAGE.md**: How to run the pipeline and interpret results
- **ARCHITECTURE.md**: Code structure and design decisions
- **TROUBLESHOOTING.md**: Solutions to common problems

## System Requirements

**Minimum:**
- Python 3.8+
- NVIDIA GPU with 16GB+ VRAM
- 32GB RAM
- 50GB disk space

**Recommended:**
- NVIDIA A100 or H100 GPU
- 64GB RAM
- 100GB disk space
- High-speed SSD storage

## Support

For issues or questions:
1. Check TROUBLESHOOTING.md for common problems
2. Review CONFIGURATION.md to ensure correct setup
3. Verify your data format matches expected structure

