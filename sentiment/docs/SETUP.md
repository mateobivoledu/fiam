# Setup Guide

## Prerequisites

### System Requirements
- **Operating System**: Linux, macOS, or Windows with WSL
- **Python**: Version 3.8 or higher
- **GPU**: NVIDIA GPU with CUDA support (16GB+ VRAM recommended)
- **RAM**: 32GB minimum, 64GB recommended
- **Storage**: 50GB minimum free space

### Software Requirements
- CUDA Toolkit (11.8 or later)
- cuDNN
- Python pip package manager

## Installation Steps

### 1. Clone or Download the Project
```bash
cd fiam/ASSET-MANAGEMENT-HACKATHON-2025/sentiment
```

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

**Required packages include:**
- transformers (Hugging Face transformers library)
- torch (PyTorch with CUDA support)
- pandas (Data manipulation)
- numpy (Numerical operations)
- tqdm (Progress bars)
- bitsandbytes (Quantization support)

### 3. Get Hugging Face Token

The pipeline uses models from Hugging Face that require authentication:

1. Go to https://huggingface.co/settings/tokens
2. Create a new token (read access is sufficient)
3. Set the token as an environment variable:
   ```bash
   export HF_TOKEN="your_token_here"
   ```
   Or add it directly to `core/config.py`

### 4. Download Data

Your SEC filing data should be organized as:
```
data/
  2013.zip (contains text_us_2013.pkl)
  2014.zip (contains text_us_2014.pkl)
  2015.zip (contains text_us_2015.pkl)
  ...
```

Each pickle file should contain a DataFrame with columns:
- `date`: Filing date (YYYYMMDD format)
- `gvkey`: Company identifier
- `file_type`: Filing type (10K or 10Q)
- `rf`: Risk factors text
- `mgmt`: Management discussion text

### 5. Configure the Pipeline

Edit `core/config.py`:

```python
# Set your data path
ROOT_SEC_DATA_FOLDER_PATH = "./data"

# Set your GPU type
GPU_TYPE = "A100"  # Options: "H100", "A100", "A6000", "V100", "T4"

# Set Hugging Face token (if not using environment variable)
HF_TOKEN = "your_token_here"
```

### 6. Test the Setup

Run the setup check:
```bash
python run_check_setup.py
```

This verifies:
- Python dependencies are installed
- GPU is available and detected
- Data files are accessible
- Configuration is valid

### 7. Run a Speed Test

Test processing speed on a small sample:
```bash
python run_test_speed.py
```

This helps estimate:
- Processing time for your full dataset
- Whether batch size needs adjustment
- If GPU memory is sufficient

## Cloud Setup (Lightning.ai / AWS / GCP)

### Lightning.ai Setup

1. Create a new Studio with GPU
2. Upload your data files
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Set environment variables in Studio settings
5. Run the pipeline

### AWS EC2 Setup

1. Launch a GPU instance (g4dn.xlarge or better)
2. Install CUDA and PyTorch:
   ```bash
   sudo apt update
   sudo apt install nvidia-driver-525
   pip install torch --index-url https://download.pytorch.org/whl/cu118
   ```
3. Transfer data using S3 or scp
4. Follow standard installation steps

### Google Cloud Setup

1. Create a Compute Engine instance with GPU
2. Install CUDA toolkit
3. Follow standard installation steps

## Verification

After setup, verify everything works:

```bash
# Check GPU detection
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Check data loading
python run_check_setup.py

# Test model loading (this may take a few minutes)
python run_test_sentiment_calculation.py
```

## Next Steps

After successful setup:
1. Read CONFIGURATION.md to understand all options
2. Read USAGE.md to learn how to run the pipeline
3. Start with a small sample (set SAMPLE_SIZE in config.py)
4. Process your full dataset

## Troubleshooting

**CUDA not available:**
- Ensure NVIDIA drivers are installed
- Verify PyTorch was installed with CUDA support
- Check CUDA version matches PyTorch version

**Out of memory errors:**
- Reduce BATCH_SIZE in config.py
- Enable 4-bit quantization (USE_4BIT = True)
- Reduce MAX_CHUNK_TOKENS

**Model download fails:**
- Verify HF_TOKEN is set correctly
- Check internet connection
- Ensure sufficient disk space

See TROUBLESHOOTING.md for more detailed solutions.

