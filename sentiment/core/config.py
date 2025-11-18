# -*- coding: utf-8 -*-
"""
Configuration settings for sentiment analysis pipeline
"""
import os

# Path configuration - UPDATE THIS PATH TO YOUR DATA LOCATION
# For Lightning.ai or cloud servers:
ROOT_SEC_DATA_FOLDER_PATH = "./data"  # Data folder in project directory

# For local Windows development:
# ROOT_SEC_DATA_FOLDER_PATH = r"C:\Users\adibi\Downloads\sentementtest\data"

# Hugging Face Token - REQUIRED for downloading models
# Get your token from: https://huggingface.co/settings/tokens
HF_TOKEN = os.environ.get("HF_TOKEN", None)  # Set via environment variable
# Or set directly (not recommended for security):
# HF_TOKEN = "hf_your_token_here"

# ============================================================================
# GPU CONFIGURATION - Select your GPU type
# ============================================================================
GPU_TYPE = "H100"  # Options: "A100", "H100", "A6000", "V100", "T4"

# Model configuration
# OPTIONS:
# 1. Fin-LLaMA 3.1 (RECOMMENDED - Fine-tuned on financial news)
#    - "us4/fin-llama3.1-8b" (LLaMA 3.1 8B fine-tuned on financial data)
# 2. FinGPT (Financial-specific, recommended for sentiment analysis)
#    - "oliverwang15/FinGPT_v33_ChatGLM2_Sentiment_Instruction_LoRA_FT" (ChatGLM2-based)
#    - "AI4Finance/FinGPT-v3" (if available)
# 3. LLaMA2 FinGPT variants
#    - "AI4Finance/fingpt-sentiment_llama2-7b_lora" (LoRA fine-tuned)
#    - "AI4Finance/fingpt-sentiment_llama2-13b_lora" (larger, more accurate)
# 4. General models
#    - "mistralai/Mistral-7B-Instruct-v0.3"
#    - "meta-llama/Llama-2-7b-chat-hf"

MODEL_NAME = "us4/fin-llama3.1-8b"  # Fin-LLaMA 3.1 8B - fine-tuned on financial news

# ============================================================================
# GPU-SPECIFIC OPTIMIZATIONS (automatically configured based on GPU_TYPE)
# ============================================================================

# GPU Profiles: optimized settings for each GPU type
GPU_PROFILES = {
    "H100": {
        "USE_4BIT": False,          # H100 is faster with bfloat16
        "MAX_CHUNK_TOKENS": 10000,  # H100 can handle longer sequences
        "BATCH_SIZE": 20,            # Optimized for H100 80GB (~74GB peak usage)
        "GPU_MAX_MEMORY": "70GB",    # H100 80GB variant
        "USE_FLASH_ATTENTION": True, # FlashAttention 2 is optimized for H100
        "TORCH_COMPILE": False,      # Can enable for static batches
        "SAVE_EVERY": 100,           # Less frequent saves due to speed
        "DESCRIPTION": "H100 80GB - Maximum performance (~3x faster than A100)"
    },
    "A100": {
        "USE_4BIT": False,          # A100 is faster with bfloat16
        "MAX_CHUNK_TOKENS": 8000,   # Balanced for A100
        "BATCH_SIZE": 16,            # Optimal for A100 80GB
        "GPU_MAX_MEMORY": "70GB",    # A100 80GB variant
        "USE_FLASH_ATTENTION": True, # FlashAttention supported
        "TORCH_COMPILE": False,      # Disabled for dynamic batches
        "SAVE_EVERY": 50,
        "DESCRIPTION": "A100 80GB - High performance"
    },
    "A6000": {
        "USE_4BIT": False,          # 48GB, can use full precision
        "MAX_CHUNK_TOKENS": 6000,
        "BATCH_SIZE": 10,
        "GPU_MAX_MEMORY": "42GB",    # A6000 has 48GB
        "USE_FLASH_ATTENTION": True,
        "TORCH_COMPILE": False,
        "SAVE_EVERY": 50,
        "DESCRIPTION": "A6000 48GB - Good performance"
    },
    "V100": {
        "USE_4BIT": True,           # 32GB, need quantization
        "MAX_CHUNK_TOKENS": 4000,
        "BATCH_SIZE": 6,
        "GPU_MAX_MEMORY": "28GB",    # V100 has 32GB
        "USE_FLASH_ATTENTION": False, # V100 doesn't support FA2
        "TORCH_COMPILE": False,
        "SAVE_EVERY": 40,
        "DESCRIPTION": "V100 32GB - Moderate performance"
    },
    "T4": {
        "USE_4BIT": True,           # 16GB, must use quantization
        "MAX_CHUNK_TOKENS": 2000,
        "BATCH_SIZE": 2,
        "GPU_MAX_MEMORY": "14GB",    # T4 has 16GB
        "USE_FLASH_ATTENTION": False,
        "TORCH_COMPILE": False,
        "SAVE_EVERY": 25,
        "DESCRIPTION": "T4 16GB - Budget option"
    }
}

# Apply GPU-specific settings
if GPU_TYPE in GPU_PROFILES:
    profile = GPU_PROFILES[GPU_TYPE]
    USE_4BIT = profile["USE_4BIT"]
    MAX_CHUNK_TOKENS = profile["MAX_CHUNK_TOKENS"]
    BATCH_SIZE = profile["BATCH_SIZE"]
    GPU_MAX_MEMORY = profile["GPU_MAX_MEMORY"]
    USE_FLASH_ATTENTION = profile["USE_FLASH_ATTENTION"]
    TORCH_COMPILE = profile["TORCH_COMPILE"]
    SAVE_EVERY = profile["SAVE_EVERY"]
    print(f"GPU Profile: {profile['DESCRIPTION']}")
else:
    # Default to conservative settings
    USE_4BIT = True
    MAX_CHUNK_TOKENS = 4000
    BATCH_SIZE = 4
    GPU_MAX_MEMORY = "20GB"
    USE_FLASH_ATTENTION = False
    TORCH_COMPILE = False
    SAVE_EVERY = 40
    print(f"WARNING: Unknown GPU type '{GPU_TYPE}', using conservative defaults")

CHUNK_OVERLAP = 20  # Token overlap between chunks

# Text preprocessing (speeds up processing by 30-50%)
USE_PREPROCESSING = True  # Remove filler words and boilerplate
# Set to False to disable preprocessing and use original text

# Processing configuration
SAMPLE_SIZE = None  # Set to a number (e.g., 10) for testing, None for all rows
OUTPUT_FILE = "sentiment_scores.csv"
TEMP_OUTPUT_FILE = f"temp_{OUTPUT_FILE}"
ERRORS_FILE = "processing_errors.csv"

# Memory management
CPU_MAX_MEMORY = "32GB"  # Allow CPU offload if needed
OFFLOAD_FOLDER = "./offload"

# Environment variables for better memory management
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
