# -*- coding: utf-8 -*-
"""
Copy-paste these cells into a Lightning.ai notebook for quick setup
"""

# ============================================================================
# CELL 1: Install dependencies
# ============================================================================
"""
!pip install transformers>=4.35.0 accelerate>=0.24.0 bitsandbytes>=0.41.0
!pip install pandas tqdm sentencepiece protobuf pyarrow gdown
"""

# ============================================================================
# CELL 2: Check GPU
# ============================================================================
"""
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
"""

# ============================================================================
# CELL 3: Download data from Google Drive (Option A: Single file)
# ============================================================================
"""
import gdown
import os

os.makedirs('./data', exist_ok=True)

# Replace FILE_ID with your actual Google Drive file ID
# Get it from: https://drive.google.com/file/d/FILE_ID/view
FILE_ID = "YOUR_FILE_ID_HERE"
year = "2005"  # Change as needed

url = f"https://drive.google.com/uc?id={FILE_ID}"
output = f"./data/{year}.zip"

gdown.download(url, output, quiet=False)
print(f" Downloaded {year}.zip")
"""

# ============================================================================
# CELL 3 (Alternative): Download entire folder from Google Drive
# ============================================================================
"""
import gdown
import os

# Replace FOLDER_ID with your actual Google Drive folder ID
# Get it from: https://drive.google.com/drive/folders/FOLDER_ID
FOLDER_ID = "YOUR_FOLDER_ID_HERE"

url = f"https://drive.google.com/drive/folders/{FOLDER_ID}"
gdown.download_folder(url, output="./data", quiet=False, use_cookies=False)
print(" Downloaded all files")
"""

# ============================================================================
# CELL 4: Verify data
# ============================================================================
"""
import os
import zipfile

data_path = "./data"
zip_files = [f for f in os.listdir(data_path) if f.endswith('.zip')]

print(f"Found {len(zip_files)} zip files:")
for zf in sorted(zip_files):
    zip_path = os.path.join(data_path, zf)
    size_mb = os.path.getsize(zip_path) / (1024**2)
    print(f"  • {zf} ({size_mb:.1f} MB)")
    
    # Check contents
    with zipfile.ZipFile(zip_path, 'r') as z:
        print(f"    Contents: {z.namelist()[:3]}")
"""

# ============================================================================
# CELL 5: Load model and run test
# ============================================================================
"""
# Import modules
from model import load_model_and_tokenizer
from sentiment_analyzer import SentimentAnalyzer
from data_loader import load_sec_data

# Load model
print("Loading model...")
model, tokenizer, token_ids = load_model_and_tokenizer()

# Create analyzer
analyzer = SentimentAnalyzer(model, tokenizer, token_ids)
print(" Model loaded and analyzer ready!")

# Load sample data
print("\\nLoading data...")
sec_df = load_sec_data(year=2005, sample_size=5)  # Test with 5 rows
print(f"Loaded {len(sec_df)} rows")
"""

# ============================================================================
# CELL 6: Test sentiment analysis on one document
# ============================================================================
"""
# Test on first document
row = sec_df.iloc[0]
rf_text = str(row['rf']) if pd.notna(row['rf']) else ""
mgmt_text = str(row['mgmt']) if pd.notna(row['mgmt']) else ""

print("Processing test document...")
prob_p, prob_n, prob_z, num_chunks = analyzer.process_document(rf_text, mgmt_text)

sentiment_score = prob_p - prob_n

print(f"\\nResults:")
print(f"  Positive prob: {prob_p:.3f}")
print(f"  Negative prob: {prob_n:.3f}")
print(f"  Neutral prob:  {prob_z:.3f}")
print(f"  Sentiment score: {sentiment_score:.3f}")
print(f"  Chunks processed: {num_chunks}")
"""

# ============================================================================
# CELL 7: Run full pipeline
# ============================================================================
"""
# Option 1: Use the main script
!python main.py

# Option 2: Run in notebook
from main import process_all_documents, save_results

sec_df = load_sec_data(year=2005, sample_size=None)  # All rows
results, errors = process_all_documents(sec_df, analyzer)
save_results(results, errors)
"""

# ============================================================================
# CELL 8: View results
# ============================================================================
"""
import pandas as pd

# Load results
results_df = pd.read_csv("sentiment_scores.csv")

print(f"Total documents processed: {len(results_df)}")
print("\\nFirst 10 results:")
print(results_df.head(10))

print("\\nSentiment score statistics:")
print(results_df['sentiment_score'].describe())

# Plot distribution
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.hist(results_df['sentiment_score'], bins=50, edgecolor='black')
plt.xlabel('Sentiment Score')
plt.ylabel('Frequency')
plt.title('Distribution of Sentiment Scores')
plt.grid(alpha=0.3)
plt.show()
"""
