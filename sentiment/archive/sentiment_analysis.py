# ============================================================================
# CELL 1: Install Dependencies
# ============================================================================
"""
Run this cell first to install all required packages.
Copy and paste into a Colab cell.
"""

# !pip install -q transformers accelerate bitsandbytes torch pandas tqdm sentencepiece protobuf

# ============================================================================
# CELL 2: Import Libraries and Setup
# ============================================================================

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import zipfile
import numpy as np
from tqdm.auto import tqdm
import gc
import warnings
import os

warnings.filterwarnings('ignore')

# Set environment variable for better memory management
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Check GPU availability
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ============================================================================
# CELL 3: Configuration Parameters (OPTIMIZED)
# ============================================================================

# Path configuration - UPDATE THIS PATH
root_sec_data_folder_path = "/content"  # Update this to your path in Colab
sec_example_path = root_sec_data_folder_path + "/2022.zip"

# Model configuration - OPTIMIZED FOR MEMORY
MODEL_NAME = "microsoft/Phi-3-mini-128k-instruct"
USE_4BIT = True  # Set to True for T4 GPU optimization
MAX_CHUNK_TOKENS = 2048  # OPTIMIZED: Reduced from 8000 (4x less VRAM per inference)
CHUNK_OVERLAP = 128  # OPTIMIZED: Reduced from 500
BATCH_SIZE = 1  # Process 1 document at a time due to variable length

# Processing configuration
SAMPLE_SIZE = None  # Set to a number (e.g., 10) for testing, None for all rows
SAVE_EVERY = 50  # Save intermediate results every N rows
OUTPUT_FILE = "sentiment_scores.csv"

print("Configuration loaded successfully")
print(f"Memory optimizations: MAX_CHUNK_TOKENS={MAX_CHUNK_TOKENS}, CHUNK_OVERLAP={CHUNK_OVERLAP}")

# ============================================================================
# CELL 4: Load Data from ZIP
# ============================================================================

print("Loading data from ZIP file...")
with zipfile.ZipFile(sec_example_path, 'r') as zf:
    with zf.open('text_us_2022.pkl', 'r') as f:
        sec_df = pd.read_pickle(f)

print(f"Loaded {len(sec_df)} rows")
print("\nDataframe info:")
print(sec_df.head(2))
print(f"\nColumns: {sec_df.columns.tolist()}")

# Sample for testing if configured
if SAMPLE_SIZE is not None:
    sec_df = sec_df.head(SAMPLE_SIZE)
    print(f"\nUsing sample of {len(sec_df)} rows for testing")

# ============================================================================
# CELL 5: Load Model with Optimizations (SDPA + Offloading)
# ============================================================================

print(f"Loading model: {MODEL_NAME}")
print("This may take a few minutes...")

# Quantization config for 4-bit
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# OPTIMIZATION 3 & 4: Use SDPA attention + CPU/NVMe offloading
# Set max memory per device (leave room for activations)
max_memory = {
    0: "12GB",  # GPU 0 - leave 2GB headroom on T4
    "cpu": "16GB"  # Allow CPU offload
}

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory=max_memory,  # OPTIMIZATION 4: Enable memory limits with CPU offload
    offload_folder="./offload",  # OPTIMIZATION 4: NVMe offload for excess weights
    trust_remote_code=True,
    torch_dtype=torch.float16,
    attn_implementation="sdpa"  # OPTIMIZATION 3: Use SDPA (Scaled Dot Product Attention)
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

model.eval()
print(" Model loaded with SDPA attention and CPU offload!")
print(f"Model device map: {model.hf_device_map}")

# Get token IDs for p, n, z
token_p = tokenizer.encode('p', add_special_tokens=False)[0]
token_n = tokenizer.encode('n', add_special_tokens=False)[0]
token_z = tokenizer.encode('z', add_special_tokens=False)[0]

print(f"\nToken IDs - p: {token_p}, n: {token_n}, z: {token_z}")

# ============================================================================
# CELL 6: Define Chunking Function
# ============================================================================

def chunk_text(text, max_tokens=MAX_CHUNK_TOKENS, overlap=CHUNK_OVERLAP):
    """
    Split text into overlapping chunks based on token count.
    """
    # Tokenize the full text
    tokens = tokenizer.encode(text, add_special_tokens=False)
    
    chunks = []
    start = 0
    
    while start < len(tokens):
        # Get chunk
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        
        # Decode back to text
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)
        
        # Move start position with overlap
        if end >= len(tokens):
            break
        start = end - overlap
    
    return chunks

# Test chunking
test_text = "This is a test. " * 1000
test_chunks = chunk_text(test_text, max_tokens=100, overlap=20)
print(f"Test: Created {len(test_chunks)} chunks from test text")

# ============================================================================
# CELL 7: OPTIMIZED Sentiment Analysis (Direct Logits + Inference Mode)
# ============================================================================

@torch.inference_mode()  # OPTIMIZATION 3: Use inference_mode (less overhead than no_grad)
def get_sentiment_logprobs(text_chunk, max_retries=2):
    """
    OPTIMIZED: Get sentiment logprobs using direct model call instead of generate().
    This avoids beam search machinery, KV cache, and extra tensor allocations.
    """
    for attempt in range(max_retries + 1):
        try:
            # Create prompt
            prompt = f"""Analyze the sentiment of the following financial filing excerpt. 
Respond with ONLY ONE letter:
- 'p' for positive sentiment
- 'n' for negative sentiment
- 'z' for neutral sentiment

Filing text:
{text_chunk}

Sentiment:"""
            
            # OPTIMIZATION 1: Prepare input with strict truncation to MAX_CHUNK_TOKENS
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_CHUNK_TOKENS)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            # OPTIMIZATION 2: Direct model call instead of generate()
            # This gets next-token logits without generate() overhead
            outputs = model(**inputs)
            
            # Get logits for the last token position (next token prediction)
            logits = outputs.logits[0, -1, :]  # Shape: [vocab_size]
            
            # Get logits for our target tokens
            logit_p = logits[token_p].item()
            logit_n = logits[token_n].item()
            logit_z = logits[token_z].item()
            
            # Convert to probabilities using softmax over just these three tokens
            logits_pnz = torch.tensor([logit_p, logit_n, logit_z])
            probs_pnz = torch.softmax(logits_pnz, dim=0)
            
            prob_p = probs_pnz[0].item()
            prob_n = probs_pnz[1].item()
            prob_z = probs_pnz[2].item()
            
            # Clean up
            del inputs, outputs, logits, logits_pnz, probs_pnz
            
            return prob_p, prob_n, prob_z
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and attempt < max_retries:
                print(f"  WARNING: OOM on attempt {attempt + 1}/{max_retries + 1}, clearing cache and retrying...")
                
                # Aggressive memory cleanup
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                gc.collect()
                
                # Wait a moment for cleanup to complete
                import time
                time.sleep(0.5)
                
                continue  # Retry
            else:
                # Re-raise if not OOM or out of retries
                raise
    
    # Should not reach here, but just in case
    raise RuntimeError("Failed to process chunk after all retries")

# ============================================================================
# CELL 8: Define Document Processing Function with Memory Management
# ============================================================================

def process_document(rf_text, mgmt_text):
    """
    Process a full document by chunking and aggregating sentiment.
    Includes memory management to prevent OOM errors.
    """
    # Combine rf and mgmt sections
    full_text = f"Risk Factors:\n{rf_text}\n\nManagement Discussion:\n{mgmt_text}"
    
    # Chunk the document
    chunks = chunk_text(full_text, max_tokens=MAX_CHUNK_TOKENS, overlap=CHUNK_OVERLAP)
    
    # Process each chunk
    all_probs_p = []
    all_probs_n = []
    all_probs_z = []
    
    for i, chunk in enumerate(chunks):
        try:
            prob_p, prob_n, prob_z = get_sentiment_logprobs(chunk)
            all_probs_p.append(prob_p)
            all_probs_n.append(prob_n)
            all_probs_z.append(prob_z)
            
            # Clear GPU cache every 3 chunks to prevent memory buildup
            if i % 3 == 0 and i > 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  WARNING: Skipping chunk {i+1}/{len(chunks)} due to persistent OOM")
                # Aggressive cleanup before continuing
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                gc.collect()
            else:
                print(f"  Warning: Error processing chunk {i+1}/{len(chunks)}: {e}")
            continue
    
    # Aggregate probabilities (average across chunks)
    if len(all_probs_p) == 0:
        return 0.0, 0.0, 0.0, 0  # Failed to process any chunks
    
    avg_prob_p = np.mean(all_probs_p)
    avg_prob_n = np.mean(all_probs_n)
    avg_prob_z = np.mean(all_probs_z)
    
    # Final cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return avg_prob_p, avg_prob_n, avg_prob_z, len(chunks)

# ============================================================================
# CELL 9: Speed Test on 10 Rows
# ============================================================================

import time

print("Running speed test on 10 rows...")
print("="*70)

test_sample = sec_df.head(10)
test_results = []

for idx, row in test_sample.iterrows():
    start_time = time.time()
    
    try:
        # Extract fields
        date = row['date']
        file_type = row['file_type']
        gvkey = row['gvkey']
        rf_text = str(row['rf']) if pd.notna(row['rf']) else ""
        mgmt_text = str(row['mgmt']) if pd.notna(row['mgmt']) else ""
        
        # Skip if both fields are empty
        if not rf_text and not mgmt_text:
            print(f"Row {idx}: Skipped (empty)")
            continue
        
        # Get text length
        total_chars = len(rf_text) + len(mgmt_text)
        
        # Process document
        prob_p, prob_n, prob_z, num_chunks = process_document(rf_text, mgmt_text)
        
        # Calculate sentiment score
        sentiment_score = prob_p - prob_n
        
        # Calculate elapsed time
        elapsed_time = time.time() - start_time
        
        # Store result
        test_results.append({
            'row_idx': idx,
            'file_type': file_type,
            'num_chunks': num_chunks,
            'chars': total_chars,
            'time_seconds': elapsed_time,
            'sentiment_score': sentiment_score
        })
        
        print(f"Row {idx}: {file_type} | {num_chunks} chunks | {total_chars:,} chars | {elapsed_time:.2f}s | Score: {sentiment_score:.3f}")
        
    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f"Row {idx}: ERROR - {str(e)} ({elapsed_time:.2f}s)")

# Display summary statistics
print("\n" + "="*70)
print("SPEED TEST SUMMARY")
print("="*70)

if test_results:
    test_df = pd.DataFrame(test_results)
    
    print(f"\nSuccessfully processed: {len(test_df)} documents")
    print(f"Average time per document: {test_df['time_seconds'].mean():.2f} seconds")
    print(f"Median time per document: {test_df['time_seconds'].median():.2f} seconds")
    print(f"Min time: {test_df['time_seconds'].min():.2f}s | Max time: {test_df['time_seconds'].max():.2f}s")
    print(f"\nAverage chunks per document: {test_df['num_chunks'].mean():.1f}")
    print(f"Average characters per document: {test_df['chars'].mean():,.0f}")
    
    # Estimate total time
    total_docs = len(sec_df)
    avg_time = test_df['time_seconds'].mean()
    estimated_total_minutes = (total_docs * avg_time) / 60
    estimated_total_hours = estimated_total_minutes / 60
    
    print(f"\n PROJECTION FOR FULL DATASET:")
    print(f"Total documents: {total_docs}")
    print(f"Estimated time: {estimated_total_minutes:.1f} minutes ({estimated_total_hours:.2f} hours)")
    
    print(f"\n Optimizations Applied:")
    print(f"    Reduced chunk size to 2048 tokens (4x less VRAM)")
    print(f"    Direct logits call (no generate() overhead)")
    print(f"    SDPA attention + inference_mode")
    print(f"    CPU/NVMe offload enabled")
else:
    print("\nNo documents were successfully processed in the test.")

print("\n" + "="*70)
print("Proceed to next cell to process full dataset, or adjust configuration.")
print("="*70)

# ============================================================================
# CELL 10: Process All Documents
# ============================================================================

print("Starting document processing...")
print(f"Total documents to process: {len(sec_df)}")

results = []
errors = []

for idx, row in tqdm(sec_df.iterrows(), total=len(sec_df), desc="Processing filings"):
    try:
        # Extract fields
        date = row['date']
        file_type = row['file_type']
        gvkey = row['gvkey']
        rf_text = str(row['rf']) if pd.notna(row['rf']) else ""
        mgmt_text = str(row['mgmt']) if pd.notna(row['mgmt']) else ""
        
        # Skip if both fields are empty
        if not rf_text and not mgmt_text:
            print(f"Skipping row {idx}: Both rf and mgmt are empty")
            continue
        
        # Process document
        prob_p, prob_n, prob_z, num_chunks = process_document(rf_text, mgmt_text)
        
        # Calculate sentiment score: P(p) - P(n)
        sentiment_score = prob_p - prob_n
        
        # Store result
        results.append({
            'date': date,
            'file_type': file_type,
            'gvkey': gvkey,
            'sentiment_score': sentiment_score,
            'prob_p': prob_p,
            'prob_n': prob_n,
            'prob_z': prob_z,
            'num_chunks': num_chunks
        })
        
        # Save intermediate results
        if len(results) % SAVE_EVERY == 0:
            temp_df = pd.DataFrame(results)
            temp_df.to_csv(f"temp_{OUTPUT_FILE}", index=False)
            print(f"\nSaved {len(results)} results to temp file")
            
            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()
        
    except Exception as e:
        error_msg = f"Error processing row {idx}: {str(e)}"
        print(f"\n{error_msg}")
        errors.append({'idx': idx, 'error': str(e)})
        continue

print(f"\nProcessing complete!")
print(f"Successfully processed: {len(results)} documents")
print(f"Errors: {len(errors)} documents")

# ============================================================================
# CELL 11: Create Final Results DataFrame
# ============================================================================

# Create results dataframe
results_df = pd.DataFrame(results)

print("\nResults Summary:")
print(f"Total rows: {len(results_df)}")
print(f"\nFirst few rows:")
print(results_df.head(10))

print("\nSentiment Score Statistics:")
print(results_df['sentiment_score'].describe())

# Save final results
results_df.to_csv(OUTPUT_FILE, index=False)
print(f"\nFinal results saved to: {OUTPUT_FILE}")

# Also save errors if any
if errors:
    errors_df = pd.DataFrame(errors)
    errors_df.to_csv("processing_errors.csv", index=False)
    print(f"Error log saved to: processing_errors.csv")

# ============================================================================
# CELL 12: Visualize Results (Optional)
# ============================================================================

import matplotlib.pyplot as plt

# Distribution of sentiment scores
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.hist(results_df['sentiment_score'], bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('Sentiment Score (P(p) - P(n))')
plt.ylabel('Frequency')
plt.title('Distribution of Sentiment Scores')
plt.axvline(x=0, color='red', linestyle='--', label='Neutral')
plt.legend()

plt.subplot(1, 3, 2)
results_df.groupby('file_type')['sentiment_score'].mean().plot(kind='bar')
plt.xlabel('Filing Type')
plt.ylabel('Average Sentiment Score')
plt.title('Average Sentiment by Filing Type')
plt.xticks(rotation=0)

plt.subplot(1, 3, 3)
plt.scatter(results_df['prob_p'], results_df['prob_n'], alpha=0.5)
plt.xlabel('P(positive)')
plt.ylabel('P(negative)')
plt.title('Positive vs Negative Probabilities')
plt.plot([0, 1], [0, 1], 'r--', alpha=0.3)

plt.tight_layout()
plt.savefig('sentiment_analysis_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nVisualization saved to: sentiment_analysis_results.png")

# ============================================================================
# CELL 13: Export Final Dataset for Portfolio Module
# ============================================================================

# Create clean dataset with only required columns for portfolio module
portfolio_df = results_df[['date', 'file_type', 'gvkey', 'sentiment_score']].copy()

# Optional: Add binary sentiment classification
portfolio_df['sentiment_class'] = portfolio_df['sentiment_score'].apply(
    lambda x: 'positive' if x > 0.1 else ('negative' if x < -0.1 else 'neutral')
)

print("\nFinal Portfolio Dataset:")
print(portfolio_df.head())
print(f"\nShape: {portfolio_df.shape}")

# Save for portfolio module
portfolio_df.to_csv("portfolio_sentiment_scores.csv", index=False)
print("\nPortfolio-ready dataset saved to: portfolio_sentiment_scores.csv")

print("\n" + "="*70)
print("PROCESSING COMPLETE!")
print("="*70)
print(f"\nOutputs generated:")
print(f"1. {OUTPUT_FILE} - Full results with probabilities")
print(f"2. portfolio_sentiment_scores.csv - Clean dataset for portfolio module")
print(f"3. sentiment_analysis_results.png - Visualization")
if errors:
    print(f"4. processing_errors.csv - Error log")

# ============================================================================
# CELL 14: Memory Cleanup
# ============================================================================

# Clean up to free GPU memory
del model
if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()

print("\nGPU memory cleaned up!")
