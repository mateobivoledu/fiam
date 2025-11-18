# -*- coding: utf-8 -*-
"""
Speed test script to estimate processing time for full dataset
"""
import pandas as pd
import time
import warnings

from core import config
from core.model import check_gpu, load_model_and_tokenizer
from core.sentiment_analyzer import SentimentAnalyzer
from core.data_loader import load_sec_data

warnings.filterwarnings('ignore')


def run_speed_test(sec_df, analyzer, num_rows=10):
    """
    Run speed test on a sample of documents
    
    Args:
        sec_df: DataFrame containing SEC filing data
        analyzer: SentimentAnalyzer instance
        num_rows: Number of rows to test
    
    Returns:
        pd.DataFrame: Test results with timing information
    """
    print(f"Running speed test on {num_rows} rows...")
    print("=" * 70)
    
    test_sample = sec_df.head(num_rows)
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
            prob_p, prob_n, prob_z, num_chunks = analyzer.process_document(rf_text, mgmt_text)
            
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
    
    return pd.DataFrame(test_results)


def print_speed_summary(test_df, total_docs):
    """
    Print summary statistics from speed test
    
    Args:
        test_df: DataFrame with test results
        total_docs: Total number of documents in full dataset
    """
    print("\n" + "=" * 70)
    print("SPEED TEST SUMMARY")
    print("=" * 70)
    
    if len(test_df) == 0:
        print("\nNo documents were successfully processed in the test.")
        return
    
    print(f"\nSuccessfully processed: {len(test_df)} documents")
    print(f"Average time per document: {test_df['time_seconds'].mean():.2f} seconds")
    print(f"Median time per document: {test_df['time_seconds'].median():.2f} seconds")
    print(f"Min time: {test_df['time_seconds'].min():.2f}s | Max time: {test_df['time_seconds'].max():.2f}s")
    print(f"\nAverage chunks per document: {test_df['num_chunks'].mean():.1f}")
    print(f"Average characters per document: {test_df['chars'].mean():,.0f}")
    
    # Estimate total time
    avg_time = test_df['time_seconds'].mean()
    estimated_total_minutes = (total_docs * avg_time) / 60
    estimated_total_hours = estimated_total_minutes / 60
    
    print(f"\n PROJECTION FOR FULL DATASET:")
    print(f"Total documents: {total_docs}")
    print(f"Estimated time: {estimated_total_minutes:.1f} minutes ({estimated_total_hours:.2f} hours)")
    
    print(f"\n TIP: If this is too slow, consider:")
    print(f"   - Increasing MAX_CHUNK_TOKENS to reduce number of chunks")
    print(f"   - Using an API service (Groq, Together.AI) for faster throughput")
    
    print("\n" + "=" * 70)
    print("Adjust configuration if needed, then run main.py to process full dataset.")
    print("=" * 70)


def main():
    """Main execution function for speed test"""
    print("=" * 70)
    print("SEC Filing Sentiment Analysis - Speed Test")
    print("=" * 70)
    
    # Check GPU
    check_gpu()
    print()
    
    # Load data
    print("Loading data...")
    sec_df = load_sec_data(year=2005, sample_size=None)
    total_docs = len(sec_df)
    print()
    
    # Load model and tokenizer
    model, tokenizer, token_ids = load_model_and_tokenizer()
    print()
    
    # Create analyzer
    analyzer = SentimentAnalyzer(model, tokenizer, token_ids, use_preprocessing=config.USE_PREPROCESSING)
    print("Sentiment analyzer initialized")
    print()
    
    # Run speed test
    test_df = run_speed_test(sec_df, analyzer, num_rows=10)
    
    # Print summary
    print_speed_summary(test_df, total_docs)


if __name__ == "__main__":
    main()
