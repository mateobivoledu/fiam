# -*- coding: utf-8 -*-
"""
Main script to process SEC filings and generate sentiment scores
"""
import pandas as pd
import torch
import gc
import warnings
from tqdm.auto import tqdm

from core import config
from core.model import check_gpu, load_model_and_tokenizer
from core.sentiment_analyzer import SentimentAnalyzer
from core.data_loader import load_sec_data

warnings.filterwarnings('ignore')


def process_all_documents(sec_df, analyzer):
    """
    Process all documents in the dataframe and return results
    
    Args:
        sec_df: DataFrame containing SEC filing data
        analyzer: SentimentAnalyzer instance
    
    Returns:
        tuple: (results_list, errors_list)
    """
    results = []
    errors = []
    
    print(f"Total documents to process: {len(sec_df)}")
    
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
            prob_p, prob_n, prob_z, num_chunks = analyzer.process_document(rf_text, mgmt_text)
            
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
            if len(results) % config.SAVE_EVERY == 0:
                temp_df = pd.DataFrame(results)
                temp_df.to_csv(config.TEMP_OUTPUT_FILE, index=False)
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
    
    return results, errors


def save_results(results, errors):
    """
    Save results and errors to CSV files
    
    Args:
        results: List of result dictionaries
        errors: List of error dictionaries
    """
    # Create results dataframe
    results_df = pd.DataFrame(results)
    
    print("\nResults Summary:")
    print(f"Total rows: {len(results_df)}")
    print(f"\nFirst few rows:")
    print(results_df.head(10))
    
    print("\nSentiment Score Statistics:")
    print(results_df['sentiment_score'].describe())
    
    # Save final results
    results_df.to_csv(config.OUTPUT_FILE, index=False)
    print(f"\nFinal results saved to: {config.OUTPUT_FILE}")
    
    # Also save errors if any
    if errors:
        errors_df = pd.DataFrame(errors)
        errors_df.to_csv(config.ERRORS_FILE, index=False)
        print(f"Error log saved to: {config.ERRORS_FILE}")


def main():
    """Main execution function"""
    print("=" * 70)
    print("SEC Filing Sentiment Analysis Pipeline")
    print("=" * 70)
    
    # Check GPU
    check_gpu()
    print()
    
    # Load data
    print("Loading data...")
    sec_df = load_sec_data(year=2005, sample_size=config.SAMPLE_SIZE)
    print()
    
    # Load model and tokenizer
    model, tokenizer, token_ids = load_model_and_tokenizer()
    print()
    
    # Create analyzer
    analyzer = SentimentAnalyzer(model, tokenizer, token_ids, use_preprocessing=config.USE_PREPROCESSING)
    print("Sentiment analyzer initialized")
    print()
    
    # Process documents
    print("Starting document processing...")
    results, errors = process_all_documents(sec_df, analyzer)
    
    print(f"\nProcessing complete!")
    print(f"Successfully processed: {len(results)} documents")
    print(f"Errors: {len(errors)} documents")
    print()
    
    # Save results
    save_results(results, errors)
    
    print("\n" + "=" * 70)
    print("Pipeline complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
