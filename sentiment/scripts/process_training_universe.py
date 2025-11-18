#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Process training universe to generate sentiment scores
For each (month_key, gvkey) pair, find the most recent 10Q (quarterly) filing
before the month_key date and calculate sentiment score.
"""
import pandas as pd
import numpy as np
import torch
import zipfile
import gc
import warnings
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from tqdm.auto import tqdm
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from core import config
from core.model import check_gpu, load_model_and_tokenizer
from core.sentiment_analyzer_v2 import SentimentAnalyzerV2 as SentimentAnalyzer  # Using v2 with better prompts

warnings.filterwarnings('ignore')


def load_training_universe(file_path="training_universes.parquet"):
    """Load the training universe parquet file"""
    print(f"Loading training universe from {file_path}...")
    df = pd.read_parquet(file_path)
    print(f"Loaded {len(df)} rows")
    print(f"Date range: {df['month_key'].min()} to {df['month_key'].max()}")
    print(f"Unique months: {df['month_key'].nunique()}")
    print(f"Unique gvkeys: {df['gvkey'].nunique()}")
    return df


def parse_month_key(month_key):
    """Convert month_key (e.g., '2015-04') to datetime"""
    return pd.to_datetime(month_key + "-01")


def get_lookback_window(month_key):
    """
    Get the lookback window (up to month_key date)
    
    Args:
        month_key: String like '2015-04'
    
    Returns:
        datetime: end_date (month_key as datetime object)
    """
    end_date = parse_month_key(month_key)
    return end_date


def get_required_years(training_df):
    """
    Determine which years of data need to be loaded
    based on the training universe date range
    """
    # Parse all month keys
    dates = training_df['month_key'].apply(parse_month_key)
    min_date = dates.min()
    max_date = dates.max()
    
    # Load data from earliest to latest month_key
    min_year = min_date.year
    max_year = max_date.year
    
    years = list(range(min_year, max_year + 1))
    print(f"\nRequired data years: {min_year} to {max_year}")
    return years


def load_year_data(year, valid_gvkeys=None):
    """
    Load a single year of SEC data (helper for parallel loading)
    
    Args:
        year: Year to load
        valid_gvkeys: Optional set of gvkeys to filter by
    
    Returns:
        pd.DataFrame or None: Year data or None if error
    """
    zip_path = f"{config.ROOT_SEC_DATA_FOLDER_PATH}/{year}.zip"
    pickle_name = f"text_us_{year}.pkl"
    
    if not os.path.exists(zip_path):
        return None
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open(pickle_name, 'r') as f:
                year_df = pd.read_pickle(f)
        
        # Convert date to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(year_df['date']):
            year_df['date'] = pd.to_datetime(year_df['date'], format='%Y%m%d')
        
        # OPTIMIZATION: Pre-filter by gvkeys and file_type immediately
        year_df = year_df[year_df['file_type'] == '10Q']
        if valid_gvkeys is not None:
            year_df = year_df[year_df['gvkey'].isin(valid_gvkeys)]
        
        return year_df
    
    except Exception as e:
        print(f"  WARNING:  Error loading {year}: {e}")
        return None


def load_sec_data_for_years(years, valid_gvkeys=None, parallel=True):
    """
    Load SEC filing data for multiple years
    OPTIMIZED: Parallel loading and pre-filtering by gvkeys
    
    Args:
        years: List of years to load
        valid_gvkeys: Optional set of gvkeys to filter by (huge speedup!)
        parallel: Use parallel loading (default True)
    
    Returns:
        pd.DataFrame: Combined dataframe with all years, optimized with indexes
    """
    print(f"Loading SEC data for {len(years)} years...")
    if valid_gvkeys is not None:
        print(f"   Pre-filtering to {len(valid_gvkeys)} gvkeys (significant speedup!)")
    
    all_data = []
    
    if parallel and len(years) > 1:
        # OPTIMIZATION: Parallel loading for faster I/O
        print("  Using parallel loading...")
        with ThreadPoolExecutor(max_workers=min(4, len(years))) as executor:
            future_to_year = {
                executor.submit(load_year_data, year, valid_gvkeys): year 
                for year in years
            }
            
            for future in tqdm(as_completed(future_to_year), total=len(years), desc="Loading years"):
                year = future_to_year[future]
                try:
                    year_df = future.result()
                    if year_df is not None and len(year_df) > 0:
                        all_data.append(year_df)
                        print(f"   {year}: {len(year_df)} 10Q filings")
                except Exception as e:
                    print(f"  WARNING:  Error processing {year}: {e}")
    else:
        # Sequential loading
        for year in tqdm(years, desc="Loading SEC data"):
            year_df = load_year_data(year, valid_gvkeys)
            if year_df is not None and len(year_df) > 0:
                all_data.append(year_df)
                print(f"   {year}: {len(year_df)} 10Q filings")
    
    if not all_data:
        raise ValueError("No SEC data could be loaded!")
    
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\n Total 10Q filings loaded: {len(combined_df):,}")
    
    # OPTIMIZATION: Sort by gvkey and date for faster lookups
    print("Sorting by gvkey and date...")
    combined_df = combined_df.sort_values(by=['gvkey', 'date'], ascending=[True, False])  # type: ignore[call-overload]
    
    # OPTIMIZATION: Create index for fast gvkey lookups
    print("Creating gvkey index...")
    combined_df = combined_df.set_index('gvkey', drop=False)
    
    return combined_df


def find_most_recent_filing(sec_df, gvkey, end_date):
    """
    Find the most recent 10Q filing for a gvkey before end_date
    OPTIMIZED: Uses index for fast lookup
    
    Args:
        sec_df: DataFrame with all SEC filings (indexed by gvkey)
        gvkey: Company identifier
        end_date: Find filings before this date (month_key date)
    
    Returns:
        pd.Series or None: The most recent filing row, or None if not found
    """
    # OPTIMIZATION: Use index for O(log n) lookup instead of O(n) scan
    try:
        gvkey_filings = sec_df.loc[gvkey]
    except KeyError:
        return None
    
    # Handle single row vs multiple rows
    if isinstance(gvkey_filings, pd.Series):
        gvkey_filings = gvkey_filings.to_frame().T
    
    if len(gvkey_filings) == 0:
        return None
    
    # Filter for filings before end_date (10Q already filtered in load function)
    before_month = gvkey_filings[gvkey_filings['date'] < end_date]
    
    if len(before_month) == 0:
        return None
    
    # Get most recent (already sorted by date descending, so take first row)
    most_recent = before_month.iloc[0]
    
    return most_recent


def deduplicate_filings(training_df, sec_df):
    """
    Pre-compute unique filings needed for all training requests
    OPTIMIZATION: Identify all unique (gvkey, month_key) -> filing mappings upfront
    
    Args:
        training_df: DataFrame with month_key and gvkey
        sec_df: DataFrame with all SEC filings (indexed by gvkey)
    
    Returns:
        dict: Mapping of (gvkey, month_key) -> filing info
    """
    print("\n Pre-computing unique filings needed...")
    unique_requests = training_df[['gvkey', 'month_key']].drop_duplicates()
    print(f"  Unique (gvkey, month_key) pairs: {len(unique_requests)} (vs {len(training_df)} total rows)")
    
    filing_map = {}
    no_filing_count = 0
    
    for _, row in tqdm(unique_requests.iterrows(), total=len(unique_requests), desc="Mapping filings"):
        gvkey = row['gvkey']
        month_key = row['month_key']
        
        if pd.isna(gvkey):
            filing_map[(gvkey, month_key)] = None
            continue
        
        end_date = parse_month_key(month_key)
        filing = find_most_recent_filing(sec_df, gvkey, end_date)
        
        if filing is not None:
            filing_map[(gvkey, month_key)] = {
                'date': filing['date'],
                'file_type': filing['file_type'],
                'rf': filing['rf'],
                'mgmt': filing['mgmt']
            }
        else:
            filing_map[(gvkey, month_key)] = None
            no_filing_count += 1
    
    print(f"   Found filings: {len(unique_requests) - no_filing_count}")
    print(f"  WARNING:  No filing found: {no_filing_count}")
    
    return filing_map


def process_training_universe(training_df, sec_df, analyzer, output_file="sentiment_scores_training.parquet", use_dedup=True):
    """
    Process the training universe and generate sentiment scores
    OPTIMIZED: Multiple strategies for maximum performance
    
    Args:
        training_df: DataFrame with month_key and gvkey
        sec_df: DataFrame with all SEC filings (indexed by gvkey)
        analyzer: SentimentAnalyzer instance
        output_file: Output parquet file name
        use_dedup: Whether to use deduplication optimization (default True)
    
    Returns:
        pd.DataFrame: Results with month_key, gvkey, sentiment_score
    """
    results = []
    errors = []
    cache = {}  # Cache for sentiment scores to avoid reprocessing same filing
    cache_hits = 0  # Track cache hits for performance monitoring
    
    print(f"\nProcessing {len(training_df)} (month_key, gvkey) pairs...")
    print("=" * 80)
    
    # OPTIMIZATION 1: Pre-compute unique filings if many duplicates exist
    filing_map = None
    if use_dedup:
        unique_pairs = training_df[['gvkey', 'month_key']].drop_duplicates()
        dedup_ratio = len(unique_pairs) / len(training_df)
        print(f"Deduplication ratio: {dedup_ratio:.2%} unique pairs")
        
        if dedup_ratio < 0.8:  # If >20% are duplicates, worth deduplicating
            print(" Using deduplication optimization...")
            filing_map = deduplicate_filings(training_df, sec_df)
    
    # OPTIMIZATION 2: Sort by gvkey and month_key to maximize cache hits
    # Processing same gvkey consecutively means higher likelihood of reusing cached filings
    print("Sorting training data by gvkey and month_key for cache efficiency...")
    training_df_sorted = training_df.sort_values(['gvkey', 'month_key']).reset_index(drop=True)
    
    # OPTIMIZATION: Use itertuples instead of iterrows (10x faster)
    for idx, row in enumerate(tqdm(training_df_sorted.itertuples(index=False), total=len(training_df_sorted), desc="Processing")):
        month_key = row.month_key
        gvkey = row.gvkey
        
        # Skip if gvkey is NaN
        if pd.isna(gvkey):
            results.append({
                'month_key': month_key,
                'gvkey': None,
                'sentiment_score': None,
                'filing_date': None,
                'filing_type': None,
                'status': 'no_gvkey'
            })
            continue
        
        try:
            # OPTIMIZATION: Use pre-computed filing map if available
            if filing_map is not None:
                filing_info = filing_map.get((gvkey, month_key))
                if filing_info is None:
                    filing = None
                else:
                    # Convert dict back to Series-like object
                    filing = pd.Series(filing_info)
            else:
                # Get month_key as date
                end_date = get_lookback_window(month_key)
                
                # Find most recent 10Q filing before month_key
                filing = find_most_recent_filing(sec_df, gvkey, end_date)
            
            if filing is None or (isinstance(filing, pd.Series) and filing.empty):
                results.append({
                    'month_key': month_key,
                    'gvkey': gvkey,
                    'sentiment_score': None,
                    'filing_date': None,
                    'filing_type': None,
                    'status': 'no_filing_found'
                })
                continue
            
            # Create cache key
            filing_date_str = filing['date'].strftime('%Y%m%d') if hasattr(filing['date'], 'strftime') else filing['date']
            filing_type = filing.get('file_type', '10Q')
            cache_key = f"{gvkey}_{filing_date_str}_{filing_type}"
            
            # Check cache
            if cache_key in cache:
                sentiment_score = cache[cache_key]
                cache_hits += 1
            else:
                # Process filing
                rf_text = str(filing['rf']) if pd.notna(filing['rf']) else ""
                mgmt_text = str(filing['mgmt']) if pd.notna(filing['mgmt']) else ""
                
                if not rf_text and not mgmt_text:
                    results.append({
                        'month_key': month_key,
                        'gvkey': gvkey,
                        'sentiment_score': None,
                        'filing_date': filing['date'],
                        'filing_type': filing_type,
                        'status': 'empty_filing'
                    })
                    continue
                
                # Calculate sentiment
                prob_p, prob_n, prob_z, num_chunks = analyzer.process_document(rf_text, mgmt_text)
                sentiment_score = prob_p - prob_n
                
                # Cache the result
                cache[cache_key] = sentiment_score
            
            # Store result
            results.append({
                'month_key': month_key,
                'gvkey': gvkey,
                'sentiment_score': sentiment_score,
                'filing_date': filing['date'],
                'filing_type': filing_type,
                'status': 'success'
            })
            
            # Periodic save and cleanup
            if len(results) % config.SAVE_EVERY == 0:
                temp_df = pd.DataFrame(results)
                temp_df.to_parquet(f"temp_{output_file}")
                cache_hit_rate = (cache_hits / len(results) * 100) if len(results) > 0 else 0
                print(f"\n Saved {len(results)} results to temp file")
                print(f" Cache size: {len(cache)} unique filings | Cache hits: {cache_hits} ({cache_hit_rate:.1f}%)")
                
                # Clear GPU cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    gc.collect()
        
        except Exception as e:
            error_msg = f"Error processing row {idx} (month={month_key}, gvkey={gvkey}): {str(e)}"
            print(f"\nWARNING:  {error_msg}")
            errors.append({
                'idx': idx,
                'month_key': month_key,
                'gvkey': gvkey,
                'error': str(e)
            })
            
            results.append({
                'month_key': month_key,
                'gvkey': gvkey,
                'sentiment_score': None,
                'filing_date': None,
                'filing_type': None,
                'status': 'error'
            })
            continue
    
    # Create final dataframe
    results_df = pd.DataFrame(results)
    
    # Print summary
    print("\n" + "=" * 80)
    print("PROCESSING COMPLETE")
    print("=" * 80)
    print(f"\nTotal rows processed: {len(results_df)}")
    print(f"Successful: {(results_df['status'] == 'success').sum()}")
    print(f"No filing found: {(results_df['status'] == 'no_filing_found').sum()}")
    print(f"Empty filings: {(results_df['status'] == 'empty_filing').sum()}")
    print(f"Errors: {(results_df['status'] == 'error').sum()}")
    print(f"No gvkey: {(results_df['status'] == 'no_gvkey').sum()}")
    
    print(f"\nUnique filings processed: {len(cache)}")
    successful_rows = (results_df['status'] == 'success').sum()
    if successful_rows > 0:
        cache_hit_rate = (cache_hits / successful_rows * 100)
        print(f"Cache hits: {cache_hits} / {successful_rows} ({cache_hit_rate:.1f}%)")
        print(f"Average reuse per filing: {successful_rows / len(cache):.2f}x") if len(cache) > 0 else None
    
    # Sentiment score statistics
    valid_scores = results_df.loc[results_df['sentiment_score'].notna(), 'sentiment_score']
    if len(valid_scores) > 0:
        print(f"\nSentiment Score Statistics:")
        print(valid_scores.describe())
    
    # Save final results
    results_df.to_parquet(output_file)
    print(f"\n Final results saved to: {output_file}")
    
    # Save errors if any
    if errors:
        errors_df = pd.DataFrame(errors)
        errors_df.to_csv("processing_errors_training.csv", index=False)
        print(f"WARNING:  Error log saved to: processing_errors_training.csv")
    
    return results_df


def main():
    """Main execution function"""
    print("=" * 80)
    print("Training Universe Sentiment Analysis Pipeline")
    print("=" * 80)
    
    # Check GPU
    check_gpu()
    print()
    
    # Load training universe
    training_df = load_training_universe()
    
    # Filter to only 2013 and 2014 data
    print("\n Filtering to 2013 and 2014 data only...")
    original_count = len(training_df)
    training_df = training_df[training_df['month_key'].str.startswith(('2013', '2014'))].copy()
    print(f"  Filtered from {original_count:,} to {len(training_df):,} rows")
    
    if len(training_df) == 0:
        raise ValueError("No data found for 2013-2014!")
    
    # Optional: Sample for testing
    if config.SAMPLE_SIZE is not None:
        print(f"\nWARNING:  Testing mode: Using sample of {config.SAMPLE_SIZE} rows")
        training_df = training_df.head(config.SAMPLE_SIZE)
    
    print()
    
    # Determine required years
    required_years = get_required_years(training_df)
    print()
    
    # OPTIMIZATION: Get unique gvkeys for pre-filtering SEC data
    valid_gvkeys = set(training_df['gvkey'].dropna().unique())
    print(f"Unique gvkeys in training set: {len(valid_gvkeys)}")
    
    # Load SEC data for all required years (pre-filtered by gvkeys)
    sec_df = load_sec_data_for_years(required_years, valid_gvkeys=valid_gvkeys, parallel=True)
    print()
    
    # Load model and tokenizer
    model, tokenizer, token_ids = load_model_and_tokenizer()
    print()
    
    # Create analyzer
    analyzer = SentimentAnalyzer(model, tokenizer, token_ids, use_preprocessing=config.USE_PREPROCESSING)
    print("Sentiment analyzer initialized")
    print()
    
    # Process training universe
    results_df = process_training_universe(training_df, sec_df, analyzer)
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE!")
    print("=" * 80)
    
    # Show sample of results
    print("\n Sample results:")
    print(results_df[results_df['sentiment_score'].notna()].head(10))


if __name__ == "__main__":
    main()
