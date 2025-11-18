#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Process portfolio universe to generate monthly sentiment scores
For each (year, gvkey) pair, generate sentiment scores for each month in that year
based on the most recent 10-Q filing before the month.
"""
import pandas as pd
import numpy as np
import torch
import zipfile
import gc
import warnings
from datetime import datetime
from dateutil.relativedelta import relativedelta
from tqdm.auto import tqdm
import os

from core import config
from core.model import check_gpu, load_model_and_tokenizer
from core.sentiment_analyzer_v2 import SentimentAnalyzerV2 as SentimentAnalyzer  # Using v2 with better prompts

warnings.filterwarnings('ignore')


def load_portfolio_universe(file_path="portfolio_universes.parquet"):
    """Load the portfolio universe parquet file"""
    print(f"Loading portfolio universe from {file_path}...")
    df = pd.read_parquet(file_path)
    print(f"Loaded {len(df)} rows")
    print(f"Year range: {df['year'].min()} to {df['year'].max()}")
    print(f"Unique years: {df['year'].nunique()}")
    print(f"Unique gvkeys: {df['gvkey'].nunique()}")
    return df


def expand_to_monthly(portfolio_df):
    """
    Expand portfolio universe to monthly data
    Each (year, gvkey) becomes 12 rows (one per month)
    
    Args:
        portfolio_df: DataFrame with 'year' and 'gvkey' columns
    
    Returns:
        pd.DataFrame: Expanded dataframe with year, month, gvkey, and month_end_date
    """
    print("\nExpanding to monthly data...")
    
    expanded_rows = []
    for _, row in portfolio_df.iterrows():
        year = int(row['year'])
        gvkey = row['gvkey']
        
        for month in range(1, 13):  # Months 1-12
            # Month end date for reference
            if month == 12:
                month_end = datetime(year, 12, 31)
            else:
                month_end = datetime(year, month + 1, 1) - relativedelta(days=1)
            
            expanded_rows.append({
                'year': year,
                'month': month,
                'gvkey': gvkey,
                'month_end_date': month_end
            })
    
    expanded_df = pd.DataFrame(expanded_rows)
    print(f"Expanded to {len(expanded_df)} monthly rows ({len(portfolio_df)} x 12)")
    return expanded_df


def get_required_years(portfolio_df):
    """
    Determine which years of SEC data need to be loaded.
    We need data from years before the portfolio years to capture filings.
    """
    min_year = portfolio_df['year'].min()
    max_year = portfolio_df['year'].max()
    
    # Load 2 years before min year to capture earlier filings
    data_min_year = min_year - 2
    data_max_year = max_year
    
    years = list(range(data_min_year, data_max_year + 1))
    print(f"\nRequired SEC data years: {data_min_year} to {data_max_year}")
    return years


def load_sec_data_for_years(years):
    """
    Load SEC filing data for multiple years, filtering to 10-Q only
    
    Args:
        years: List of years to load
    
    Returns:
        pd.DataFrame: Combined dataframe with all years, optimized with indexes
    """
    all_data = []
    
    for year in tqdm(years, desc="Loading SEC data"):
        zip_path = f"{config.ROOT_SEC_DATA_FOLDER_PATH}/{year}.zip"
        pickle_name = f"text_us_{year}.pkl"
        
        if not os.path.exists(zip_path):
            print(f"WARNING:  Warning: {zip_path} not found, skipping")
            continue
        
        try:
            with zipfile.ZipFile(zip_path, 'r') as zf:
                with zf.open(pickle_name, 'r') as f:
                    year_df = pd.read_pickle(f)
                    
            # Convert date to datetime if it's not already
            if not pd.api.types.is_datetime64_any_dtype(year_df['date']):
                year_df['date'] = pd.to_datetime(year_df['date'], format='%Y%m%d')
            
            all_data.append(year_df)
            print(f"  Loaded {len(year_df)} filings from {year}")
        
        except Exception as e:
            print(f"  WARNING:  Error loading {year}: {e}")
            continue
    
    if not all_data:
        raise ValueError("No SEC data could be loaded!")
    
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\nTotal filings loaded: {len(combined_df):,}")
    
    # OPTIMIZATION 1: Filter to only 10-Q filings upfront (portfolio universe uses 10-Q only)
    print("Filtering to 10-Q filings...")
    combined_df = combined_df[combined_df['file_type'] == '10Q'].copy()
    print(f"  Retained {len(combined_df):,} 10-Q filings")
    
    # OPTIMIZATION 2: Sort by gvkey and date for faster lookups
    print("Sorting by gvkey and date...")
    combined_df = combined_df.sort_values(by=['gvkey', 'date'], ascending=[True, False])  # type: ignore[call-overload]
    
    # OPTIMIZATION 3: Create index for fast gvkey lookups
    print("Creating gvkey index...")
    combined_df = combined_df.set_index('gvkey', drop=False)
    
    return combined_df


def find_most_recent_10q(sec_df, gvkey, before_date):
    """
    Find the most recent 10-Q filing for a gvkey before a specific date
    
    Args:
        sec_df: DataFrame with all SEC filings (indexed by gvkey, only 10-Q)
        gvkey: Company identifier
        before_date: Find filings before this date (exclusive)
    
    Returns:
        pd.Series or None: The most recent 10-Q filing row, or None if not found
    """
    try:
        gvkey_filings = sec_df.loc[gvkey]
    except KeyError:
        return None
    
    # Handle single row vs multiple rows
    if isinstance(gvkey_filings, pd.Series):
        gvkey_filings = gvkey_filings.to_frame().T
    
    if len(gvkey_filings) == 0:
        return None
    
    # Filter for filings before the date
    before_filings = gvkey_filings[gvkey_filings['date'] < before_date]
    
    if len(before_filings) == 0:
        return None
    
    # Get most recent (already sorted by date descending, so take first row)
    most_recent = before_filings.iloc[0]
    
    return most_recent


def process_portfolio_universe(monthly_df, sec_df, analyzer, output_file="sentiment_scores_portfolio.parquet"):
    """
    Process the portfolio universe and generate monthly sentiment scores
    
    Args:
        monthly_df: DataFrame with year, month, gvkey, month_end_date
        sec_df: DataFrame with all SEC filings (indexed by gvkey, 10-Q only)
        analyzer: SentimentAnalyzer instance
        output_file: Output parquet file name
    
    Returns:
        pd.DataFrame: Results with year, month, gvkey, sentiment_score
    """
    results = []
    errors = []
    cache = {}  # Cache for sentiment scores to avoid reprocessing same filing
    
    print(f"\nProcessing {len(monthly_df)} (year, month, gvkey) rows...")
    print("=" * 80)
    
    # Use itertuples for better performance
    for idx, row in enumerate(tqdm(monthly_df.itertuples(index=False), total=len(monthly_df), desc="Processing")):
        year = row.year
        month = row.month
        gvkey = row.gvkey
        month_end_date = row.month_end_date
        
        # Skip if gvkey is NaN
        if pd.isna(gvkey):
            results.append({
                'year': year,
                'month': month,
                'gvkey': None,
                'sentiment_score': None,
                'filing_date': None,
                'status': 'no_gvkey'
            })
            continue
        
        try:
            # Find most recent 10-Q before month end date
            # We want filings BEFORE the month, so use month start date as cutoff
            month_start = datetime(year, month, 1)
            filing = find_most_recent_10q(sec_df, gvkey, month_start)
            
            if filing is None:
                results.append({
                    'year': year,
                    'month': month,
                    'gvkey': gvkey,
                    'sentiment_score': None,
                    'filing_date': None,
                    'status': 'no_filing_found'
                })
                continue
            
            # Create cache key
            filing_date_str = filing['date'].strftime('%Y%m%d')
            cache_key = f"{gvkey}_{filing_date_str}_10Q"
            
            # Check cache
            if cache_key in cache:
                sentiment_score = cache[cache_key]
            else:
                # Process filing
                rf_text = str(filing['rf']) if pd.notna(filing['rf']) else ""
                mgmt_text = str(filing['mgmt']) if pd.notna(filing['mgmt']) else ""
                
                if not rf_text and not mgmt_text:
                    results.append({
                        'year': year,
                        'month': month,
                        'gvkey': gvkey,
                        'sentiment_score': None,
                        'filing_date': filing['date'],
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
                'year': year,
                'month': month,
                'gvkey': gvkey,
                'sentiment_score': sentiment_score,
                'filing_date': filing['date'],
                'status': 'success'
            })
            
            # Periodic save and cleanup
            if len(results) % config.SAVE_EVERY == 0:
                temp_df = pd.DataFrame(results)
                temp_df.to_parquet(f"temp_{output_file}")
                print(f"\n Saved {len(results)} results to temp file")
                print(f" Cache size: {len(cache)} unique filings processed")
                
                # Clear GPU cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    gc.collect()
        
        except Exception as e:
            error_msg = f"Error processing row {idx} (year={year}, month={month}, gvkey={gvkey}): {str(e)}"
            print(f"\nWARNING:  {error_msg}")
            errors.append({
                'idx': idx,
                'year': year,
                'month': month,
                'gvkey': gvkey,
                'error': str(e)
            })
            
            results.append({
                'year': year,
                'month': month,
                'gvkey': gvkey,
                'sentiment_score': None,
                'filing_date': None,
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
        errors_df.to_csv("processing_errors_portfolio.csv", index=False)
        print(f"WARNING:  Error log saved to: processing_errors_portfolio.csv")
    
    return results_df


def main():
    """Main execution function"""
    print("=" * 80)
    print("Portfolio Universe Sentiment Analysis Pipeline")
    print("=" * 80)
    
    # Check GPU
    check_gpu()
    print()
    
    # Load portfolio universe
    portfolio_df = load_portfolio_universe()
    
    # Optional: Sample for testing
    if config.SAMPLE_SIZE is not None:
        print(f"\nWARNING:  Testing mode: Using sample of {config.SAMPLE_SIZE} rows")
        portfolio_df = portfolio_df.head(config.SAMPLE_SIZE)
    
    # Expand to monthly data
    monthly_df = expand_to_monthly(portfolio_df)
    print()
    
    # Determine required years
    required_years = get_required_years(portfolio_df)
    print()
    
    # Load SEC data for all required years (10-Q only)
    sec_df = load_sec_data_for_years(required_years)
    print()
    
    # Load model and tokenizer
    model, tokenizer, token_ids = load_model_and_tokenizer()
    print()
    
    # Create analyzer
    analyzer = SentimentAnalyzer(model, tokenizer, token_ids, use_preprocessing=config.USE_PREPROCESSING)
    print("Sentiment analyzer initialized")
    print()
    
    # Process portfolio universe
    results_df = process_portfolio_universe(monthly_df, sec_df, analyzer)
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE!")
    print("=" * 80)
    
    # Show sample of results
    print("\n Sample results:")
    print(results_df[results_df['sentiment_score'].notna()].head(10))
    
    # Show example for one gvkey across months
    print("\n Example: Monthly sentiment for one company (first gvkey):")
    first_gvkey = results_df['gvkey'].iloc[0]
    print(results_df[
        (results_df['gvkey'] == first_gvkey) & 
        (results_df['sentiment_score'].notna())
    ].head(12))


if __name__ == "__main__":
    main()

