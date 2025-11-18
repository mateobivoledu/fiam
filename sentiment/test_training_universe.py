#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick test script for training universe processing
Tests on a small sample to verify logic before full run
"""
import pandas as pd
import numpy as np
import zipfile
from datetime import datetime
from dateutil.relativedelta import relativedelta
from core import config


def test_lookback_logic():
    """Test the lookback window logic"""
    print("=" * 80)
    print("Testing Lookback Window Logic")
    print("=" * 80)
    
    # Test cases
    test_cases = [
        "2015-04",
        "2017-01",
        "2020-12"
    ]
    
    for month_key in test_cases:
        end_date = pd.to_datetime(month_key + "-01")
        start_date = end_date - relativedelta(years=2)
        
        print(f"\nMonth: {month_key}")
        print(f"  End date: {end_date.strftime('%Y-%m-%d')}")
        print(f"  Start date (2 years prior): {start_date.strftime('%Y-%m-%d')}")
        print(f"  Window: [{start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')})")


def test_data_loading():
    """Test loading SEC data"""
    print("\n" + "=" * 80)
    print("Testing SEC Data Loading")
    print("=" * 80)
    
    # Try loading one year
    year = 2015
    zip_path = f"{config.ROOT_SEC_DATA_FOLDER_PATH}/{year}.zip"
    pickle_name = f"text_us_{year}.pkl"
    
    print(f"\nTrying to load: {zip_path}")
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open(pickle_name, 'r') as f:
                df = pd.read_pickle(f)
        
        print(f" Successfully loaded {len(df)} rows")
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nFirst few rows:")
        print(df.head())
        
        # Check data types
        print(f"\nData types:")
        print(df.dtypes)
        
        # Check for 10K/10Q
        print(f"\nFile types:")
        print(df['file_type'].value_counts())
        
        # Check date format
        print(f"\nSample dates:")
        print(df['date'].head())
        
        # Check gvkey
        print(f"\nUnique gvkeys: {df['gvkey'].nunique()}")
        print(f"Sample gvkeys: {df['gvkey'].head(10).tolist()}")
        
        return True
    
    except FileNotFoundError:
        print(f" File not found: {zip_path}")
        print("Make sure you've downloaded the data using download_from_gdrive.py")
        return False
    except Exception as e:
        print(f" Error: {e}")
        return False


def test_training_universe():
    """Test loading training universe"""
    print("\n" + "=" * 80)
    print("Testing Training Universe")
    print("=" * 80)
    
    try:
        df = pd.read_parquet("training_universes.parquet")
        
        print(f" Successfully loaded {len(df)} rows")
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nFirst few rows:")
        print(df.head())
        
        print(f"\nDate range: {df['month_key'].min()} to {df['month_key'].max()}")
        print(f"Unique months: {df['month_key'].nunique()}")
        print(f"Unique gvkeys: {df['gvkey'].nunique()}")
        
        # Check for NaN gvkeys
        print(f"\nNaN gvkeys: {df['gvkey'].isna().sum()}")
        
        return True
    
    except FileNotFoundError:
        print(f" training_universes.parquet not found")
        return False
    except Exception as e:
        print(f" Error: {e}")
        return False


def test_matching():
    """Test matching training universe with SEC data"""
    print("\n" + "=" * 80)
    print("Testing Data Matching")
    print("=" * 80)
    
    try:
        # Load training universe
        training_df = pd.read_parquet("training_universes.parquet")
        
        # Load one year of SEC data
        year = 2015
        zip_path = f"{config.ROOT_SEC_DATA_FOLDER_PATH}/{year}.zip"
        pickle_name = f"text_us_{year}.pkl"
        
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open(pickle_name, 'r') as f:
                sec_df = pd.read_pickle(f)
        
        # Convert dates
        if not pd.api.types.is_datetime64_any_dtype(sec_df['date']):
            sec_df['date'] = pd.to_datetime(sec_df['date'], format='%Y%m%d')
        
        # Test with first row of training universe
        test_row = training_df.iloc[0]
        month_key = test_row['month_key']
        gvkey = test_row['gvkey']
        
        print(f"\nTest case:")
        print(f"  Month: {month_key}")
        print(f"  GVKEY: {gvkey}")
        
        # Get lookback window
        end_date = pd.to_datetime(month_key + "-01")
        start_date = end_date - relativedelta(years=2)
        
        print(f"  Lookback window: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        
        # Find filings
        gvkey_filings = sec_df[sec_df['gvkey'] == gvkey]
        print(f"\n  Total filings for this gvkey: {len(gvkey_filings)}")
        
        if len(gvkey_filings) > 0:
            print(f"  Filing dates: {gvkey_filings['date'].tolist()[:5]}")
            print(f"  Filing types: {gvkey_filings['file_type'].tolist()[:5]}")
            
            # Filter for 10K/10Q
            relevant = gvkey_filings[gvkey_filings['file_type'].isin(['10K', '10Q'])]
            print(f"\n  10K/10Q filings: {len(relevant)}")
            
            # Filter for date range
            in_window = relevant[
                (relevant['date'] >= start_date) &
                (relevant['date'] < end_date)
            ]
            print(f"  Filings in window: {len(in_window)}")
            
            if len(in_window) > 0:
                most_recent = in_window.loc[in_window['date'].idxmax()]
                print(f"\n  Most recent filing:")
                print(f"    Date: {most_recent['date']}")
                print(f"    Type: {most_recent['file_type']}")
                print(f"    Has RF text: {pd.notna(most_recent['rf'])}")
                print(f"    Has MGMT text: {pd.notna(most_recent['mgmt'])}")
        
        return True
    
    except Exception as e:
        print(f" Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "" * 40)
    print("TRAINING UNIVERSE PROCESSING - TESTS")
    print("" * 40)
    
    # Run tests
    test_lookback_logic()
    
    data_ok = test_data_loading()
    
    training_ok = test_training_universe()
    
    if data_ok and training_ok:
        test_matching()
    
    print("\n" + "=" * 80)
    print("Tests complete!")
    print("=" * 80)
    print("\nIf all tests passed, you can run:")
    print("  python process_training_universe.py")


if __name__ == "__main__":
    main()
