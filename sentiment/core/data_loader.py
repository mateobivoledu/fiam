# -*- coding: utf-8 -*-
"""
Data loading utilities for SEC filing data
"""
import zipfile
import pandas as pd
from . import config


def load_sec_data(year, sample_size=None):
    """
    Load SEC filing data from a zip file for a specific year
    
    Args:
        year: The year to load data for (e.g., 2005, 2006)
        sample_size: Number of rows to sample (None for all rows)
    
    Returns:
        pd.DataFrame: The loaded SEC data
    """
    zip_path = f"{config.ROOT_SEC_DATA_FOLDER_PATH}/{year}.zip"
    pickle_name = f"text_us_{year}.pkl"
    
    print(f"Loading data from: {zip_path}")
    
    with zipfile.ZipFile(zip_path, 'r') as zf:
        with zf.open(pickle_name, 'r') as f:
            sec_df = pd.read_pickle(f)
    
    print(f"Loaded {len(sec_df)} rows from {year} data")
    
    # Sample for testing if configured
    if sample_size is not None:
        sec_df = sec_df.head(sample_size)
        print(f"Using sample of {len(sec_df)} rows for testing")
    
    return sec_df


def count_unique_gvkeys_in_zip(year):
    """
    Counts the number of unique gvkey values in a pickled DataFrame within a zip file.
    
    Args:
        year: The year to check (e.g., 2005, 2006)
    
    Returns:
        int: The number of unique gvkey values
    """
    zip_path = f"{config.ROOT_SEC_DATA_FOLDER_PATH}/{year}.zip"
    pickle_name = f"text_us_{year}.pkl"
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open(pickle_name, 'r') as f:
                sec_df = pd.read_pickle(f)
        
        # Count unique gvkeys, dropping potential NaN values
        unique_gvkey_count = sec_df['gvkey'].nunique(dropna=True)
        return unique_gvkey_count
    
    except FileNotFoundError:
        print(f"Error: Zip file not found at {zip_path}")
        return 0
    except KeyError:
        print(f"Error: 'gvkey' column not found in the DataFrame.")
        return 0
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return 0
