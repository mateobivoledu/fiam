#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utility script to view and explore parquet files
"""
import pandas as pd
import sys


def view_parquet(file_path, n_rows=None):
    """
    Load and display information about a parquet file
    
    Args:
        file_path: Path to the parquet file
        n_rows: Number of rows to display (None for all)
    """
    print("=" * 80)
    print(f"Parquet File: {file_path}")
    print("=" * 80)
    
    try:
        # Load parquet file
        df = pd.read_parquet(file_path)
        
        # Basic information
        print(f"\n BASIC INFORMATION")
        print(f"-" * 80)
        print(f"Total rows: {len(df):,}")
        print(f"Total columns: {len(df.columns)}")
        print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Column information
        print(f"\n COLUMNS")
        print(f"-" * 80)
        for col in df.columns:
            dtype = df[col].dtype
            null_count = df[col].isnull().sum()
            null_pct = (null_count / len(df)) * 100 if len(df) > 0 else 0
            print(f"  • {col:30s} | Type: {str(dtype):15s} | Nulls: {null_count:>8,} ({null_pct:>5.1f}%)")
        
        # Data preview
        print(f"\n FIRST {min(n_rows or 10, len(df))} ROWS")
        print(f"-" * 80)
        if n_rows:
            print(df.head(n_rows).to_string())
        else:
            print(df.head(10).to_string())
        
        # Summary statistics for numeric columns
        numeric_cols = df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            print(f"\n NUMERIC COLUMN STATISTICS")
            print(f"-" * 80)
            print(df[numeric_cols].describe().to_string())
        
        # Value counts for categorical columns (if not too many)
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) > 0:
            print(f"\n  CATEGORICAL COLUMNS (Top 10 values)")
            print(f"-" * 80)
            for col in categorical_cols[:5]:  # Show first 5 categorical columns
                unique_count = df[col].nunique()
                print(f"\n  {col} (unique values: {unique_count:,}):")
                if unique_count <= 50:  # Only show value counts if reasonable number
                    print(df[col].value_counts().head(10).to_string())
                else:
                    print(f"    (Too many unique values to display)")
        
        print("\n" + "=" * 80)
        
        return df
    
    except Exception as e:
        print(f"\n ERROR: {str(e)}")
        return None


def main():
    """Main function to run from command line"""
    if len(sys.argv) < 2:
        print("Usage: python view_parquet.py <parquet_file> [num_rows]")
        print("\nExample:")
        print("  python view_parquet.py training_universes.parquet")
        print("  python view_parquet.py training_universes.parquet 20")
        sys.exit(1)
    
    file_path = sys.argv[1]
    n_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    view_parquet(file_path, n_rows)


if __name__ == "__main__":
    main()
